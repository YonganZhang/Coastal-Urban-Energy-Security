"""Conditional DIIM sensitivity; never a measured Hong Kong IO account.

Framework: Lian & Haimes (2006), doi:10.1002/sys.20051. The forced bounded
Euler/floor variant follows the Tokyo study. Matrix coefficients, recovery and
output/VA multiplier are disclosed scenario choices, not literature estimates.
"""
import numpy as np
import pandas as pd
from .exposure import CITY_DATA
from .data_loader import ROOT, fingerprint

BASIS='conditional_scenario_assumed_DIIM_not_measured_HK_IO'
FX=7.8
GDP_COLUMN='GDP in Hong Kong in chained 2023 HKD (HK$ million)'
GROUPS=['residential','commercial','industrial','transport']


def parse_gdp(macro):
    if GDP_COLUMN not in macro.columns or 'Year' not in macro.columns:
        raise ValueError('EMSD GDP schema must specify chained 2023 HKD, HK$ million')
    indexed=macro.set_index('Year')
    if not indexed.index.is_unique or 2023 not in indexed.index:
        raise ValueError('Unique 2023 EMSD row required')
    value=pd.to_numeric(str(indexed.loc[2023,GDP_COLUMN]).replace(',',''),errors='raise')
    if not np.isfinite(value) or value!=2983408:
        raise ValueError('EMSD 2023 GDP control differs from documented 2,983,408 million HKD')
    return float(value)/1000


def setup(w):
    folder=CITY_DATA/'energy_end_use/HK/2025'
    annual_va=parse_gdp(pd.read_csv(folder/'table01.csv'))
    electricity=[]
    table_by_group={'residential':3,'commercial':4,'industrial':5,'transport':6}
    for group in GROUPS:
        number=table_by_group[group]
        d=pd.read_csv(folder/f'table{number:02d}.csv').set_index('Year')
        electricity.append(float(str(d.loc[2023,'Electricity (Unit : Terajoule)']).replace(',','')))
    electricity=np.asarray(electricity)
    if not np.isfinite(electricity).all() or np.any(electricity<0) or electricity.sum()<=0:
        raise ValueError('Invalid electricity share controls')
    shares=electricity/electricity.sum()
    # Distinct diagonal retention plus shared coupling: full-rank, row sum .15.
    # Both .05 and .10 are scenario assumptions, not measured technical inputs.
    matrix=.10*np.tile(shares,(4,1))+.05*np.eye(4)
    polygons=w['district_polygons'];c=w['cells'];b=w['buildings']
    pc=polygons.set_index('district_proxy')['2022']
    if not pc.index.is_unique or not np.isfinite(pc).all() or (pc<=0).any():
        raise ValueError('Finite positive district GDP-per-capita proxy required')
    district_pop=b.groupby('district_proxy').allocated_population.sum()
    district_weight=pc*district_pop
    if not np.isfinite(district_weight).all() or district_weight.sum()<=0:
        raise ValueError('Invalid district GDP weight')
    district_weight/=district_weight.sum()
    local_pop=c.groupby('district_proxy').allocated_population.transform('sum')
    if (local_pop<=0).any():raise ValueError('Missing resident GDP allocation support')
    c['gdp_va_weight']=c.district_proxy.map(district_weight)*c.allocated_population/local_pop
    c['gdp_va_weight']/=c.gdp_va_weight.sum()
    if not np.isfinite(c.gdp_va_weight).all() or not np.isclose(c.gdp_va_weight.sum(),1):
        raise ValueError('Invalid normalized GDP weights')
    # Sector-specific service forcing uses allocated occupancy stock, and road
    # length for transport. These are explicit production-location proxies.
    supports=[]
    for occupancy in ['RES','COM','IND']:
        values=b.groupby('cell')[f'allocated_stock_usd_{occupancy}'].sum().reindex(range(len(c)),fill_value=0).to_numpy()
        supports.append(values)
    supports.append(c.road_length_m.to_numpy())
    supports=np.asarray(supports,float)
    if not np.isfinite(supports).all() or (supports<0).any() or (supports.sum(axis=1)<=0).any():
        raise ValueError('Invalid sector-specific forcing support')
    sector_weights=supports/supports.sum(axis=1,keepdims=True)
    w['economics']=dict(annual_va_hkd_b=annual_va,shares=shares,matrix=matrix,
        sector_weights=sector_weights,output_va_multiplier=2.,recovery_hours=72.,
        gdp_column=GDP_COLUMN,gdp_units='billion chained 2023 HKD/year',source_year=2023)
    sectors=pd.DataFrame(dict(sector=GROUPS,electricity_tj=electricity,scenario_output_share=shares,
        annual_scenario_gross_output_hkd_b=shares*annual_va*2,economics_basis=BASIS,
        annual_va_hkd_b=annual_va,electricity_source_table=[table_by_group[group] for group in GROUPS],
        forcing_support=['allocated_RES_stock','allocated_COM_stock','allocated_IND_stock','cell_road_length'],
        matrix_row_sum=.15,recovery_hours=72.,gross_output_to_value_added_assumption=2.,
        warning='End-use groups are scenario output partitions, not measured production sectors; all interindustry coefficients and output multiplier assumed'))
    sectors.to_csv(ROOT/'tables/economic_sectors.csv',index=False)
    pd.DataFrame(matrix,index=GROUPS,columns=GROUPS).to_csv(ROOT/'tables/economic_assumed_matrix.csv')
    w['economic_sources']=[fingerprint(folder/f'table{i:02d}.csv') for i in [1,3,4,5,6]]
    return w


def new_state(w):
    return dict(q=np.zeros(4),integral=np.zeros(4),driver_integral=np.zeros(4),va_h=0.)


def step(w,state,deficit,*,dt_hours=1.):
    if dt_hours!=1.:raise ValueError('This DIIM interface requires one-hour steps')
    deficit=np.asarray(deficit,float)
    if deficit.shape!=(len(w['cells']),) or not np.isfinite(deficit).all() or np.any((deficit<0)|(deficit>1)):
        raise ValueError('Cell deficit must be finite, positional, one-dimensional and in [0,1]')
    e=w['economics'];d=np.clip(e['sector_weights']@deficit,0,1)
    state['q']=np.maximum(d,np.clip(state['q']+(e['matrix']@state['q']+d-state['q'])/e['recovery_hours'],0,1))
    state['integral']+=state['q'];state['driver_integral']+=d
    # Separate residence-weighted GDP-equivalent direct service disruption.
    state['va_h']+=float(deficit@w['cells'].gdp_va_weight.to_numpy())


def endpoints(w,state):
    e=w['economics'];hourly=e['annual_va_hkd_b']/8760
    sector_losses=state['integral']*e['shares']*hourly*e['output_va_multiplier']
    loss=float(sector_losses.sum())
    driver=float(state['driver_integral']@e['shares'])*hourly*e['output_va_multiplier']
    va=state['va_h']*hourly
    result=dict(economic_loss_hkd_b=loss,economic_loss_usd_b=loss/FX,
        economic_driver_loss_hkd_b=driver,economic_induced_loss_hkd_b=loss-driver,
        gdp_value_added_loss_hkd_b=va,gdp_value_added_loss_usd_b=va/FX,
        diim_driver_value_added_loss_hkd_b=driver/2,diim_total_value_added_loss_hkd_b=loss/2,
        diim_induced_value_added_loss_hkd_b=(loss-driver)/2,
        economic_loss_basis='gross_output',gdp_value_added_loss_basis='direct_residence_service',value_added_alternatives_additive=False,gdp_and_gross_output_additive=False,economics_basis=BASIS,gross_output_to_value_added_assumption=e['output_va_multiplier'],
        assumed_interindustry_row_sum=.15,assumed_economic_recovery_hours=72.,
        gdp_column=GDP_COLUMN,gdp_source_year=2023,gdp_spatial_proxy_year=2022,gdp_units=e['gdp_units'],gdp_spatial_proxy_basis='cell-centre GDP allocation; building-split exposure districts are distinct',
        gdp_loss_boundary='direct residence-weighted GDP-equivalent service disruption; separate from sector DIIM',
        economic_loss_boundary='scenario gross output, driver plus induced; VA equivalents are non-additive alternatives',
        economic_price_basis='EMSD chained 2023 HKD GDP times assumed gross-output multiplier',
        diim_variant='hourly forced bounded Euler with current-driver floor',
        fx_hkd_per_usd=FX,fx_basis='fixed scenario conversion 7.80 HKD/USD, not observed event FX')
    for sector,value in zip(GROUPS,sector_losses):result[f'economic_{sector}_loss_hkd_b']=float(value)
    for key in ['diim_driver_value_added_loss','diim_total_value_added_loss','diim_induced_value_added_loss']:
        result[key+'_usd_b']=result[key+'_hkd_b']/FX
    return result
