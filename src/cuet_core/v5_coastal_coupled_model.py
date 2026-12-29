"""Reproduce additive coastal-city V5 experiments; never overwrites V4.

All uncertainty/valuation outputs are conditional scenarios. Macro endpoint
missingness, weak cross-validation and source mismatches remain explicit.
"""
from __future__ import annotations
import os,sys,time,json,hashlib
sys.dont_write_bytecode=True
from importlib import metadata
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import qmc,rankdata,pearsonr,spearmanr,t as student_t
from .v5_config import ROOT,REPO,SITE,P,ROWS,CITIES
from .v5_coastal_data import forcing_table_cached,site_table,load_profile,solar_profile,field,rooftop_exposure_pool,physical_samples,macro_wind_basis
from .v5_macro import evaluate
from .v5_network import network_state,topology
from .v5_solver import allocation,grid_trajectory,dispatch,economic_recovery,annualized_cost,PORTFOLIOS
from .v5_preflight_audit import fingerprint
from .v5_evidence import source_receipts,inherited_registry

TABLES=ROOT/'tables'
THETA_PRIOR = (
    np.log(P['macro_prior_outage_scale']),
    np.log(72.),
    P['macro_prior_tail_logit'],
)
MONTE_CARLO_BOUNDS = {
    'wind_fragility_median': (46.4, 69.6),
    'flood_fragility_median': (.18, .42),
    'storm_cloud_transmittance': (.15, .55),
    'pv_pr_ghi': (.72, .88),
    'bess_rt_eff_inv': (1/.96, 1/.84),
    'road_flood_depth_thresh': (.2, .4),
    'tau_clear': (36., 108.),
    'tau_repair': (.7, 1.3),
    'diim_sector_amp': (.7, 1.3),
    'voll_usd_mwh': (5000., 20000.),
    'gamma_road': (4., 12.),
    'overhead_share': (0., 1.),
    'macro_outage_scale': (.05, .20),
    'macro_tau_struct_h': (36., 120.),
    'macro_tail_logit': (-2., 0.),
}
# The LHS column is a common unit rank; each city maps it to its physical range.
OVERHEAD_BOUNDS_BY_CITY = {
    'hongkong': (.08, .25),
    'london': (.15, .50),
}
# Each of these metrics integrates the same full scenario ladder once per draw.
# The repeated L3/L5 display rows therefore represent a single annual test.
ANNUAL_PRCC_OUTPUTS = (
    'bcr_12k',
    'bcr_voll_draw',
    'bcr_dual_use_12k',
    'bcr_dual_use_voll_draw',
    'fpv_quota25_bcr_12k',
)
EXPLORATORY_PRCC_SCOPE = (
    'Exploratory simulator sensitivity association under the joint prior draws'
)
MACRO_PRIOR_METADATA = {
    'macro_outage_scale': (P['macro_prior_outage_scale'], 'multiplier'),
    'macro_tau_struct_h': (72., 'h'),
    'macro_tail_logit': (P['macro_prior_tail_logit'], 'logit'),
}
VALUATION_INDEX_BASIS = (
    'Scenario-weighted annualized valuation index from the truncated marginal '
    'RP10–RP1000 ladder; compound joint probabilities are unvalidated'
)


def relative_receipts(receipts, repo=REPO):
    """Use portable logical paths while preserving the receipt's byte identity."""
    return [
        {**receipt, 'path': Path(receipt['path']).relative_to(repo).as_posix()}
        for receipt in receipts
    ]


def runtime_inventory():
    """Fingerprint import dependencies separately from the frozen physical inputs."""
    import pvlib

    service = REPO / '_sandbox/2026-10-31-sim-service/zs'
    inputs = relative_receipts([
        fingerprint(service / name) for name in ('__init__.py', 'config.py')
    ])
    isolated_root = ROOT / 'review/v5-runtime/pylibs'
    distributions = [
        distribution for distribution in metadata.distributions(path=[str(isolated_root)])
        if distribution.metadata['Name'].lower() == 'pvlib'
    ]
    if len(distributions) > 1:
        raise RuntimeError('More than one pvlib distribution in the isolated runtime')
    isolated = None
    if distributions:
        distribution = distributions[0]
        if not distribution.files:
            raise RuntimeError('Isolated pvlib installation has no file inventory')
        files = sorted(distribution.locate_file(entry) for entry in distribution.files
                       if entry.suffix != '.pyc')
        isolated = {
            'path': isolated_root.relative_to(REPO).as_posix(),
            'version': distribution.version,
            'files': relative_receipts([fingerprint(file) for file in files]),
        }
    active = Path(pvlib.__file__).resolve()
    pvlib_inventory = {
        'version': pvlib.__version__,
        'import_source': 'isolated_installation' if active.is_relative_to(isolated_root)
                         else 'python_environment',
        'isolated_installation': isolated,
    }
    return inputs, {'pvlib': pvlib_inventory}


def physical_parameter_bounds():
    """Report physical bounds for every sampled parameter in the run manifest."""
    return {**MONTE_CARLO_BOUNDS, 'overhead_share': OVERHEAD_BOUNDS_BY_CITY}


def export(name,frame,flags):
 frame=frame.copy()
 for original,explicit in [('t95_dynamic_days','grid_t95_days'),('coupled_t95_days','coupled_grid_t95_days'),('uncoupled_t95_days','uncoupled_grid_t95_days'),('delta_t95_days','delta_grid_t95_days')]:
  if original in frame:frame[explicit]=frame[original];frame[original+'_definition']='Legacy alias: initially affected GRID cohort, independent of portfolio; not critical-service T95'
 if 'output' in frame:frame['output_metric_scope']=np.where(frame.output.isin(['t95_dynamic_days','grid_t95_days','delta_t95_days','delta_grid_t95_days']),'Grid initially disrupted cohort; not portfolio service','See output name and source class')
 if 'city' in frame and not set(frame.city.dropna())<=set(CITIES):raise ValueError('Out-of-scope city')
 for key,value in flags.items():
  if key not in frame:frame[key]=value
 if 'source_class' not in frame:frame['source_class']='conditional_coupled_scenario'
 frame['private_feeder_scada_validated']=False
 frame.to_csv(TABLES/(name+'.csv'),index=False)
 return frame


def hazard_inputs(city,level):
 f=forcing_table_cached();q=f[f.city.eq(city)&f.level.eq(level)].set_index('hazard_type')
 gust=q.loc['typhoon_wind','macro_gust_covariate_ms']
 return float(gust),float(q.loc['pluvial_flood','rainfall_60m_mm'])


def run_case(city, level, sites, theta=THETA_PRIOR, params=None, onset=14.,
             thermal=0., uncoupled=False, all_economics=True, *,
             feedback_beta=None, return_frames=True):
    p = {**P, **(params or {})}
    top, network = network_state(city, level, p)
    gust, rain = hazard_inputs(city, level)
    grid = grid_trajectory(
        theta, city, gust, rain, network, p,
        static=uncoupled or p.get('road_only_freeze', False),
        feedback_beta=feedback_beta,
    )
    screened = allocation(sites, city, level, p, True)
    unscreened = allocation(sites, city, level, {**p, 'fpv_min_share': 0.}, False)
    summaries, frames, economic = [], [], []
    for pid, portfolio in enumerate(PORTFOLIOS):
        compute_economics = all_economics or pid in (0, 6, 7)
        frame, summary = dispatch(
            city, pid, network, grid, screened, unscreened, onset, thermal,
            p, uncoupled, return_frame=return_frames or compute_economics,
        )
        summary.update(
            bess_recharge_72h_mwh=summary['bess_charge_offgrid_mwh'],
            bess_recharge_72h_mwh_definition='Legacy alias: expected PV charging strictly before grid reconnection',
            level=level,
            source_class='uncoupled_modular_scenario' if uncoupled else 'coupled_conditional_scenario',
            t95_dynamic_days=grid['t95_days'],
            is_right_censored=grid['is_right_censored'],
            macro_gust_covariate_ms=gust,
            gust_covariate_statistic=macro_wind_basis(city),
        )
        summaries.append(summary)
        if return_frames:
            frames.append(frame.assign(
                city=city, level=level, portfolio=portfolio, portfolio_index=pid,
                onset_hour=onset, thermal_surge_c=thermal,
            ))
        if compute_economics:
            econ = economic_recovery(city, frame, grid, p, uncoupled)
            econ.update(
                city=city, level=level, portfolio=portfolio, portfolio_index=pid,
                t95_dynamic_days=grid['t95_days'],
                is_right_censored=grid['is_right_censored'], t95_basis=grid['t95_basis'],
            )
            economic.append(econ)
    hourly = pd.concat(frames, ignore_index=True) if return_frames else None
    return pd.DataFrame(summaries), hourly, pd.DataFrame(economic), top, network, grid


def topology_results(city,level,top,network,grid):
 from .v5_network import permutation_null
 load=load_profile(city)[0][(14+np.arange(72))%24]*P['critical_share'];deficit=(1-grid['grid'][:72])*load;base=float(deficit.sum());rows=top.copy()
 gain=network['ward_k2_gain_hourly'];draws=100*(permutation_null(city,level)@deficit)/base if base>0 else np.zeros((len(rows),1000))
 rows['level']=level;rows['grid_only_primary_eens_mwh']=base*rows.night_pop/rows.night_pop.sum();rows['topology_driven_k2_reduction_pct']=100*(gain@deficit)/base if base>0 else np.nan
 rows['scale']='district';records=[]
 def metrics(record,values,observed,weld):
  record.update(null_permutations=1000,null_shuffled_k2_reduction_pct=float(values.mean()),null_k2_reduction_ci95_low_pct=float(np.quantile(values,.025)),null_k2_reduction_ci95_high_pct=float(np.quantile(values,.975)),null_permutation_p_value=float((1+np.count_nonzero(values>=observed))/1001),primary_weld_edge_fraction_mean=float(np.mean(weld)),primary_weld_edge_fraction_min=float(np.min(weld)),primary_weld_edge_fraction_max=float(np.max(weld)),null_control_scope='Seeded shuffled backup-source assignments excluding each primary node; joint permutation distribution',topology_eens_basis='Matched hub-to-substation OD road routes; conditional backup gain, not private feeder topology')
  return record
 for i,record in enumerate(rows.to_dict('records')):records.append(metrics(record,draws[i],record['topology_driven_k2_reduction_pct'],[record['primary_weld_edge_fraction']]))
 for scale,key,indices in [('operator',operator,g.index.to_numpy()) for operator,g in rows.groupby('operator')]+[('city',city,rows.index.to_numpy())]:
  g=rows.loc[indices];w=g.night_pop.to_numpy();w=w/w.sum();record=dict(city=city,level=level,unit_code=key,operator=key if scale=='operator' else 'ALL',scale=scale,night_pop=float(g.night_pop.sum()),in_ward_nodes=int(g.in_ward_nodes.sum()),nearest_fallback_used=bool(g.nearest_fallback_used.any()),legacy_nearest_fallback_used=bool(g.legacy_nearest_fallback_used.any()),source_class='OSM_geometry_conditional_operator_aggregation')
  for column in ['n_power_nodes_within_3p5km','same_od_detour_factor','k2_k1_detour_ratio','topology_driven_k2_reduction_pct','primary_weld_edge_fraction']:record[column]=float(np.average(g[column],weights=w))
  record['grid_only_primary_eens_mwh']=float(g.grid_only_primary_eens_mwh.sum());records.append(metrics(record,w@draws[indices],record['topology_driven_k2_reduction_pct'],g.primary_weld_edge_fraction))
 return pd.DataFrame(records)


def correlation_rows(top):
 records=[]
 for (city,level,scale),g in top.groupby(['city','level','scale']):
  x=g.n_power_nodes_within_3p5km.to_numpy();y=g.topology_driven_k2_reduction_pct.to_numpy();null=g.null_shuffled_k2_reduction_pct.to_numpy();valid=np.isfinite(x)&np.isfinite(y)
  r,p=pearsonr(x[valid],y[valid]) if valid.sum()>2 and np.std(x[valid])>0 and np.std(y[valid])>0 else (np.nan,np.nan)
  rho,rp=spearmanr(x[valid],y[valid]) if valid.sum()>2 and np.std(x[valid])>0 and np.std(y[valid])>0 else (np.nan,np.nan)
  for metric,value in [('mesh_EENS_Pearson_r',r),('mesh_EENS_Spearman_rho',rho),('mean_topology_k2_reduction_pct',np.nanmean(y)),('mean_null_k2_reduction_pct',np.nanmean(null))]:records.append(dict(city=city,level=level,metric=metric,value=value,n=int(valid.sum()),unit='percent' if 'pct' in metric else 'correlation',status='DESCRIPTIVE_CONDITIONAL_TOPOLOGY_NOT_FEEDER_VALIDATION',scale=scale,p_value=p if metric.endswith('_r') else rp if metric.endswith('_rho') else None))
 return pd.DataFrame(records)


def risk_integral(g,metric):
 # No invented tails or compound joint-event frequencies.
 z=g.sort_values('return_period_yr',ascending=False);prob=1/z.return_period_yr.to_numpy();return float(np.trapezoid(z[metric].to_numpy(),prob))


def annual_solar_value(pf,price_factor=1.,params=None):
 p={**P,**(params or {})};city=pf.city.iloc[0];annual_yield=solar_profile(city)[0]*(p['pv_pr']/P['pv_pr'])
 # Expected annual unavailable hours from the same truncated marginal risk ladder.
 damage=pf.assign(damage=1-pf.survivable_pv_mw/np.maximum(pf.installed_pv_mw,1e-12))
 unavailable=risk_integral(damage,'damage')*p['pv_repair_h']/8760 if pf.installed_pv_mw.max()>0 else 0.
 availability=float(np.clip(1-unavailable,0,1));mwh=float(pf.installed_pv_mw.iloc[0]*annual_yield*availability)
 tariff=p['hk_tariff_usd_kwh' if city=='hongkong' else 'london_tariff_usd_kwh']*price_factor
 return mwh*1000*tariff/1e6,mwh,availability


def price_table(base,restoration):
 rows=[]
 for city,g in base.groupby('city'):
  p0=g[g.portfolio_index.eq(0)];baseline=risk_integral(p0,'city_weighted_eens_72h_mwh');er=restoration[restoration.city.eq(city)];loss0=risk_integral(er[er.portfolio_index.eq(0)],'diim_loss_usd_m');mean_route=float(topology(city)[0].d_k2_km.mean())
  for pid,pf in g.groupby('portfolio_index'):
   ref=pf[pf.level.eq(3)].iloc[0].to_dict();eal=risk_integral(pf,'city_weighted_eens_72h_mwh');avoid=baseline-eal;loss=risk_integral(er[er.portfolio_index.eq(pid)],'diim_loss_usd_m');avoided_diim=loss0-loss
   for price_name,factor in [('low',.7),('base',1.),('high',1.3)]:
    for rate in [.03,.05,.08]:
     capex,cost=annualized_cost(ref,mean_route,price_factor=factor,discount=rate);fuel=risk_integral(pf,'city_weighted_diesel_energy_mwh')*P['diesel_fuel_om_mwh']*factor/1e6;cost+=fuel;critical=float(pf[pf.level.isin([3,5])].critical_continuity_pct.mean());l3=p0[p0.level.eq(3)].city_weighted_eens_72h_mwh.iloc[0]-pf[pf.level.eq(3)].city_weighted_eens_72h_mwh.iloc[0];l5=p0[p0.level.eq(5)].city_weighted_eens_72h_mwh.iloc[0]-pf[pf.level.eq(5)].city_weighted_eens_72h_mwh.iloc[0]
     rows.append(dict(city=city,portfolio=PORTFOLIOS[int(pid)],portfolio_index=int(pid),price_scenario=price_name,price_factor=factor,discount_rate=rate,capex_usd_m=capex,annualized_total_cost_usd_m=cost,expected_annual_avoided_eens_mwh=avoid,l3_avoided_eens_mwh=l3,l5_avoided_eens_mwh=l5,critical_continuity_pct=critical,continuity_scope='Conditional disrupted-feeder continuity; EENS monetary benefit is city-weighted',l3_l5_eens_scope='City-weighted p0 times conditional feeder EENS',cost_per_avoided_mwh_l3=cost*1e6/l3 if l3>0 else None,cost_per_avoided_mwh_eal=cost*1e6/avoid if avoid>0 else None,bcr_voll_5k=avoid*5000/(cost*1e6) if cost>0 else None,bcr_voll_12k=avoid*P['voll']/(cost*1e6) if cost>0 else None,bcr_voll_20k=avoid*20000/(cost*1e6) if cost>0 else None,bcr_with_diim_12k=(avoid*.012+avoided_diim)/cost if cost>0 else None,avoided_annual_diim_usd_m=avoided_diim,source_class='reference_pricing_scenario',risk_integral_probability_low=.001,risk_integral_probability_high=.1,risk_integral_basis=VALUATION_INDEX_BASIS,benefit_cost_is_social_welfare=False,diim_voll_overlap_not_identified=True))
 out=pd.DataFrame(rows)
 for idx,row in out.iterrows():
  pf=base[base.city.eq(row.city)&base.portfolio_index.eq(row.portfolio_index)]
  value,mwh,availability=annual_solar_value(pf,row.price_factor);cost=row.annualized_total_cost_usd_m;avoid=row.expected_annual_avoided_eens_mwh
  out.loc[idx,'annual_bluesky_solar_value_usd_m']=value;out.loc[idx,'annual_bluesky_solar_generation_mwh']=mwh;out.loc[idx,'annual_pv_availability']=availability
  out.loc[idx,'net_annualized_cost_signed_usd_m']=cost-value;out.loc[idx,'net_resilience_annualized_cost_usd_m']=max(0,cost-value)
  out.loc[idx,'net_cost_per_avoided_mwh_eal']=max(0,cost-value)*1e6/avoid if avoid>0 else np.nan
  for suffix,voll in [('5k',5000),('12k',12000),('20k',20000)]:
   benefit=value+avoid*voll/1e6;out.loc[idx,'total_annual_benefit_voll_'+suffix+'_usd_m']=benefit
   out.loc[idx,'bcr_dual_use_voll_'+suffix]=benefit/cost if cost>0 else np.nan
   out.loc[idx,'bcr_resilience_only_voll_'+suffix]=row['bcr_voll_'+suffix]
  out.loc[idx,'bcr_resilience_only_with_diim_12k']=row.bcr_with_diim_12k
  out.loc[idx,'bcr_dual_use_with_diim_12k']=(value+avoid*.012+row.avoided_annual_diim_usd_m)/cost if cost>0 else np.nan
 out['annual_solar_value_basis']='Full city-normalized PV fleet; pvlib cloud-scenario annual yield; truncated RP damage times 168h repair prior; tariff and CAPEX share price factor'
 out['annual_eens_scope']='City-weighted p0 times conditional disrupted-feeder EENS'
 out['valuation_boundary']='citywide_p0_weighted_scenario_index'
 out['expected_annual_avoided_eens_mwh_definition']='Legacy column name for the scenario-weighted annualized avoided EENS index'
 out['is_pareto_efficient']=True
 for _,ix in out.groupby(['city','price_scenario','discount_rate']).groups.items():
  g=out.loc[ix]
  for idx,a in g.iterrows():
   no_worse=(g.annualized_total_cost_usd_m<=a.annualized_total_cost_usd_m+1e-9)&(g.expected_annual_avoided_eens_mwh>=a.expected_annual_avoided_eens_mwh-1e-9)&(g.critical_continuity_pct>=a.critical_continuity_pct-1e-9)
   strict=(g.annualized_total_cost_usd_m<a.annualized_total_cost_usd_m-1e-9)|(g.expected_annual_avoided_eens_mwh>a.expected_annual_avoided_eens_mwh+1e-9)|(g.critical_continuity_pct>a.critical_continuity_pct+1e-9)
   out.loc[idx,'is_pareto_efficient']=not (no_worse&strict).any()
 out['is_pareto_efficient_dual_use']=True
 for _,ix in out.groupby(['city','price_scenario','discount_rate']).groups.items():
  g=out.loc[ix]
  for idx,a in g.iterrows():
   no_worse=(g.net_annualized_cost_signed_usd_m<=a.net_annualized_cost_signed_usd_m+1e-9)&(g.expected_annual_avoided_eens_mwh>=a.expected_annual_avoided_eens_mwh-1e-9)&(g.critical_continuity_pct>=a.critical_continuity_pct-1e-9)
   strict=(g.net_annualized_cost_signed_usd_m<a.net_annualized_cost_signed_usd_m-1e-9)|(g.expected_annual_avoided_eens_mwh>a.expected_annual_avoided_eens_mwh+1e-9)|(g.critical_continuity_pct>a.critical_continuity_pct+1e-9)
   out.loc[idx,'is_pareto_efficient_dual_use']=not (no_worse&strict).any()
 stable=out.groupby(['city','portfolio']).is_pareto_efficient.all();out['pareto_representative_after_exact_duplicate_removal']=out.is_pareto_efficient & ~out.duplicated(['city','price_scenario','discount_rate','annualized_total_cost_usd_m','expected_annual_avoided_eens_mwh','critical_continuity_pct'])
 out['pareto_robust_across_price_discount']= [bool(stable.loc[(r.city,r.portfolio)]) for r in out.itertuples()]
 return out


def prcc(x,y):
 n,k=x.shape
 if n<=k+2:return np.full(k,np.nan),np.full(k,np.nan)
 if np.std(y)<1e-12:return np.full(k,np.nan),np.full(k,np.nan)
 ranks=np.column_stack([rankdata(x[:,i]) for i in range(k)]);target=rankdata(y);coeff=[];pvalues=[]
 for i in range(k):
  controls=np.column_stack([np.ones(n),np.delete(ranks,i,axis=1)]);rx=ranks[:,i]-controls@np.linalg.lstsq(controls,ranks[:,i],rcond=None)[0];ry=target-controls@np.linalg.lstsq(controls,target,rcond=None)[0]
  if np.std(rx)<1e-12 or np.std(ry)<1e-12:r,p=np.nan,np.nan
  else:
   r=float(np.corrcoef(rx,ry)[0,1]);df=n-k-1;p=float(2*student_t.sf(abs(r)*np.sqrt(df/max(1-r*r,1e-15)),df))
  coeff.append(r);pvalues.append(p)
 return np.array(coeff),np.array(pvalues)


def lhs_draws(n, *, overhead_bounds=(0., 1.)):
    """Pair identical 15-dimensional unit-rank draws across cities."""
    bounds = {**MONTE_CARLO_BOUNDS, 'overhead_share': overhead_bounds}
    limits = np.array(list(bounds.values()), dtype=float)
    if n < 1:
        raise ValueError('At least one joint prior draw is required')
    unit = qmc.LatinHypercube(len(bounds), seed=int(P['seed'])).random(n)
    return pd.DataFrame(qmc.scale(unit, limits[:, 0], limits[:, 1]), columns=list(bounds))


def draw_case_inputs(city, draw, *, overhead_equalized=False):
    """Translate one labeled joint draw into dispatch parameters and macro theta."""
    overhead_quantile = draw['overhead_share']
    if overhead_equalized:
        overhead = overhead_quantile
    else:
        low, high = OVERHEAD_BOUNDS_BY_CITY[city]
        # Keep the registered decimal widths used for the paired V5.4 draws.
        overhead = low + round(high - low, 12) * overhead_quantile
    theta = (
        np.log(draw['macro_outage_scale']),
        np.log(draw['macro_tau_struct_h']),
        draw['macro_tail_logit'],
    )
    cfg = {
        'wind_median': draw['wind_fragility_median'],
        'fpv_wind_median': draw['wind_fragility_median'],
        'flood_median': draw['flood_fragility_median'],
        'storm_cloud': draw['storm_cloud_transmittance'],
        'pv_pr': draw['pv_pr_ghi'],
        'bess_rt_eff': 1 / draw['bess_rt_eff_inv'],
        'road_flood_threshold': draw['road_flood_depth_thresh'],
        'tau_clear_h': draw['tau_clear'],
        'tau_repair_scale': draw['tau_repair'],
        'diim_amp': draw['diim_sector_amp'],
        'voll': draw['voll_usd_mwh'],
        'gamma_road': draw['gamma_road'],
        'overhead_share': overhead,
    }
    return theta, cfg


def bh_qvalues(p_values):
    """Apply Benjamini–Hochberg to finite p-values, keeping missing tests missing."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    if not len(finite):
        return q
    if np.any((p[finite] < 0) | (p[finite] > 1)):
        raise ValueError('BH requires p-values in [0, 1]')
    order = finite[np.argsort(p[finite], kind='stable')]
    scaled = p[order] * len(order) / np.arange(1, len(order) + 1)
    q[order] = np.minimum(1., np.minimum.accumulate(scaled[::-1])[::-1])
    return q


def adjust_prcc_fdr(result):
    """Apply within-output and distinct global BH with valuation-coupling sensitivities."""
    tests = result.loc[result['row_type'].eq('prcc'), [
        'city', 'level', 'output', 'parameter', 'prcc', 'p_value', 'n_finite',
    ]].copy()
    flag = 'valuation_parameter_effect_is_definitional'
    # Legacy callers may supply PRCC frames without the valuation flag.
    tests[flag] = result.loc[tests.index, flag].eq(True) if flag in result else False
    annual = tests['output'].isin(ANNUAL_PRCC_OUTPUTS)
    tests['scope'] = tests['level'].astype(str).where(~annual, 'annual')
    identity = ['city', 'scope', 'output', 'parameter']
    duplicates = tests.loc[tests.duplicated(identity, keep=False)]
    if not duplicates.empty:
        # Enforce one test per display level and identical annual evidence
        # before giving different display rows a common hypothesis identity.
        if duplicates.duplicated(['city', 'level', 'output', 'parameter']).any():
            raise ValueError('PRCC test has duplicate rows in one display level')
        metrics = ['prcc', 'p_value', 'n_finite', flag]
        if duplicates.groupby(identity)[metrics].nunique(dropna=False).gt(1).any().any():
            raise ValueError('Repeated annual PRCC rows describe different tests')

    unique = tests.drop_duplicates(identity).copy()
    # Prespecified flags distinguish coupled PV performance ratio and VoLL.
    # Use the parameter definition, independent of the observed PRCC.
    coupled_pv_pr = unique[flag] & unique['parameter'].eq('pv_pr_ghi')
    primary = 'fdr_bh_q_global'
    nonexact_sensitivity = 'fdr_bh_q_global_including_nonexact_valuation_coupled'
    sensitivity = 'fdr_bh_q_global_including_definitional'
    global_q_columns = [primary, nonexact_sensitivity, sensitivity]
    within_output_primary = 'fdr_bh_q_within_output_excluding_valuation_coupled'
    unique[primary] = bh_qvalues(unique['p_value'].where(~unique[flag]))
    unique[nonexact_sensitivity] = bh_qvalues(unique['p_value'].where(~coupled_pv_pr))
    unique[sensitivity] = bh_qvalues(unique['p_value'])
    n_distinct = int(unique[primary].count())
    n_nonexact_sensitivity = int(unique[nonexact_sensitivity].count())
    n_including_definitional = int(unique[sensitivity].count())
    n_finite = int(np.isfinite(tests['p_value'].astype(float)).sum())

    result = result.copy()
    result.loc[tests.index, 'prcc_hypothesis_scope'] = np.where(
        annual, 'citywide_annual_scenario_ladder', 'city_level_conditional_scenario'
    )
    result[['fdr_bh_q', within_output_primary] + global_q_columns] = np.nan
    result.loc[tests.index, global_q_columns] = (
        unique.set_index(identity)[global_q_columns]
        .reindex(pd.MultiIndex.from_frame(tests[identity]))
        .to_numpy()
    )
    for indices in tests.groupby(['city', 'level', 'output']).groups.values():
        group = tests.loc[indices]
        result.loc[indices, 'fdr_bh_q'] = bh_qvalues(group['p_value'])
        result.loc[indices, within_output_primary] = bh_qvalues(group['p_value'].where(~group[flag]))
    result.loc[tests.index, 'fdr_bh_global_distinct_finite_tests'] = n_distinct
    result.attrs['prcc_fdr_counts'] = dict(
        prcc_display_rows=len(tests),
        prcc_non_estimable_display_rows=len(tests) - n_finite,
        prcc_finite_display_rows=n_finite,
        prcc_fdr_global_annual_duplicate_finite_rows=n_finite - n_including_definitional,
        prcc_fdr_global_distinct_definitional_tests=n_including_definitional - n_distinct,
        prcc_fdr_global_distinct_nondefinitional_tests=n_distinct,
        prcc_fdr_global_distinct_finite_tests=n_distinct,
        prcc_fdr_global_distinct_valuation_coupled_tests=n_including_definitional - n_distinct,
        prcc_fdr_global_distinct_unit_or_near_unit_pv_pr_tests=(
            n_including_definitional - n_nonexact_sensitivity
        ),
        prcc_fdr_global_distinct_nonexact_voll_tests=int(
            (unique[flag] & unique['parameter'].eq('voll_usd_mwh') & unique[sensitivity].notna()).sum()
        ),
        prcc_fdr_global_distinct_non_estimable_valuation_coupled_tests=int(
            (unique[flag] & unique[sensitivity].isna()).sum()
        ),
        prcc_fdr_global_distinct_nonexact_sensitivity_tests=n_nonexact_sensitivity,
        prcc_fdr_global_distinct_tests_including_definitional=n_including_definitional,
    )
    return result, n_distinct


_EENS_TIE_TOLERANCE_MWH = 1e-9
_PAIRED_EVENTS = {
    'paired_p7_lt_p6': 'P7 EENS lower than P6 EENS',
    'paired_full_monotone': 'All seven adjacent steps strictly lower EENS from P0 through P7',
    'paired_p3_lt_p2_flip': 'P3 EENS lower than P2 EENS',
}


def paired_ordering_events(draws):
    """Test portfolio order within each joint draw, with an explicit tie tolerance."""
    eens = draws[[f'p{i}_eens_mwh' for i in range(8)]].to_numpy()
    valid = np.isfinite(eens).all(axis=1)
    tolerance = _EENS_TIE_TOLERANCE_MWH
    flags = {
        'paired_p7_lt_p6': eens[:, 6] - eens[:, 7] > tolerance,
        'paired_full_monotone': np.all(-np.diff(eens, axis=1) > tolerance, axis=1),
        'paired_p3_lt_p2_flip': eens[:, 2] - eens[:, 3] > tolerance,
    }
    events = pd.DataFrame(flags, index=draws.index, dtype='boolean')
    events.loc[~valid, :] = pd.NA
    return events


def monte_carlo(sites, n):
 names=list(MONTE_CARLO_BOUNDS)
 sample=lhs_draws(n).to_dict('records');draws=[]
 for city in CITIES:
  route=float(topology(city)[0].d_k2_km.mean())
  for draw,values in enumerate(sample):
   theta,cfg=draw_case_inputs(city,values)
   profiles=[];econ=[];quota_profiles=[]
   for level in range(1,6):
    sm,frames,ec,top,network,grid=run_case(city,level,sites,theta,cfg,all_economics=False,return_frames=False);sm['return_period_yr']=[10,50,100,500,1000][level-1];ec['return_period_yr']=sm.return_period_yr.iloc[0];profiles.append(sm);econ.append(ec)
    qcfg={**cfg,'fpv_min_share':.25};qa=allocation(sites,city,level,qcfg,True);_,qm=dispatch(city,6,network,grid,qa,qa,params=qcfg,return_frame=False);qm.update(level=level,return_period_yr=sm.return_period_yr.iloc[0],quota_hazard_survival=qa['hazard_survival']);quota_profiles.append(qm)
   allp=pd.concat(profiles);alle=pd.concat(econ);p0=allp[allp.portfolio_index.eq(0)];p6=allp[allp.portfolio_index.eq(6)];avoided=risk_integral(p0,'city_weighted_eens_72h_mwh')-risk_integral(p6,'city_weighted_eens_72h_mwh');ref=p6[p6.level.eq(3)].iloc[0].to_dict();solar_value,solar_mwh,solar_availability=annual_solar_value(p6,params=cfg);cap,cost=annualized_cost(ref,route,cfg);cost+=risk_integral(p6,'city_weighted_diesel_energy_mwh')*P['diesel_fuel_om_mwh']/1e6
   qp=pd.DataFrame(quota_profiles);qavoid=risk_integral(p0,'city_weighted_eens_72h_mwh')-risk_integral(qp,'city_weighted_eens_72h_mwh');qref=qp[qp.level.eq(3)].iloc[0].to_dict();_,qcost=annualized_cost(qref,route,cfg);qcost+=risk_integral(qp,'city_weighted_diesel_energy_mwh')*P['diesel_fuel_om_mwh']/1e6
   for level in [3,5]:
    us,_,ue,_,_,ug=run_case(city,level,sites,theta,cfg,uncoupled=True,all_economics=False,return_frames=False);us=us.set_index('portfolio_index');ue=ue.set_index('portfolio_index')
    g=allp[allp.level.eq(level)].set_index('portfolio_index');e=alle[alle.level.eq(level)].set_index('portfolio_index');row=dict(city=city,level=level,draw=draw,**values,survivable_pv_pct=100*allocation(sites,city,level,cfg,True)['hazard_survival'],p4_continuity_pct=g.loc[4,'critical_continuity_pct'],p6_eens_72h_mwh=g.loc[6,'eens_72h_mwh'],t95_dynamic_days=e.loc[7,'t95_dynamic_days'],coupled_diim_usd_m=e.loc[7,'diim_loss_usd_m'],matched_boundary_diim_increment_usd_m=e.loc[7,'matched_boundary_sector_propagation_increment_usd_m'],cost_per_avoided_mwh=cost*1e6/avoided if avoided>0 else np.nan,bcr_12k=avoided*P['voll']/(cost*1e6) if cost>0 else np.nan,bcr_voll_draw=avoided*cfg['voll']/(cost*1e6) if cost>0 else np.nan)
    for key in ('bess_charge_offgrid_mwh','bess_charge_total_mwh','bess_recharge_72h_mwh'):
     row[key]=g.loc[6,key]
    row['overhead_share']=cfg['overhead_share'];row.update(bcr_dual_use_12k=(solar_value+avoided*.012)/cost,bcr_dual_use_voll_draw=(solar_value+avoided*cfg['voll']/1e6)/cost,annual_bluesky_solar_value_usd_m=solar_value)
    row.update({f'p{pid}_eens_mwh':g.loc[pid,'eens_72h_mwh'] for pid in range(8)})
    qr=qp[qp.level.eq(level)].iloc[0];row.update(fpv_quota25_survival_pct=100*qr.quota_hazard_survival,fpv_quota25_eens_72h_mwh=qr.eens_72h_mwh,fpv_quota25_bcr_12k=(annual_solar_value(qp,params=cfg)[0]+qavoid*P['voll']/1e6)/qcost if qcost>0 else np.nan,fpv_quota25_annualized_cost_usd_m=qcost,fpv_quota25_actual_share=qr.fpv_capacity_share)
    row.update(comparison_scope='Bundled static-clearance/load/siting ablation; not P7-versus-P6; not causal welfare',k2_only_p7_vs_p6_eens_reduction_mwh=g.loc[6,'eens_72h_mwh']-g.loc[7,'eens_72h_mwh'],k2_only_p7_vs_p6_diim_reduction_usd_m=e.loc[6,'diim_loss_usd_m']-e.loc[7,'diim_loss_usd_m'],delta_coupled_vs_uncoupled_p7_eens_mwh=us.loc[7,'eens_72h_mwh']-g.loc[7,'eens_72h_mwh'],delta_coupled_vs_uncoupled_p7_diim_usd_m=ue.loc[7,'diim_loss_usd_m']-e.loc[7,'diim_loss_usd_m'],delta_t95_days=ug['t95_days']-e.loc[7,'t95_dynamic_days'] if not (ug['is_right_censored'] or e.loc[7,'is_right_censored']) else np.nan);draws.append(row)
   if draw%50==0:print('V5 Monte Carlo',city,draw,'/',n,flush=True)
 raw=pd.DataFrame(draws)
 raw['grid_t95_days']=raw.t95_dynamic_days
 raw['delta_grid_t95_days']=raw.delta_t95_days
 raw['valuation_index_basis']=VALUATION_INDEX_BASIS
 raw['macro_scenario_parameter_source']='joint_fit_free_prior_draw'
 raw=pd.concat([raw,paired_ordering_events(raw)],axis=1)
 rows=[];outputs=['bcr_dual_use_12k','bcr_dual_use_voll_draw','annual_bluesky_solar_value_usd_m','survivable_pv_pct','p4_continuity_pct','p6_eens_72h_mwh','t95_dynamic_days','coupled_diim_usd_m','cost_per_avoided_mwh','bcr_12k','bcr_voll_draw','delta_coupled_vs_uncoupled_p7_eens_mwh','delta_coupled_vs_uncoupled_p7_diim_usd_m','delta_t95_days','matched_boundary_diim_increment_usd_m','k2_only_p7_vs_p6_eens_reduction_mwh','k2_only_p7_vs_p6_diim_reduction_usd_m','fpv_quota25_survival_pct','fpv_quota25_eens_72h_mwh','fpv_quota25_bcr_12k','fpv_quota25_annualized_cost_usd_m','grid_t95_days','delta_grid_t95_days','bess_charge_offgrid_mwh','bess_charge_total_mwh','bess_recharge_72h_mwh']+[f'p{i}_eens_mwh' for i in range(8)]
 for (city,level),g in raw.groupby(['city','level']):
  for output in outputs:
   y=g[output].to_numpy();valid=np.isfinite(y);q=np.quantile(y[valid],[.025,.5,.975]) if valid.any() else [np.nan]*3
   rows.append(dict(city=city,level=level,row_type='summary',output=output,parameter=None,n=n,n_drawn=n,n_finite=int(valid.sum()),median=q[1],mean=float(np.mean(y[valid])) if valid.any() else np.nan,ci95_low=q[0],ci95_high=q[2],prcc=None,p_value=None,status='PARAMETER_PRIOR_UNCERTAINTY_NOT_EMPIRICAL_CONFIDENCE'))
  for event,definition in _PAIRED_EVENTS.items():
   valid=g[event].dropna()
   event_count=int(valid.sum())
   rows.append(dict(
       city=city, level=level, row_type='paired_ordering', output=event+'_pct',
       n=len(valid), n_drawn=n, n_finite=len(valid), n_event=event_count,
       value_pct=100*event_count/len(valid) if len(valid) else np.nan,
       tie_tolerance_mwh=_EENS_TIE_TOLERANCE_MWH, ordering_event=definition,
       status='JOINT_PRIOR_DRAW_RATE_NOT_EMPIRICAL_PROBABILITY',
   ))
  # grid_t95_days is the canonical restoration endpoint. Its legacy alias
  # remains in interval summaries but is not counted as a second PRCC test.
  for output in ('p6_eens_72h_mwh', 'grid_t95_days', *ANNUAL_PRCC_OUTPUTS):
   y=g[output].to_numpy()
   valid=np.isfinite(y)
   n_valid=int(valid.sum())
   r,p=prcc(g[names].to_numpy()[valid],y[valid])
   for i,name in enumerate(names):
    if np.isfinite(r[i]):
     status='SPEARMAN_PARTIAL_RANK_CONDITIONAL_PARAMETER_SENSITIVITY'
    elif n_valid<=len(names)+2:
     status='INSUFFICIENT_FINITE_DRAWS_NOT_ESTIMABLE'
    elif np.std(y[valid])<1e-12:
     status='CONSTANT_OUTPUT_NOT_ESTIMABLE'
    else:
     status='RANK_RESIDUAL_COLLINEAR_NOT_ESTIMABLE'
    rows.append(dict(
        city=city,level=level,row_type='prcc',output=output,parameter=name,
        n=n_valid,n_drawn=n,n_finite=n_valid,prcc=r[i],p_value=p[i],
        exploratory_p_value_uncorrected=True,
        prcc_interpretation=EXPLORATORY_PRCC_SCOPE,
        valuation_effect_scope=(
            'Prespecified valuation coupling: PV performance ratio enters valuation and dispatch; '
            'VoLL enters valuation'
        ),
        valuation_parameter_effect_is_definitional=(
            (output in ('bcr_voll_draw','bcr_dual_use_voll_draw') and name=='voll_usd_mwh')
            or (output in ('bcr_dual_use_12k','bcr_dual_use_voll_draw','fpv_quota25_bcr_12k') and name=='pv_pr_ghi')
        ),
        status=status,
    ))
 result, _ = adjust_prcc_fdr(pd.DataFrame(rows))
 result['macro_scenario_parameter_source']='joint_fit_free_prior_draw'
 return result,raw


def main():
 start=time.monotonic();TABLES.mkdir(exist_ok=True);frozen=sorted([*ROOT.glob('src/v4_*.py'),*ROOT.glob('tables/v4_*.csv'),*ROOT.glob('tests/test_v4_*.py'),ROOT/'manuscript/V4_HK_LONDON_MANUSCRIPT.md']);before=[fingerprint(p) for p in frozen];source_before=source_receipts();code_before=[fingerprint(p) for p in sorted([*(ROOT/'src').glob('v5_*.py'),ROOT/'tests/test_v5_coastal_coupled.py'])];status=TABLES/'v5_run_status.json';status.write_text(json.dumps(dict(status='IN_PROGRESS',partial_tables_stale=True))+'\n')
 try:
  runtime_inputs, runtime = runtime_inventory()
  from .v5_corroboration import (corroborative_checks, corroboration_source_receipts,
      resolve_corroboration_source, CORROBORATION_CATALOG_KEY, CITY_DATA_DEFAULT)
  corroboration_rows = corroborative_checks()
  corroborative_before = corroboration_source_receipts(corroboration_rows)
  catalog_before = {**fingerprint(resolve_corroboration_source(CORROBORATION_CATALOG_KEY)),
      'path': CORROBORATION_CATALOG_KEY, 'source_path_base': 'repo',
      'role': 'source_selection_catalog'}
  corroborative_before.append(catalog_before)
  history,validation,theta_fit,fitinfo=evaluate()
  theta=np.asarray(THETA_PRIOR)
  eligible=history[history.scored_commensurate]
  flags=dict(
      macro_interval_calibrated=fitinfo['fit_performed'],
      macro_interval_calibrated_basis='historical_comparator_fit_converged',
      macro_parameter_identified=False,
      macro_parameter_identification_basis='Historical fit diagnostics only; insufficient observations for identification',
      macro_interval_loocv_hit_rate=float(eligible.loocv_interval_hit.mean()),
      macro_eligible_for_main_integration=False,
      macro_predictive_forecast_certified=False,
      macro_scenario_parameter_source='theta_prior',
      macro_fit_has_duration_tail_conflict=bool(not .5 <= history.loc[
          history.event_id.eq('HK_Mangkhut2018'),'pred_customers_interruption_gt24h'
      ].iloc[0]/13500. <= 2.),
      macro_loocv_validated=False,
      private_feeder_scada_validated=False,
  )
  historical_source='regularized_interval_fit_diagnostic_only'
  export('v5_exp0_historical_calibration_loocv',
         history.assign(macro_scenario_parameter_source=historical_source),flags)
  forcing=export('v5_hazard_forcing_table',forcing_table_cached(),flags)
  sites=export('v5_exp1_coastal_pv_physics_siting',site_table(),flags)
  summaries=[];dispatches=[];restores=[];topos=[];counter=[];onsets=[];hourly=[];quota_summaries=[];quota_restores=[]
  for city in CITIES:
   for level in range(1,6):
    sm,fr,ec,top,network,grid=run_case(city,level,sites,theta);rp=[10,50,100,500,1000][level-1];sm['return_period_yr']=rp;ec['return_period_yr']=rp;summaries.append(sm);dispatches.append(fr);restores.append(ec)
    qs,_,qe,_,_,_=run_case(city,level,sites,theta,{'fpv_min_share':.25});qs['return_period_yr']=rp;qe['return_period_yr']=rp;quota_summaries.append(qs);quota_restores.append(qe)
    if level in [3,5]:
     topos.append(topology_results(city,level,top,network,grid));u,uf,ue,_,_,ug=run_case(city,level,sites,theta,uncoupled=True)
     for mode,trajectory in [('coupled',grid),('static_clearance',ug)]:hourly.append(pd.DataFrame(dict(city=city,level=level,mode=mode,hour=np.arange(len(trajectory['grid'])),p_grid=trajectory['grid'],p_grid_city_cohort=trajectory['grid'],p_grid_feeder=trajectory['feeder'],tail_fraction=trajectory['tail_fraction'],fast_tau_h=trajectory['fast_tau_h'],structural_tau_h=trajectory['repair_tau_h'],repair_access_rate=trajectory['repair_access_rate'],road_impedance_prior=trajectory['road_impedance_prior'],road_access_idx=trajectory['road'],restored_initially_affected_fraction=trajectory['restored_fraction'],source_class='conditional_recovery_trajectory')))
     for pid in range(8):
      a=sm[sm.portfolio_index.eq(pid)].iloc[0];b=u[u.portfolio_index.eq(pid)].iloc[0];ae=ec[ec.portfolio_index.eq(pid)].iloc[0];be=ue[ue.portfolio_index.eq(pid)].iloc[0];rankc=int(sm.eens_72h_mwh.rank(method='min').iloc[pid]);ranku=int(u.eens_72h_mwh.rank(method='min').iloc[pid]);counter.append(dict(city=city,level=level,portfolio=PORTFOLIOS[pid],portfolio_index=pid,coupled_eens_72h_mwh=a.eens_72h_mwh,uncoupled_eens_72h_mwh=b.eens_72h_mwh,delta_eens_72h_mwh=b.eens_72h_mwh-a.eens_72h_mwh,delta_continuity_pct=a.critical_continuity_pct-b.critical_continuity_pct,coupled_t95_days=grid['t95_days'],uncoupled_t95_days=ug['t95_days'],delta_t95_days=ug['t95_days']-grid['t95_days'] if not (ug['is_right_censored'] or grid['is_right_censored']) else np.nan,coupled_is_right_censored=grid['is_right_censored'],uncoupled_is_right_censored=ug['is_right_censored'],t95_difference_status='NOT_IDENTIFIED_CENSORED' if (ug['is_right_censored'] or grid['is_right_censored']) else 'EXACT_WITHIN_MODEL_HORIZON',delta_diim_loss_usd_m=be.diim_loss_usd_m-ae.diim_loss_usd_m,matched_boundary_unlinked_diim_usd_m=ae.matched_boundary_unlinked_diim_usd_m,matched_boundary_sector_propagation_increment_usd_m=ae.matched_boundary_sector_propagation_increment_usd_m,static_boundary_horizon_penalty_usd_m=be.diim_loss_usd_m-ae.matched_boundary_unlinked_diim_usd_m,bundled_static_road_delta_is_causal_gain=False,coupled_rank=rankc,uncoupled_rank=ranku,planning_decision_changed=rankc!=ranku,comparison_scope='Bundled handoff/static-clearance/load/siting ablation; not an objective-only causal effect'))
     for onset in [3.,8.5,14.]:
      for thermal in [0.,4.]:
       if onset==14 and thermal==0:continue
       sx,fx,_,_,_,_=run_case(city,level,sites,theta,onset=onset,thermal=thermal,all_economics=False);summaries.append(sx);dispatches.append(fx)
    print('V5 base',city,level,flush=True)
  summary=pd.concat(summaries,ignore_index=True);frames=pd.concat(dispatches,ignore_index=True);rest=pd.concat(restores,ignore_index=True);tops=pd.concat(topos,ignore_index=True);base=summary[summary.onset_hour.eq(14)&summary.thermal_surge_c.eq(0)]
  export('v5_actual_rooftop_exposure_pool',pd.concat([rooftop_exposure_pool(c,l) for c in CITIES for l in range(1,6)],ignore_index=True),flags)
  export('v5_exp2_coupled_72h_factorial_dispatch',frames,flags);export('v5_exp2_coupled_72h_summary',summary,flags);export('v5_exp3_coupled_clearance_topology_restoration',rest,flags);export('v5_exp3_operator_topology_k2',tops,flags);export('v5_exp4_coupled_vs_uncoupled_counterfactual',pd.DataFrame(counter),flags);prices=export('v5_exp5_techno_economics_pareto',price_table(base,rest),flags)
  from .v5_solver import fixed_siting_diagnostics
  fixed_check,water_check=fixed_siting_diagnostics(sites)
  export('v5_exp1_fixed_vs_dynamic_siting_check',fixed_check,flags)
  export('v5_exp1_water_dependence_sensitivity',water_check,flags)
  export('v5_exp3_hourly_recovery_trajectories',pd.concat(hourly,ignore_index=True),flags)
  export('v5_fpv_quota25_dispatch_summary',pd.concat(quota_summaries,ignore_index=True),flags)
  qp=price_table(pd.concat(quota_summaries,ignore_index=True),pd.concat(quota_restores,ignore_index=True));qp['fpv_min_share_scenario']=.25;export('v5_fpv_quota25_techno_economics',qp,flags)
  correlations=correlation_rows(tops)
  city_topology=tops[tops.scale.eq('city')].assign(
      metric='permutation_null_city_summary',value=tops.loc[tops.scale.eq('city'),'topology_driven_k2_reduction_pct'])
  export('v5_validation_summary',pd.concat([
      validation.assign(macro_scenario_parameter_source=historical_source),
      correlations.assign(macro_scenario_parameter_source='theta_prior'),
      city_topology.assign(macro_scenario_parameter_source='theta_prior'),
  ],ignore_index=True),flags)
  from .v5_precision_experiments import (
      prior_counterfactual,single_factor_ablations,transfer_sensitivity,oat_economics,
      clearance_regime_sensitivity,state_exact_vs_fractional,two_way_feedback_sensitivity,
      equalized_cross_city,water_dependence_dispatch_sensitivity,
  )
  from .v5_corroboration import corroborative_checks
  for name,experiment in [
      ('v5_exp0_prior_vs_fitted_sensitivity',prior_counterfactual),
      ('v5_exp3_clearance_regime_sensitivity',clearance_regime_sensitivity),
      ('v5_exp3_two_way_feedback_sensitivity',two_way_feedback_sensitivity),
  ]:
   comparison=experiment(sites,theta_fit)
   export(name,comparison.assign(macro_scenario_parameter_source=comparison.parameter_source),flags)
  export('v5_exp2_state_exact_vs_fractional_eens',state_exact_vs_fractional(sites,theta),flags)
  export('v5_exp2_water_dependence_dispatch_sensitivity',
         water_dependence_dispatch_sensitivity(sites,theta),flags)
  export('v5_exp4_single_factor_ablations',single_factor_ablations(sites,theta),flags)
  export('v5_exp2_p7_transfer_sensitivity',transfer_sensitivity(sites,theta),flags)
  export('v5_exp5_oat_tea_elasticity',oat_economics(base),flags)
  export('v5_corroborative_external_checks',corroboration_rows,flags)
  from .v5_dispatch_economics_sensitivity import sizing_dispatch_sensitivity,conditional_incremental_bcr
  export('v5_exp2_sizing_and_dispatch_sensitivity',sizing_dispatch_sensitivity(sites,theta),flags)
  export('v5_exp5_conditional_incremental_bcr',conditional_incremental_bcr(base,prices),flags)
  from .v5_network_sensitivity import weld_and_null_sensitivity,weld_bridge_vs_shortcut_audit
  export('v5_exp3_weld_and_null_sensitivity',weld_and_null_sensitivity(theta),flags)
  export('v5_exp3_weld_bridge_vs_shortcut_audit',weld_bridge_vs_shortcut_audit(theta),flags)
  n=int(os.environ.get('V5_MC_DRAWS',str(int(P['mc_n']))))
  mc,draws=monte_carlo(sites,n)
  export('v5_exp6_mc_uncertainty_prcc',mc,flags)
  export('v5_exp6_mc_draws',draws,flags)
  equalized=equalized_cross_city(sites,theta,draws)
  export('v5_exp6_equalized_cross_city_ablation',
         equalized.assign(macro_scenario_parameter_source='joint_fit_free_prior_draw'),flags)
  extra=[]
  for name,(nominal,unit) in MACRO_PRIOR_METADATA.items():
   low,high=MONTE_CARLO_BOUNDS[name]
   extra.append(dict(
       module=0,parameter_name=name,symbol=name,value=nominal,unit=unit,
       uncertainty_distribution='uniform_joint_lhs_sensitivity',
       uncertainty_low=low,uncertainty_high=high,
       source_or_citation='Registered fit-free engineering prior and V5.4 scenario bounds',
       source_class='engineering_prior_scenario',
       active_in_current_run=True,
       used_in='Nominal outage/repair scenario and jointly sampled draw-level macro parameters',
       notes='Fixed nominal practice scenario; sensitivity limits are not empirical confidence bounds',
   ))
  export('v5_parameter_registry',pd.concat([pd.DataFrame(ROWS+inherited_registry()),pd.DataFrame(extra)],ignore_index=True),flags)
  exclusions=pd.DataFrame([dict(city='hongkong',event='2022 Yuen Long cable-bridge fire',reason='Non-weather fault; excluded from weather calibration'),dict(city='london',event='2019 LFDD',reason='Frequency/relay grid event; excluded from weather calibration'),dict(city='london',event='2013/14 winter Thames Barrier closure aggregate',reason='Multi-event defense-operation context, not an identified outage event')]);export('v5_historical_exclusions',exclusions,flags)
  assert code_before==[fingerprint(p) for p in sorted([*(ROOT/'src').glob('v5_*.py'),ROOT/'tests/test_v5_coastal_coupled.py'])],'Source code changed during run; outputs are stale'
  assert source_before==source_receipts(),'Read-only physical input evidence changed'
  assert before==[fingerprint(p) for p in frozen],'Frozen V4 evidence changed'
  assert (runtime_inputs, runtime)==runtime_inventory(),'Runtime inputs changed during production'
  assert corroborative_before[:-1] == corroboration_source_receipts(corroborative_checks()), 'Corroboration inputs changed during production'
  assert catalog_before['sha256'] == fingerprint(resolve_corroboration_source(CORROBORATION_CATALOG_KEY))['sha256'], 'Corroboration catalog changed during production'
  manifest=dict(
      status='COMPLETE',runtime_seconds=time.monotonic()-start,
      monte_carlo_draws_per_city=n,monte_carlo_parameter_count=len(MONTE_CARLO_BOUNDS),
      monte_carlo_parameter_bounds=physical_parameter_bounds(),
      parameter_sampling_basis='Paired 15-dimensional Latin hypercube of fit-free prior ranges',
      prcc_fdr_group_scope='Estimable tests within each city, level, and output',
      prcc_fdr_group_excluding_valuation_coupled_scope=(
          'Estimable tests within each city, level, and output, excluding prespecified valuation coupling'
      ),
      overhead_sampling_basis='Shared unit ranks mapped to city-specific physical overhead bounds',
      prcc_fdr_global_scope=(
          'Distinct estimable tests across cities, levels and outputs, with each citywide annual '
          'valuation hypothesis counted once across L3 and L5 display rows. The primary family '
          'excludes all prespecified valuation coupling. The non-unit VoLL sensitivity includes '
          'estimable VoLL-inclusive BCR definitions and excludes the prespecified unit or near-unit '
          'PV performance-ratio definitions. The full sensitivity includes all estimable tests.'
      ),
      **mc.attrs['prcc_fdr_counts'],
      prcc_interpretation=EXPLORATORY_PRCC_SCOPE,
      prcc_built_in_negative_control=dict(
          city='london', level=5, output='p6_eens_72h_mwh', parameter='macro_outage_scale',
          mechanism='The outage scale enters only p0, with zero effect on conditional EENS.',
          interpretation=(
              'Finite-sample Latin hypercube rank-residual correlation can produce '
              'small exploratory p- and q-values under a zero-effect mechanism.'
          ),
      ),
      file_receipt_path_base='repository_root',
      seed=P['seed'],source_before_after_identical=True,
      source_inputs=relative_receipts(source_before),
      frozen_v4_before=relative_receipts(before),frozen_v4_unchanged=True,
      runtime_inputs=runtime_inputs,runtime=runtime,
      corroborative_inputs=corroborative_before,corroborative_inputs_unchanged=True,
      external_carriers={'city-data': {'environment_variable': 'ZEUS_CITY_DATA',
          'default_repository_relative_path': CITY_DATA_DEFAULT.as_posix()}},
      macro_parameters=theta.tolist(),macro_parameter_source='theta_prior',
      macro_parameters_historical_fit=theta_fit.tolist(),macro_fit=fitinfo,flags=flags,
      baseline_road_grid_feedback_beta=0.,
      max_power_balance_residual_mw=float(summary.max_balance_residual_mw.max()),
      max_pv_balance_residual_mw=float(summary.max_pv_balance_residual_mw.max()),
      code=relative_receipts(code_before),
      outputs=relative_receipts([fingerprint(p) for p in sorted(TABLES.glob('v5_*.csv'))]),
      source_limits=[
          'Stored weather/flood fields are conditional reconstructions, not independent hazard truth',
          'London storm-surge dashboard reuses a scaled pluvial template; absolute surge datum absent',
          'CNE nine-sector coefficients and GDP/output equivalence remain assumptions',
          'No point T95 labels; heterogeneous macro validation is not feeder validation',
          VALUATION_INDEX_BASIS,
          'Full London OSM substations replace legacy 125-node truncation; LDN02 fallback is historical',
      ],
  )
  (TABLES/'v5_run_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');status.write_text(json.dumps(dict(status='COMPLETE',partial_tables_stale=False,outputs=manifest['outputs']),indent=2)+'\n');print(json.dumps({k:manifest[k] for k in ['status','runtime_seconds','monte_carlo_draws_per_city','flags','max_power_balance_residual_mw','max_pv_balance_residual_mw']},indent=2))
 except Exception as exc:
  status.write_text(json.dumps(dict(status='FAILED',partial_tables_stale=True,error=repr(exc)))+'\n');raise

if __name__=='__main__':main()
