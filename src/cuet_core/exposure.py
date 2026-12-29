"""Conservative GEM allocation on research GADM polygons; raw attributes stay null.

OTHER buildings participate in each occupancy pool with the local GEM floor-area
mix. Every district/occupancy pool is normalized separately, preserving all GEM
controls despite differences between rendered GBA geometry and GEM inventory.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
from .data_loader import ROOT, REPO, ORIGIN, KX, KY, DISTRICTS, fingerprint

import os
CITY_DATA = Path(os.environ.get("CUET_CITY_DATA", REPO / "paper3_hongkong_zeus/inputs/city-data"))
GADM = CITY_DATA/'gdp/GDP_percapita_ADM2_1990-2022.gpkg'
GEM = REPO/'_sandbox/2026-10-29-citytwin/data/raw/gem/East_Asia_Hong_Kong/Exposure_Summary_Adm1.csv'
LABEL = 'GEM_v2026_18district_occupancy_downscaled_on_GBA_3D_floor_area_with_GADM_v4.1_ADM2_districts'


def district_polygons():
    # This archive encodes Hong Kong's iso3 as CHN: select GID, never iso3.
    d = pyogrio.read_dataframe(GADM, where="GID_2 LIKE 'HKG.%'")
    names = [x[0] for x in DISTRICTS]
    if len(d) != 18 or set(d.NAME_2) != set(names):
        raise ValueError('GADM district identity mismatch')
    d['district_proxy'] = d.NAME_2.map(names.index)
    return d.sort_values('district_proxy').reset_index(drop=True)


def assign_district(frame, polygons):
    if not frame.index.is_unique:raise ValueError('Unique frame index required')
    if not np.isfinite(frame[['lon','lat']].to_numpy()).all():raise ValueError('Finite coordinates required')
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(frame.lon, frame.lat), crs=4326, index=frame.index)
    p = polygons[['district_proxy','geometry']].to_crs(4326)
    joined = gpd.sjoin(points, p, how='left', predicate='intersects')
    # Polygon-border points may intersect two districts: deterministic lower ID.
    hit = joined.groupby(level=0).district_proxy.min().reindex(frame.index)
    missing = hit.isna()
    if missing.any():
        nearest = gpd.sjoin_nearest(points[missing].to_crs(2326), p.to_crs(2326), how='left')
        hit.loc[missing] = nearest.groupby(level=0).district_proxy.min()
    return hit.to_numpy(dtype=int), missing.to_numpy()


def allocate(w):
    b = w['buildings']; polygons = district_polygons()
    if not np.isfinite(b[['height_m','footprint_m2']].to_numpy()).all() or (b.footprint_m2<=0).any() or (b.height_m<0).any():raise ValueError('Invalid height/footprint allocation support')
    if not b.use.isin(['RES','COM','IND','OTHER']).all():raise ValueError('Unknown allocation use code')
    if 'lon' in b or 'lat' in b:raise ValueError('Allocate requires original decoded coordinates; existing raw coordinates will not be overwritten')
    b['lon'] = ORIGIN[0]+b.x/KX; b['lat'] = ORIGIN[1]+b.y/KY
    b['district_proxy'], b['district_nearest_fallback'] = assign_district(b, polygons)
    b['est_floor_area_m2'] = b.footprint_m2*np.maximum(1,np.rint(b.height_m/3.2))
    controls = pd.read_csv(GEM)
    required=['TOTAL_AREA_SQM','OCCUPANTS_TOTAL','TOTAL_REPL_COST_USD','BLDG_REPL_COST_USD','COST_CONTENTS_USD']
    if not np.isfinite(controls[required].to_numpy()).all() or (controls[required]<0).any().any() or (controls.TOTAL_AREA_SQM<=0).any():raise ValueError('Null/nonfinite/negative GEM control')
    if len(controls)!=54 or set(controls.OCCUPANCY)!=set(['RES','COM','IND']):raise ValueError('Expected 54 district x RES/COM/IND controls')
    residual=controls.TOTAL_REPL_COST_USD-controls.BLDG_REPL_COST_USD-controls.COST_CONTENTS_USD
    if not np.allclose(controls.TOTAL_REPL_COST_USD,controls.BLDG_REPL_COST_USD+controls.COST_CONTENTS_USD,rtol=2e-5,atol=1):raise ValueError('GEM components differ beyond recorded source rounding tolerance')
    controls['district'] = controls.NAME_1.str.replace('&','and',regex=False)
    b['allocated_population'] = 0.; b['allocated_stock_usd'] = 0.; b['allocated_building_cost_usd']=0.; b['allocated_contents_usd']=0.
    if controls.duplicated(['district','OCCUPANCY']).any() or controls.district.nunique()!=18:raise ValueError('Duplicate/missing GEM district occupancy control')
    for occupancy in ['RES','COM','IND']:
        for attribute in ['population','stock_usd','building_cost_usd','contents_usd']:b[f'allocated_{attribute}_{occupancy}']=0.
    audit = []
    for district, group in controls.groupby('district'):
        idx = [x[0] for x in DISTRICTS].index(district)
        local = b.district_proxy.eq(idx).to_numpy()
        for row in group.itertuples():
            mix = row.TOTAL_AREA_SQM/group.TOTAL_AREA_SQM.sum()
            eligible = np.where(b.use.eq(row.OCCUPANCY),1.,np.where(b.use.eq('OTHER'),mix,0.))
            weight = b.est_floor_area_m2.to_numpy()*eligible*local
            if weight.sum() <= 0:
                raise ValueError(f'No allocation support for {district}/{row.OCCUPANCY}')
            share = weight/weight.sum()
            b['allocated_population'] += share*row.OCCUPANTS_TOTAL
            b['allocated_stock_usd'] += share*row.TOTAL_REPL_COST_USD
            b['allocated_building_cost_usd'] += share*row.BLDG_REPL_COST_USD
            b['allocated_contents_usd'] += share*row.COST_CONTENTS_USD
            for attribute,value in [('population',row.OCCUPANTS_TOTAL),('stock_usd',row.TOTAL_REPL_COST_USD),('building_cost_usd',row.BLDG_REPL_COST_USD),('contents_usd',row.COST_CONTENTS_USD)]:b[f'allocated_{attribute}_{row.OCCUPANCY}']+=share*value
            audit.append(dict(district=district,occupancy=row.OCCUPANCY,
                population_control=row.OCCUPANTS_TOTAL,stock_control_usd=row.TOTAL_REPL_COST_USD,building_cost_control_usd=row.BLDG_REPL_COST_USD,contents_control_usd=row.COST_CONTENTS_USD,component_residual_usd=row.TOTAL_REPL_COST_USD-row.BLDG_REPL_COST_USD-row.COST_CONTENTS_USD,
                allocated_population=float((share*row.OCCUPANTS_TOTAL).sum()),
                allocated_stock_usd=float((share*row.TOTAL_REPL_COST_USD).sum()),
                allocation_basis=LABEL))
    cells = w['cells']
    if cells[['gx','gy']].isna().any().any() or cells.duplicated(['gx','gy']).any():raise ValueError('Invalid cell key')
    keys = pd.MultiIndex.from_frame(cells[['gx','gy']])
    if not pd.MultiIndex.from_frame(b[['gx','gy']]).isin(keys).all():raise ValueError('Building cell key missing')
    for col in ['allocated_population','allocated_stock_usd','allocated_building_cost_usd','allocated_contents_usd','est_floor_area_m2']:
        cells[col] = b.groupby(['gx','gy'])[col].sum().reindex(keys,fill_value=0).to_numpy()
        if not np.isclose(cells[col].sum(skipna=False),b[col].sum(skipna=False),rtol=1e-10):raise ValueError('Cell allocation conservation failed: '+col)
    for key in ['cells','facilities','lines','roads']:
        f=w[key]; f['district_proxy'],f['district_nearest_fallback']=assign_district(f,polygons)
    # Islands is split geographically: Lamma is HKE; Lantau remains CLP.
    for f in [b,cells,w['facilities']]:
        island_hke = f.district_proxy.eq(17)&f.lon.between(114.08,114.17)&f.lat.lt(22.25)
        f['operator'] = np.where(f.district_proxy.isin([0,1,2,3])|island_hke,'HKEI','CLP')
    # Electricity nearest-catchment assignments cannot cross operator territory.
    from scipy.spatial import cKDTree
    facilities=w['facilities'];indices=w['catch']['power'].copy()
    if not isinstance(indices,np.ndarray) or indices.shape!=(len(cells),) or not np.issubdtype(indices.dtype,np.integer):raise ValueError('Invalid electricity catchment index array')
    for operator in ['CLP','HKEI']:
        available=np.flatnonzero(facilities.operator.eq(operator)&facilities.subtype.eq('变电站'))
        mask=cells.operator.eq(operator).to_numpy()
        if not len(available):raise ValueError('Missing operator substations')
        indices[mask]=available[cKDTree(facilities.iloc[available][['x','y']]).query(cells.loc[mask,['x','y']])[1]]
    if not np.array_equal(facilities.operator.to_numpy()[indices],cells.operator.to_numpy()):raise ValueError('Cross-operator electricity catchment')
    w['catch']['power']=indices
    w.pop('mapping',None)
    cell_lookup=pd.Series(np.arange(len(cells)),index=pd.MultiIndex.from_frame(cells[['gx','gy']]))
    b['cell']=cell_lookup.reindex(pd.MultiIndex.from_frame(b[['gx','gy']])).to_numpy()
    if b.cell.isna().any():raise ValueError('Unassigned building cell')
    crosswalk=b.groupby(['district_proxy','cell'])[['allocated_population','allocated_stock_usd','est_floor_area_m2','footprint_m2']].sum().reset_index()
    for col in ['allocated_population','allocated_stock_usd','est_floor_area_m2','footprint_m2']:
        if not np.isclose(crosswalk[col].sum(skipna=False),b[col].sum(skipna=False),rtol=1e-10):raise ValueError('Crosswalk allocation conservation failed')
    crosswalk.to_csv(ROOT/'tables/cell_district_exposure.csv',index=False)
    w['cell_district_exposure']=crosswalk
    controls_out=pd.DataFrame(audit)
    for i,row in controls_out.iterrows():
        mask=b.district_proxy.eq([x[0] for x in DISTRICTS].index(row.district));occ=row.occupancy
        for attribute,control in [('population','population_control'),('stock_usd','stock_control_usd')]:
            actual=float(b.loc[mask,f'allocated_{attribute}_{occ}'].sum(skipna=False));controls_out.loc[i,'allocated_'+attribute]=actual
            if not np.isclose(actual,row[control],rtol=1e-10,atol=1e-5):raise ValueError('Per-pool allocated record conservation failed')
        for attribute,control in [('building_cost_usd','building_cost_control_usd'),('contents_usd','contents_control_usd')]:
            actual=float(b.loc[mask,f'allocated_{attribute}_{occ}'].sum(skipna=False));controls_out.loc[i,'allocated_'+attribute]=actual
            if not np.isclose(actual,row[control],rtol=1e-10,atol=1e-5):raise ValueError('Component pool conservation failed')
    (ROOT/'tables/exposure_integrity.json').write_text(json.dumps(dict(control_nulls=int(controls[required].isna().sum().sum()),validated_control_nulls=int(controls[required].isna().sum().sum()),unmatched_buildings=int((~pd.MultiIndex.from_frame(b[['gx','gy']]).isin(keys)).sum()),building_nearest_district_fallback=int(b.district_nearest_fallback.sum()),source_component_residual_usd=float(residual.sum()),max_absolute_pool_component_residual_usd=float(abs(residual).max()),max_relative_pool_component_residual=float((residual.abs()/controls.TOTAL_REPL_COST_USD).max()),component_rounding_absolute_tolerance_usd=1,component_rounding_relative_tolerance=2e-5,stock_and_components_additive=False,exposure_basis=LABEL,estimated_floor_area_definition='extruded footprint times max(1,round(height_m / 3.2 m/storey))'),indent=2)+'\n')
    if not np.isclose(b.allocated_population.sum(),7046096):
        raise ValueError('GEM population conservation failed')
    if not np.isclose(b.allocated_stock_usd.sum(),controls.TOTAL_REPL_COST_USD.sum()):
        raise ValueError('GEM stock conservation failed')
    controls_out.to_csv(ROOT/'tables/exposure_allocation_audit.csv',index=False)
    polygons.drop(columns='geometry').to_csv(ROOT/'tables/district_reference.csv',index=False)
    cells.to_csv(ROOT/'tables/cell_exposure.csv',index=False)
    w['exposure_sources']=[fingerprint(GEM),fingerprint(GADM)]
    w['district_polygons']=polygons
    return w
