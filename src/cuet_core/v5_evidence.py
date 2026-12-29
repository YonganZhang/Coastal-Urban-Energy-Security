"""Source immutability receipts and complete inherited-parameter snapshots."""
import json
import numpy as np
from .v5_config import ROOT,REPO,SITE,CITIES
from .v5_preflight_audit import fingerprint
from .v5_coastal_data import carrier,load_profile,solar_profile
from zs import city_nexus_engine as CNE

def audit_source_paths(audit, repo_root=REPO):
 """Rebase archived logical paths using the frozen package anchor, never a host prefix."""
 from pathlib import Path
 anchor=next(Path(x['path']) for x in audit['frozen_v4_files'] if ROOT.name in Path(x['path']).parts)
 package_index=anchor.parts.index(ROOT.name)
 old_root=Path(*anchor.parts[:package_index])
 paths=[]
 for row in audit['sources']:
  p=Path(row['path'])
  relative=p.relative_to(old_root) if p.is_absolute() else p
  target=Path(repo_root)/relative
  if not target.is_file():raise FileNotFoundError('Required archived source is missing: '+str(target))
  paths.append(str(target))
 return paths

def source_receipts():
 audit=json.loads((ROOT/'review/v5_preflight_audit.json').read_text());paths=set(audit_source_paths(audit))
 paths.add(str(REPO/'_sandbox/2026-10-31-sim-service/zs/city_nexus_engine.py'));paths.add(str(REPO/'_meta/city_onboarding_standard.yml'))
 paths.add(str(REPO/'_sandbox/2026-10-28-earth-dashboard/prep/work/london/osm_points.parquet'))
 paths.add(str(ROOT/'tables/historical_events_10_validation.csv'));paths.add(str(ROOT/'tables/validation_scored.csv'));paths.add(str(ROOT/'tables/v4_exp3_resilience_capacities_decomposition.csv'))
 for name in ['hko-common-stations.json','hko-stations.html','hko-table352.html']:
  path=ROOT/'review/v5-track1b'/name
  if not path.is_file():raise FileNotFoundError('Required immutable HKO source: '+str(path))
  paths.add(str(path))
 for city in CITIES:
  car=carrier(city)
  for directory in [car['scen']['dir'],car['scen'].get('post_dir')]:
   if directory:paths.update(str(p) for p in __import__('pathlib').Path(directory).rglob('*') if p.is_file())
  c=SITE/city
  for name in ['buildings.json',f'admin/{city}_admin.geojson','roadnet/road_edges.bin.gz','lifelines/assets.json']:paths.add(str(c/name))
  for folder in ['bld','pop']:
   paths.update(str(p) for p in (c/folder).glob('*') if p.is_file())
 return [fingerprint(p) for p in sorted(paths) if __import__('pathlib').Path(p).is_file()]

def inherited_registry():
 rows=[]
 def row(module,name,value,unit,source_class='inherited_CNE_engineering_scenario',note='Inherited assumption, not empirical calibration'):
  rows.append(dict(module=module,parameter_name=name,symbol=name,value=value,unit=unit,uncertainty_distribution='fixed',uncertainty_low=value,uncertainty_high=value,source_or_citation='Read-only city_nexus_engine.py / city solar metadata; source fingerprints in run manifest',source_class=source_class,notes=note,active_in_current_run=True,used_in=f'Module{module}: inherited input/profile or explicit auxiliary scenario; source and units recorded'))
 for city in CITIES:
  car=carrier(city);row(2,city+'_annual_electricity_gwh',car['annual_gwh'],'GWh/yr')
  prof=CNE.CITY_IO_PROFILES[city];row(4,city+'_gdp_output_proxy_usd',prof['annual_gdp_usd'],'USD/yr')
  for sector in prof['sectors']:
   for i,key in [(2,'output_share'),(3,'power_dependency'),(4,'road_dependency')]:row(4,city+'_'+sector[0]+'_'+key,float(sector[i]),'fraction')
  annual,sun,meta=solar_profile(city)
  for h,value in enumerate(sun):row(1,city+f'_event_clear_sky_ghi_hour_{h}',float(value),'kWh/m2/h','pvlib_ineichen_conditional_clear_sky')
  for temp in [0,4]:
   for h,value in enumerate(load_profile(city,temp)[0]):row(2,city+f'_total_load_input_temp{temp}_hour{h}',float(value),'MW total demand')
 from .v5_coastal_data import site_table
 row(1,'fpv_min_share_auxiliary_scenario',.25,'fraction of installed PV nameplate','engineering_prior_scenario','Explicit auxiliary quota, not an optimized or empirical FPV share')
 row(0,'macro_identification_condition_limit',100.,'condition number','diagnostic_protocol','Numerical diagnostic only; never establishes predictive validation')
 for sample in site_table().query('scale == \"candidate_site\"').drop_duplicates('site_id').itertuples():
  for field,unit in [('lon','degrees_east'),('lat','degrees_north'),('raw_candidate_area_km2','km2')]:row(1,sample.site_id+'_'+field,float(getattr(sample,field)),unit,'candidate_geometry_reference' if field!='raw_candidate_area_km2' else 'engineering_prior_scenario')
 for use,shape in CNE.USE_HOURLY_SHAPE.items():
  for hour,value in enumerate(shape):row(2,f'load_shape_{use}_{hour}',float(value),'relative intensity')
 for name,value,unit in [('hvac_abs_delta_coefficient',.032,'1/C'),('occupancy_weight',.45,'relative'),('load_occ_com',1.35,'relative'),('load_occ_ind',1.60,'relative'),('load_occ_other',.85,'relative'),('load_base_com',.016,'relative/m2'),('load_base_ind',.022,'relative/m2'),('load_base_other',.007,'relative/m2'),('macro_rain_threshold',50.,'mm/h'),('macro_rain_scale',158.1,'mm/h'),('macro_wind_reference',45.,'m/s'),('macro_interval_fraction_scale',.05,'fraction'),('event_hours',72,'h'),('solar_year',2025,'year'),('cost_low_factor',.7,'multiplier'),('cost_high_factor',1.3,'multiplier'),('voll_low',5000.,'USD/MWh'),('voll_high',20000.,'USD/MWh')]:row(0 if name.startswith('macro') else 2 if name.startswith('load') or name.startswith('hvac') or name=='occupancy_weight' else 4,name,value,unit)
 return rows
