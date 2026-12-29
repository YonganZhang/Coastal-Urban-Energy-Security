"""Exact source decoding and physical covariates; no V4 writes or network calls."""
from functools import lru_cache
import gzip,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from .v5_config import ROOT,REPO,SITE,P,CITIES,MORPH
from .v5_preflight_audit import sample_terrain,resolve,SITES
from zs import city_nexus_engine as CNE

@lru_cache(None)
def meta(city):return json.loads((SITE/city/'terrain.json').read_text())

@lru_cache(None)
def pins(city):return json.loads((SITE/city/'level-pins.json').read_text())

@lru_cache(None)
def field(city,hazard,level):
 c=SITE/city;s=resolve(c,pins(city)['hazards'][hazard][level-1]);m=json.loads((s/'manifest.json').read_text());d=m['dashboard'];j=json.loads((s/d['meta']).read_text());raw=gzip.decompress((s/d['bin']).read_bytes());n=j['nx']*j['ny']*j['frames']
 if d['kind']=='wind':
  if len(raw)!=4*n:raise ValueError('Invalid planar wind payload')
  a=np.frombuffer(raw,'<i2').reshape(2,j['frames'],j['ny'],j['nx'])/100
  a=np.hypot(a[0],a[1]).max(axis=0)
  if abs(a.max()-j['max_speed_ms'])>.02:raise ValueError('Wind metadata/payload mismatch')
 else:
  if len(raw)!=n:raise ValueError('Invalid flood payload')
  a=np.frombuffer(raw,'u1').reshape(j['frames'],j['ny'],j['nx']).max(axis=0)/100
 return a,j,m,str(s/'manifest.json')


def sample_grid(a,m,lon,lat):
 lon=np.asarray(lon,float);lat=np.asarray(lat,float)
 inside=(lon>=m['lon0'])&(lon<=m['lon1'])&(lat>=m['lat0'])&(lat<=m['lat1'])
 i=np.rint((lon-m['lon0'])/(m['lon1']-m['lon0'])*(m['nx']-1)).astype(int);j=np.rint((m['lat1']-lat)/(m['lat1']-m['lat0'])*(m['ny']-1)).astype(int)
 result=a[np.clip(j,0,m['ny']-1),np.clip(i,0,m['nx']-1)].astype(float)
 return np.where(inside,result,np.nan)


def physical_samples(city,level,lon,lat):
 values={}
 for hz,key in [('typhoon_wind','wind'),('pluvial_flood','flood'),('storm_surge','surge')]:
  a,m,manifest,source=field(city,hz,level);values[key]=sample_grid(a,m,lon,lat)
 # Native HK one-minute coastal winds -> 3s; London is already a gust envelope.
 values['gust']=values['wind']*(P['gust_1min_to_3s'] if city=='hongkong' else 1.)
 return values


@lru_cache(None)
def macro_wind_covariate(city,level):
 if city=='hongkong':
  stations=json.loads((ROOT/'review/v5-track1b/hko-common-stations.json').read_text())['stations']
  lon=[x['lon'] for x in stations];lat=[x['lat'] for x in stations]
 else:
  points=[g.representative_point() for _,g in wards(city)];lon=[x.x for x in points];lat=[x.y for x in points]
 gust=physical_samples(city,level,lon,lat)['gust']
 if not np.isfinite(gust).all():raise ValueError('Missing matched overland point wind field')
 return float(np.median(gust))


def macro_wind_basis(city):
 return 'common12_HKO_station_point_median_native_gust' if city=='hongkong' else '33_admin_representative_point_median_gust_scenario_proxy_not_event_observation'


def forcing_table():
 rows=[]
 for city in CITIES:
  for level in range(1,6):
   parts={}
   for hz in ['typhoon_wind','pluvial_flood','storm_surge']:
    a,m,mf,source=field(city,hz,level);intensity=mf.get('scenario',{}).get('intensity',{});parts[hz]=(a,m,mf,source)
    rain=intensity.get('rain_60m_mm',intensity.get('rain',{}).get('depth_mm'))
    surge=intensity.get('surge_m')
    if hz=='storm_surge' and surge is None:
     # A declared tidal boundary is separate from saturated inundation depth.
     b=m.get('tc',{}).get('bzs',[]);surge=max(b) if b else None
    rows.append(dict(macro_gust_covariate_ms=macro_wind_covariate(city,level),gust_covariate_statistic=macro_wind_basis(city),cross_city_wind_sampling_frames_identical=False,city=city,coastal_morphology=MORPH[city],scenario_key=pins(city)['hazards'][hz][level-1],level=level,return_period_yr=mf['probability']['return_period_yr'],hazard_type=hz,driving_template=m.get('model',m.get('source','Conditional dashboard field')),peak_wind_1min_kn=intensity.get('vmax_1min_kn'),peak_gust_ms=float(a.max()*(P['gust_1min_to_3s'] if city=='hongkong' else 1.)) if hz=='typhoon_wind' else None,rainfall_60m_mm=rain,surge_height_m=surge,domain_p95_wind_ms=float(np.quantile(a,.95)) if hz=='typhoon_wind' else None,domain_p95_depth_m=float(np.quantile(a,.95)) if hz!='typhoon_wind' else None,depth_is_lower_bound=bool(np.any(a>=2.55)) if hz!='typhoon_wind' else False,source_manifest=source,source_class='conditional_physical_forcing',averaging_conversion_only=True,urbanwind_applied_twice=False))
   w,f,s=[next(r for r in rows if r['city']==city and r['level']==level and r['hazard_type']==hz) for hz in ['typhoon_wind','pluvial_flood','storm_surge']]
   rows.append(dict(**{**w,'scenario_key':pins(city)['compound']['typhoon_compound'][level-1],'hazard_type':'compound','depth_is_lower_bound':f['depth_is_lower_bound'] or s['depth_is_lower_bound'],'rainfall_60m_mm':f['rainfall_60m_mm'],'surge_height_m':s['surge_height_m'],'domain_p95_depth_m':max(f['domain_p95_depth_m'],s['domain_p95_depth_m']),'source_manifest':' | '.join([w['source_manifest'],f['source_manifest'],s['source_manifest']]),'return_period_basis':'Matched marginal RP ladder, NOT a validated joint compound return period'}))
 return pd.DataFrame(rows)


@lru_cache(None)
def carrier(city):
 sid=pins(city)['compound']['typhoon_compound'][2]
 c=CNE.load_city_carrier(city,sid,REPO)
 if not c['has_full_buildings']:raise ValueError('Synthetic carrier fallback is prohibited')
 return c

@lru_cache(None)
def load_profile(city,thermal=0.):
 result=CNE.evaluate_diurnal_pop_load(city,pins(city)['compound']['typhoon_compound'][2],thermal_surge_c=thermal,root=REPO)
 profile=np.array([r['total_load_mw'] for r in result['hourly_profile']])
 profile*=result['daily_electricity_mwh_conserved']/profile.sum()
 return profile,result

@lru_cache(None)
def wards(city):
 gj=json.loads((SITE/city/'admin'/f'{city}_admin.geojson').read_text())
 from shapely.geometry import shape
 return [(f['properties']['code'],shape(f['geometry'])) for f in gj['features']]


@lru_cache(None)
def solar_profile(city,solar_date=None):
 import pvlib
 m=json.loads((SITE/city/'solar/meta.json').read_text());loc=pvlib.location.Location(m['lat'],m['lon'],tz=m['tz'],altitude=m['elevM'])
 times=pd.date_range('2025-01-01',periods=8760,freq='h',tz=m['tz'])
 tl=np.array(m['linke'])[times.month-1];ghi=loc.get_clearsky(times,linke_turbidity=tl,model='ineichen').ghi.to_numpy()/1000
 annual=ghi.sum()*P['annual_cloud_factor']*P['pv_pr']
 # Representative storm-period sun, with a separately labelled cloud scenario.
 event=pd.date_range(solar_date or ('2025-09-01' if city=='hongkong' else '2025-02-18'),periods=24,freq='h',tz=m['tz'])
 sun=loc.get_clearsky(event,linke_turbidity=m['linke'][event[0].month-1],model='ineichen').ghi.to_numpy()/1000
 return annual,sun,dict(pvlib_version=pvlib.__version__,annual_clear_sky_ghi_kwh_m2=float(ghi.sum()),annual_cloud_assumption=P['annual_cloud_factor'],annual_yield_is_measured=False)


def lognormal_damage(intensity,median,beta):
 x=np.asarray(intensity,float)
 return np.where(x>0,ndtr(np.log(np.maximum(x,1e-15)/median)/beta),0.)


def site_table():
 from .v4_tri_port_hk_london import HK_OPERATOR_MAP,LDN_OPERATOR_MAP
 rows=[]
 areas={'HK_FPV_PloverCove':12.16,'HK_FPV_HighIsland':6.86,'HK_FPV_TaiLamChung':2.02,'HK_RTPV_KowloonUrban':1.85,'HK_RTPV_NewTerritoriesInd':2.4,'LDN_FPV_QueenMary':2.86,'LDN_FPV_KingGeorgeV':1.71,'LDN_FPV_WilliamGirling':1.36,'LDN_RTPV_CityCanary':2.1,'LDN_RTPV_OuterResidential':3.2}
 for city in CITIES:
  b=carrier(city)['bld'];annual,sun,sm=solar_profile(city);crit_peak=load_profile(city)[0].max()*P['critical_share'];spec=[]
  for name,lon,lat in SITES[city]:
   ix=np.argsort((b['lon']-lon)**2+(b['lat']-lat)**2)[:250];kind='reservoir_fpv' if '_FPV_' in name else 'high_density_rooftop_pv' if ('KowloonUrban' in name or 'CityCanary' in name) else 'low_rise_rooftop_pv'
   spec.append((name,lon,lat,kind,areas[name],float(np.median(b['height_m'][ix])),'candidate_site'))
  old=pd.read_csv(ROOT/'tables/v4_exp3_resilience_capacities_decomposition.csv');old=old[old.city.eq('Hong Kong' if city=='hongkong' else 'London')].set_index('unit_code')
  for code,g in wards(city):
   from shapely import contains_xy
   mask=contains_xy(g,b['lon'],b['lat']);point=g.representative_point();spec.append((code,point.x,point.y,'high_density_rooftop_pv' if city=='hongkong' or old.loc[code,'operator']=='UKPN-LPN' else 'low_rise_rooftop_pv',float(b['footprint_m2'][mask].sum())/1e6,float(np.median(b['height_m'][mask])) if mask.any() else float(np.median(b['height_m'])),'district_distributed_proxy'))
  for name,lon,lat,kind,area,height,scale in spec:
   terrain=sample_terrain(SITE/city,lon,lat);z=terrain['terrain_elevation_m'];fpv=kind=='reservoir_fpv';power=area*(P['fpv_surface_coverage'] if fpv else P['roof_coverage'])*P['module_density']
   for level in [1,2,3,4,5]:
    v=physical_samples(city,level,[lon],[lat]);roof_factor=1 if fpv else max(1,(max(height,10)/10)**P['roof_wind_shear_exponent']);gust=float(v['gust'][0]*roof_factor)
    dw=float(lognormal_damage(gust,P['fpv_wind_median'] if fpv else P['wind_median'],P['fpv_wind_beta'] if fpv else P['wind_beta']))
    flood=float(v['flood'][0]);surge=float(v['surge'][0]);boundary=None # No identified absolute surge datum
    immune=False # Boundary residual/absolute datum is unidentified; never infer immunity from elevation.
    df=float(lognormal_damage(max(0,flood-P['inverter_plinth']),P['flood_median'],P['flood_beta']))
    ds=0. if immune else float(lognormal_damage(max(0,surge-P['inverter_plinth']),P['flood_median'],P['flood_beta']))
    # FPV electrical inundation is bank/BOS proxy; water-level regulation is not modelled.
    for hz,damage in [('typhoon_wind',dw),('pluvial_flood',df),('storm_surge',ds),('compound',1-(1-dw)*(1-df)*(1-ds))]:
     censored=((flood>=2.55 and hz in ['pluvial_flood','compound']) or (surge>=2.55 and hz in ['storm_surge','compound']))
     rows.append(dict(city=city,site_id=name,scale=scale,pv_type=kind,lon=lon,lat=lat,level=level,hazard_type=hz,return_period_yr=[10,50,100,500,1000][level-1],terrain_elevation_m=z,engineering_datum_reference='High Island dam crest64m; not terrain water surface' if name=='HK_FPV_HighIsland' else 'Plover Cove spillway8.2mPD/crest12.2mPD; not terrain substitution' if name=='HK_FPV_PloverCove' else '',roof_height_proxy_m=height,roof_exposure_factor=roof_factor,peak_gust_ms=gust,local_flood_depth_m=flood,local_surge_depth_m=surge,depth_is_lower_bound=bool(censored),surge_immune=immune,surge_immunity_status='NOT_IDENTIFIED_ABSOLUTE_BOUNDARY_DATUM',survival_is_upper_bound=bool(censored),hazard_survival_lower_bound=0. if ((flood>=2.55 and hz in ['pluvial_flood','compound']) or (surge>=2.55 and hz in ['storm_surge','compound'])) else 1-damage,damage_fraction=damage,hazard_survival_idx=1-damage,hazard_survival_common_cause_water=((1-dw)*(1-max(df,ds)) if hz=='compound' else np.nan),raw_candidate_area_km2=area,raw_candidate_mw=power,survivable_pv_mw=power*(1-damage),survivable_mw_per_100mw_installed=100*(1-damage),matched_budget_mw=P['pv_budget_share']*crit_peak,matched_survivable_pv_mw=P['pv_budget_share']*crit_peak*(1-damage),climate_adjusted_annual_yield_gwh=power*annual/1000,source_class='engineering_prior_scenario' if fpv else 'verified_literature_wind_with_engineering_flood_height_priors',wind_curve_source_class='engineering_prior_scenario' if fpv else 'verified_literature',flood_curve_parameter_source_class='engineering_prior_scenario',local_field_missing=not np.isfinite([gust,flood,surge]).all(),source_basis='Exact stored forcing; no repeated urbanwind; raw candidate areas/coverage are scenarios',**sm))
 return pd.DataFrame(rows)

@lru_cache(None)
def forcing_table_cached():return forcing_table()


@lru_cache(None)
def rooftop_exposure_pool(city,level):
 """Actual building footprint pool; 0.25m/s gust bins, exact native cm depths.

 Missing forcing is retained as conservative zero-survival capacity, never
 silently treated as dry. Binning is a registered numerical approximation.
 """
 b=carrier(city)['bld'];v=physical_samples(city,level,b['lon'],b['lat'])
 gust=v['gust']*np.maximum(1,(np.maximum(b['height_m'],10)/10)**P['roof_wind_shear_exponent'])
 capacity=np.maximum(0,b['footprint_m2'])/1e6*P['roof_coverage']*P['module_density']
 known=np.isfinite(gust)&np.isfinite(v['flood'])&np.isfinite(v['surge'])
 w=np.rint(gust[known]/P['roof_gust_bin_ms']).astype(np.uint64);f=np.rint(v['flood'][known]*100).astype(np.uint64);s=np.rint(v['surge'][known]*100).astype(np.uint64)
 assert ((f<=255)&(s<=255)).all(),'Depth exceeds native unsigned-byte payload range'
 keys=(w<<16)|(f<<8)|s;unique,inverse=np.unique(keys,return_inverse=True);cap=np.bincount(inverse,weights=capacity[known])
 pool=pd.DataFrame(dict(city=city,level=level,site_id=['roofbin_'+str(int(k)) for k in unique],scale='actual_built_footprint_pool',pv_type='distributed_rooftop_pv',peak_gust_ms=(unique>>16)*P['roof_gust_bin_ms'],local_flood_depth_m=((unique>>8)&255)/100,local_surge_depth_m=(unique&255)/100,raw_candidate_mw=cap,surge_immune=False,local_field_missing=False))
 if (~known).any():
  pool=pd.concat([pool,pd.DataFrame([dict(city=city,level=level,site_id='unresolved_roof_capacity',scale='actual_built_footprint_pool',pv_type='distributed_rooftop_pv',peak_gust_ms=0.,local_flood_depth_m=2.55,local_surge_depth_m=2.55,raw_candidate_mw=float(capacity[~known].sum()),surge_immune=False,local_field_missing=True)])],ignore_index=True)
 pool['source_class']='actual_building_footprints_with_conditional_hazard_fields';pool['gust_bin_width_ms']=P['roof_gust_bin_ms']
 return pool


@lru_cache(None)
def pre_disaster_candidate_pool(city):
 """Exact physical assets and sampled local fields for all five levels.

 Selection requires valid fields at every level; unobserved capacity is
 retained separately rather than imputed to zero or silently discarded.
 """
 b=carrier(city)['bld']; n=int(b['n'])
 roof_ids=np.array([f'roof_{i:08d}' for i in range(n)],dtype=object)
 cap=np.maximum(0,np.asarray(b['footprint_m2'],float))/1e6*P['roof_coverage']*P['module_density']
 shear=(np.maximum(np.asarray(b['height_m'],float),10.)/10.)**P['roof_wind_shear_exponent']
 sites=site_table()
 fp=sites[(sites.city==city)&(sites.scale=='candidate_site')&(sites.pv_type=='reservoir_fpv')&(sites.hazard_type=='compound')]
 first=fp[fp.level==1].sort_values('site_id')
 ids=np.r_[roof_ids,first.site_id.to_numpy(dtype=object)]
 capacity=np.r_[cap,first.raw_candidate_mw.to_numpy(float)]
 is_fpv=np.arange(len(ids))>=n
 gust=[];flood=[];surge=[]
 for level in range(1,6):
  v=physical_samples(city,level,b['lon'],b['lat'])
  f=fp[fp.level==level].set_index('site_id').loc[first.site_id]
  gust.append(np.r_[v['gust']*shear,f.peak_gust_ms.to_numpy(float)])
  flood.append(np.r_[v['flood'],f.local_flood_depth_m.to_numpy(float)])
  surge.append(np.r_[v['surge'],f.local_surge_depth_m.to_numpy(float)])
 gust=np.asarray(gust).T; flood=np.asarray(flood).T; surge=np.asarray(surge).T
 missing=~(np.isfinite(gust)&np.isfinite(flood)&np.isfinite(surge)).all(axis=1)
 return dict(city=city,site_id=ids,raw_candidate_mw=capacity,is_fpv=is_fpv,
             local_field_missing=missing,surge_immune=np.zeros(len(ids),bool),
             gust=gust,flood=flood,surge=surge,roof_count=n)
