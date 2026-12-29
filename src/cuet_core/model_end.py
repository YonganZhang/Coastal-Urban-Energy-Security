"""Conditional failure fields and service feedback, not a calibrated hazard solver.

All numerical field weights, supply fractions, hours and interventions below are
scenario assumptions. Official tide/rain peaks annotate L4; they do not generate
physical depth, wind speed, fragility probabilities or historical predictions.
"""
from dataclasses import dataclass,asdict
import numpy as np
MODELS=['M0_Static_Uncoupled','M1_OneWay_ThreePort_Cascade','M2_ClosedLoop_FourMode_Nexus']
FAMILIES=['typhoon-surge-wind','black-rain-landslide','compound-typhoon-blackrain']
@dataclass(frozen=True)
class Parameters:
 backup_scale:float=1.
 repair_scale:float=1.
 shock_scale:float=1.
 external_share:float=.65
 fuel_shock:float=.5
 backbone_cut:float=.3
 cooling_demand:float=.15
 def __post_init__(self):
  for k,v in asdict(self).items():
   if not np.isfinite(v) or v<0:raise ValueError(k)
  if not 0<=self.external_share<=1 or self.repair_scale==0 or self.fuel_shock>1 or self.backbone_cut>1 or self.shock_scale>1:raise ValueError('Invalid supply or repair parameter')
def rank01(x):
 x=np.asarray(x)
 if not len(x):raise ValueError('Empty ranking layer')
 from scipy.stats import rankdata
 return np.ones(1) if len(x)==1 else (rankdata(x,method='average')-1)/(len(x)-1)
def field(df,family):
 if 'mangkhut_sea_1min_peak_ms' in df:
  # Real spatial templates; equal weights and quantile severity are explicit
  # scenario choices, not physical joint probabilities or calibrated fragility.
  def layer(name):
   values=df[name].to_numpy();valid=np.isfinite(values)
   out=np.zeros(len(values))
   if valid.any():out[valid]=rank01(values[valid])
   return out
  wind=(layer('mangkhut_sea_1min_peak_ms')+layer('wind100'))/2
  rain=(layer('flood100')+layer('rain_landslide'))/2
  if family==FAMILIES[0]:return wind
  if family==FAMILIES[1]:return rain
  if family==FAMILIES[2]:return (wind+rain+layer('flood100_ssp5'))/3
 coastal=np.exp(-df.coast_m.values/1500)*np.exp(-np.maximum(df.z_m.values,0)/15)
 ridge=rank01(df.slope.values)+rank01(df.z_m.values)
 pond=rank01(df.depression_m.values)*np.exp(-np.maximum(df.z_m.values,0)/100)
 slide=rank01(df.slope.values)
 if family==FAMILIES[0]:return .7*coastal+.3*ridge
 if family==FAMILIES[1]:return .5*pond+.5*slide
 if family==FAMILIES[2]:return .4*coastal+.3*pond+.3*slide
 raise ValueError(family)
def supplied_shock(df,family,level,scale=1):
 if level not in range(1,6):raise ValueError('L1-L5 required')
 # Rank-selected bounded unavailable fractions, NOT hazard-to-damage fragility.
 r=rank01(field(df,family));q=[.03,.08,.16,.26,.40][level-1]
 return np.clip((r-(1-q))/q,0,1)*min(1.,scale)
def prepare(w):
 f=w['facilities'];c=w['cells'];from scipy.spatial import cKDTree
 out={}
 for sector,subtype in [('power','变电站'),('telecom',None),('water',['净水厂','水塔与配水池','泵站']),('fire',None)]:
  idx=np.flatnonzero((f.sector.values==sector)&(True if subtype is None else np.isin(f.subtype.values,subtype if isinstance(subtype,list) else [subtype])))
  out[sector]=idx[cKDTree(f.iloc[idx][['x','y']]).query(f[['x','y']])[1]]
 if 'operator' in f:
  for operator in ['CLP','HKEI']:
   mask=f.operator.eq(operator).to_numpy();idx=np.flatnonzero(mask&f.subtype.eq('变电站').to_numpy())
   out['power'][mask]=idx[cKDTree(f.iloc[idx][['x','y']]).query(f.loc[mask,['x','y']])[1]]
 out['island_f']=((f.lat.values<22.30)&(f.lon.values>114.10)&(f.lon.values<114.27)).astype(int)
 out['island_c']=((c.lat.values<22.30)&(c.lon.values>114.10)&(c.lon.values<114.27)).astype(int)
 if 'operator' in f:
  out['island_f']=f.operator.eq('HKEI').to_numpy(dtype=int)
  out['island_c']=c.operator.eq('HKEI').to_numpy(dtype=int)
 return out

def simulate(w,family,level,energy,model,*,hours=168,params=None,intervention=None,forced_node=None,detail=False,initial_unavailability=None,observer=None):
 if model not in MODELS or energy not in ['E0','E1','E2'] or type(hours) is not int or not 1<=hours<=720:raise ValueError('Invalid scenario')
 p=params or Parameters();f=w['facilities'];c=w['cells'];n=len(f);nc=len(c);mapping=w.get('mapping')
 if mapping is None:
  if n==0 or nc==0 or c.footprint_m2.sum()<=0:raise ValueError('Positive physical exposure required')
  for frame in [f,c,w['roads'],w['lines']]:
   if not np.isfinite(frame[['x','y','z_m','slope','depression_m','coast_m']]).all().all():raise ValueError('Invalid spatial attributes')
  for sec in ['power','water','telecom','health','fire','oilgas','portair']:
   if not np.any(f.sector.values==sec):raise ValueError('Required sector missing: '+sec)
  for required in ['发电厂','油气工业与储罐','港区','hospital','变电站','净水厂','电信局与数据中心']:
   if not np.any(f.subtype.values==required):raise ValueError('Required supply subtype missing: '+required)
  if np.any((f.cell.values<0)|(f.cell.values>=nc)) or np.any((w['roadcell']<0)|(w['roadcell']>=nc)):raise ValueError('Invalid cell index')
  for name,idx in w['catch'].items():
   idx=np.asarray(idx)
   if len(idx)!=nc or not np.issubdtype(idx.dtype,np.integer) or np.any((idx<0)|(idx>=n)):raise ValueError('Invalid catchment index')
   if not np.all(f.sector.values[idx]==name):raise ValueError('Catchment sector mismatch')
   if name=='health' and not np.all(f.subtype.values[idx]=='hospital'):raise ValueError('Hospital catchment mismatch')
   if name=='power' and not np.all(f.subtype.values[idx]=='变电站'):raise ValueError('Substation catchment mismatch')
   if name=='water' and not np.all(np.isin(f.subtype.values[idx],['净水厂','水塔与配水池','泵站'])):raise ValueError('Potable water catchment mismatch')
  mapping=prepare(w);w['mapping']=mapping
 if forced_node is not None and (not isinstance(forced_node,(int,np.integer)) or isinstance(forced_node,bool) or not 0<=forced_node<n):raise ValueError('Invalid forced node')
 sector=f.sector.values;sub=f.subtype.values;fc=f.cell.values
 ds=supplied_shock(f,family,level,p.shock_scale);cs=supplied_shock(c,family,level,p.shock_scale);rs=supplied_shock(w['roads'],family,level,p.shock_scale)
 if initial_unavailability is not None:
  if not isinstance(initial_unavailability,dict) or not {'facilities','cells','roads'}<=set(initial_unavailability) or set(initial_unavailability)-{'facilities','cells','roads','corridors'}:raise ValueError('Override requires facilities, cells, roads; optional corridors')
  arrays=[]
  for name,length in [('facilities',n),('cells',nc),('roads',len(w['roads']))]:
   arr=np.asarray(initial_unavailability[name],float)
   if arr.shape!=(length,) or not np.isfinite(arr).all() or np.any((arr<0)|(arr>1)):raise ValueError('Invalid supplied failure override')
   arrays.append(arr.copy())
  ds,cs,rs=arrays
 # Energy corridor exposure supplied independently on each physical line geometry.
 lines=w['lines'];emask=lines.sector.isin(['power','oilgas']).values;es=supplied_shock(lines.loc[emask],family,level,p.shock_scale)
 if initial_unavailability is not None and 'corridors' in initial_unavailability:
  es=np.asarray(initial_unavailability['corridors'],float).copy()
  if es.shape!=(int(emask.sum()),) or not np.isfinite(es).all() or np.any((es<0)|(es>1)):raise ValueError('Invalid energy corridor override')
 roadmass=np.bincount(w['roadcell'],weights=w['roads'].length_m,minlength=nc);rd=np.divide(np.bincount(w['roadcell'],weights=w['roads'].length_m*rs,minlength=nc),roadmass,out=np.zeros(nc),where=roadmass>0)
 backup=np.select([sector=='water',sector=='telecom',sector=='health',sector=='transport',sector=='education'],[12.,8.,24.,4.,2.],default=0.)*p.backup_scale
 cap=backup.copy();hard=np.ones(n);corridor=np.zeros(nc)
 seen_actions=set()
 for a in intervention or []:
  if not isinstance(a['node'],(int,np.integer)) or isinstance(a['node'],bool):raise ValueError('Intervention node must be an integer')
  i=int(a['node']);kind=a['action']
  if not 0<=i<n or kind not in ['hardening','autonomy','corridor'] or (i,kind) in seen_actions:raise ValueError('Invalid or duplicate intervention')
  if kind=='autonomy' and sector[i] not in ['water','telecom','health','transport','education']:raise ValueError('No grid backup channel for this sector')
  seen_actions.add((i,kind))
  if kind=='hardening':hard[i]*=.5
  elif kind=='autonomy':cap[i]+=144;backup[i]+=144
  else:corridor[fc[i]]=max(corridor[fc[i]],.8)
 ds*=hard;clock=np.zeros(n);rclock=np.zeros(nc);prev_effective=np.ones(n);tau=np.select([sector=='power',sector=='water',sector=='telecom',sector=='health'],[72.,60.,36.,48.],default=48.)
 weights=c.footprint_m2.values;total=weights.sum();history=[];cellhours=np.zeros(nc);modehours=np.zeros(4);attrhours=np.zeros(4);nodehours=np.zeros(n);hospitalhours=0.;
 cellmode=np.zeros((4,nc));is_m0=model==MODELS[0];closed=model==MODELS[2]
 def average(v,mask):
  if not np.any(mask):raise ValueError('Missing required supply group')
  return float(np.mean(v[mask]))
 econ=None
 if 'economics' in w:
  from .economics import new_state,step,endpoints
  econ=new_state(w)
 for h in range(hours):
  direct=ds*np.exp(-clock/tau);physical=1-direct
  if forced_node is not None:physical[forced_node]=0.;direct[forced_node]=1.
  road=np.maximum(1-rd*np.exp(-rclock/48),corridor)
  lineavail=1-float(np.mean(es))*np.exp(-h/72) if len(es) else 1.
  func=physical.copy();grid_f=physical[mapping['power']].copy();fuel=1.
  if not is_m0:
   fuel=min(average(physical,sub=='油气工业与储罐'),average(physical,sub=='港区'))
   if energy=='E1':fuel*=1-p.fuel_shock*np.exp(-h/96)
   generation=average(physical,sub=='发电厂')*fuel
   supply=p.external_share+(1-p.external_share)*generation
   if energy=='E2':supply=(supply-p.backbone_cut*np.exp(-h/120))/(1+p.cooling_demand*np.exp(-h/72))
   supply=np.clip(supply,0,1)*lineavail
   # Operator regions (when allocated) share an assumed upstream envelope; no metered circuit model.
   for zone in [0,1]:
    mask=(sub=='变电站')&(mapping['island_f']==zone)
    regional=average(physical,mask);grid_f[mapping['island_f']==zone]*=supply*regional
   if closed:
    supply_coord=np.minimum(prev_effective[mapping['telecom']],prev_effective[mapping['water']]);grid_f*=.8+.2*supply_coord
   noenergy=(sector=='power')|(sector=='oilgas')|(sector=='portair')
   func[~noenergy]=physical[~noenergy]*np.minimum(1,grid_f[~noenergy]+np.minimum(1,backup[~noenergy]/np.maximum(physical[~noenergy]*(1-grid_f[~noenergy]),1e-12))*(1-grid_f[~noenergy]))
   func[sector=='power']=np.minimum(physical[sector=='power'],grid_f[sector=='power'])
   func[sector=='water']*=1. if not closed else .8+.2*prev_effective[mapping['telecom']][sector=='water']
   func[sector=='telecom']*=1. if not closed else .8+.2*prev_effective[mapping['water']][sector=='telecom']
   downstream=~np.isin(sector,['power','oilgas','portair','water','telecom','health'])
   func[downstream]*=np.minimum(func[mapping['water']][downstream],func[mapping['telecom']][downstream])
   # Hospital medical function requires water; coordination telecom enters dispatch separately.
   func[sector=='health']*=func[mapping['water']][sector=='health']
  tel=func[mapping['telecom']];dispatch=np.zeros(n)
  eligible=np.isin(sub,['hospital','变电站','净水厂','电信局与数据中心'])
  if closed:dispatch[eligible]=func[eligible]*np.minimum(1-road[fc[eligible]],1-tel[eligible])
  effective=func-dispatch
  directcell=cs*np.exp(-h/72);grid=effective[w['catch']['power']];water=effective[w['catch']['water']];tele=effective[w['catch']['telecom']]
  common=np.minimum.reduce([1-directcell,grid,water,tele]);deficit=1-common
  if observer is not None:
   observer(h,grid=grid,effective=effective,physical=physical,road=road,telecom=tel,backup=backup,backup_capacity=cap,fuel=fuel,grid_facility=grid_f)
  if econ is not None:step(w,econ,deficit)
  # Mode II includes delayed cascades; Mode III diagnostic is its positive-buffer subset.
  casc=np.maximum(0,physical-func);delayed=casc*(cap>0)*(backup<physical*(1-grid_f)-1e-12)
  diag=np.vstack([np.maximum(directcell,np.maximum.reduce([direct[w['catch'][s]] for s in ['power','water','telecom']])),np.maximum.reduce([casc[w['catch'][s]] for s in ['power','water','telecom']]),np.maximum.reduce([delayed[w['catch'][s]] for s in ['power','water','telecom']]),np.maximum.reduce([dispatch[w['catch'][s]] for s in ['power','water','telecom']])])
  diag=np.minimum(diag,deficit);modehours+=diag@weights
  # Additive display attribution I -> III -> IV -> II -> residual II; no causal attribution claim.
  rest=deficit.copy();attrib=np.zeros_like(diag)
  for k in [0,2,3,1]:attrib[k]=np.minimum(rest,diag[k]);rest-=attrib[k]
  attrib[1]+=rest;attrhours+=attrib@weights;cellmode+=diag;cellhours+=deficit;nodehours+=1-effective
  hosp=effective[w['catch']['health']];hospitalhours+=np.sum(weights*dispatch[w['catch']['health']])
  history.append(dict(hour=h,service_available=np.sum(weights*common)/total,grid_available=np.sum(weights*grid)/total,water_available=np.sum(weights*water)/total,telecom_available=np.sum(weights*tele)/total,hospital_available=np.sum(weights*hosp)/total,road_available=np.sum(weights*road)/total,mode_iv_hospital_m2=np.sum(weights*dispatch[w['catch']['health']]),fuel_available=fuel))
  if not is_m0:
   draw=physical*(1-grid_f);backup=np.maximum(0,backup-draw)
   replen=np.minimum(road[fc],tel)*fuel if closed else np.ones(n)*fuel
   backup=np.minimum(cap,backup+np.where(grid_f>.99,1.,.25*replen))
  rate=np.ones(n)*p.repair_scale
  if closed:
   enable=np.minimum.reduce([road[fc],tel,.25+.75*func[mapping['water']],.25+.75*fuel*np.ones(n)])
   rate=np.maximum(.02,enable)*p.repair_scale
  clock+=rate
  clearance=effective[w['catch']['fire']]
  rclock+=np.maximum(.02,clearance)*p.repair_scale if closed else p.repair_scale
  prev_effective=effective.copy()
 result={'family':family,'level':level,'energy':energy,'model':model,'hours':hours,'footprint_hours_m2h':float(cellhours@weights),'hospital_mode_iv_m2h':float(hospitalhours),'terminal_service':history[-1]['service_available'],'mode_I_m2h':modehours[0],'mode_II_m2h':modehours[1],'mode_III_m2h':modehours[2],'mode_IV_m2h':modehours[3],**{f'attributed_{k}_m2h':attrhours[i] for i,k in enumerate(['I','II','III','IV'])},'utility_footprint_hours_m2h':float(cellhours@weights),'mode_IV_utility_m2h':float(modehours[3]),'attributed_total_m2h':float(attrhours.sum()),'diagnostic_sum_minus_utility_total_m2h':float(modehours.sum()-cellhours@weights),'endpoint':'minimum_grid_water_telecom_and_building','shock_basis':'supplied_override' if initial_unavailability is not None else 'hypothetical_rank_selected','override_keys':','.join(sorted(initial_unavailability)) if initial_unavailability is not None else '', 'calibrated_fragility':False,'floor_area_loss_claimed':False,'monetary_loss_claimed':False,'independent_historical_validation':False,**{f'sector_{name}_m2h':float(np.sum(weights*nodehours[idx])) for name,idx in w['catch'].items()}}
 if not np.isclose(result['attributed_total_m2h'],result['footprint_hours_m2h'],atol=1e-4):raise ArithmeticError('Attribution conservation failed')
 if econ is not None:
  result.update(endpoints(w,econ))
  # Accounting of the supplied scenario impairment fraction, not a fitted
  # hazard-to-damage function. No currency valuation of downtime is added here.
  damage=float(cs@c.allocated_stock_usd.to_numpy())/1e9
  result.update(direct_damage_usd_b=damage,direct_damage_hkd_b=damage*7.8,
   direct_damage_basis='GEM stock times supplied scenario cell impairment fraction; NOT calibrated hazard fragility',
   total_loss_hkd_b=damage*7.8+result['economic_loss_hkd_b'],
   total_loss_usd_b=damage+result['economic_loss_usd_b'],
   total_loss_basis='Stock impairment plus scenario gross output disruption; mixed price vintages, not welfare')
 if 'allocated_population' in c:
  pop=c.allocated_population.to_numpy();area=c.est_floor_area_m2.to_numpy()
  personh=float(cellhours@pop)
  clp=float(cellhours@(pop*(c.operator.to_numpy()=='CLP')))/1e6
  hkei=float(cellhours@(pop*(c.operator.to_numpy()=='HKEI')))/1e6
  result.update(pop_outage_person_hours=personh,outage_mperson_h=personh/1e6,
   disrupted_footprint_m2_hours=result['footprint_hours_m2h'],
   disrupted_floor_area_m2_hours=float(cellhours@area),
   clp_outage_mperson_h=clp,hkei_outage_mperson_h=hkei,
   clp_vs_hkei_outage_ratio=clp/hkei if hkei>0 else None,
   population_basis='GEM district-controlled static resident allocation; service-equivalent hours, not utility customer CML',
   floor_area_basis='GBA footprint times max(1,round(height_m/3.2)); inferred')
 if detail:result.update(trajectory=history,cell_hours=cellhours,node_hours=nodehours,cell_modes=cellmode)
 return result
