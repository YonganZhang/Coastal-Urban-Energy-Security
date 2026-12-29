"""V3 conditional energy-security experiments. No calibrated historical energy loss.

Observer-only extension: original Round 2 state equations are unchanged.
"""
import json, os, subprocess, zipfile
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from scipy.spatial import cKDTree
from .data_loader import ROOT, DISTRICTS, fingerprint
from .exposure import CITY_DATA
from .empirical_validation import CANONICAL_ZEUS, SLICE
from .model_end import simulate, MODELS, FAMILIES

EVENTS=[(2018,'Mangkhut'),(2017,'Hato'),(2023,'Saola'),(2023,'Haikui'),(2021,'Kompasu'),(2020,'Higos'),(2016,'Nida'),(2014,'Kalmaegi'),(2012,'Vicente'),(2024,'Man-yi')]
BASIS='conditional_event_forced_proxy_not_historical_energy_prediction'
CAUSES=['road_access','telecom_dispatch','backup_depletion','upstream_fuel']


def recovery_time(availability, threshold):
    """First observed hour after which ALL remaining observations meet target.

    Observation h is beginning-of-hour availability, not end-of-hour. A terminal
    crossing is observed but provides no guarantee beyond the observation window.
    """
    a=np.asarray(availability,float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or ((a<0)|(a>1)).any():
        raise ValueError('Availability must be a bounded nonempty time series')
    if not 0<threshold<=1:raise ValueError('Invalid recovery threshold')
    ok=np.minimum.accumulate(a[::-1])[::-1]>=threshold
    hit=np.flatnonzero(ok)
    return (int(hit[0]),False) if len(hit) else (None,True)


def restoration_savings(base, base_censored, intervention, intervention_censored, last_sample=719):
    """Exact paired difference, or a strict one-sided bound when identifiable."""
    if not base_censored and not intervention_censored:
        v=float(base-intervention);return dict(estimate=v,lower=v,upper=v,status='EXACT_OBSERVED')
    if base_censored and not intervention_censored:
        return dict(estimate=None,lower=float(last_sample-intervention),upper=None,status='STRICT_LOWER_BOUND')
    if not base_censored and intervention_censored:
        return dict(estimate=None,lower=None,upper=float(base-last_sample),status='STRICT_UPPER_BOUND')
    return dict(estimate=None,lower=None,upper=None,status='BOTH_RIGHT_CENSORED_UNIDENTIFIED')


class EnergyObserver:
    """Resident-weighted grid deficit, equal-weight facility recovery, noncausal associations."""
    def __init__(self,w):
        self.w=w;self.c=w['cells'];self.f=w['facilities']
        self.pop=self.c.allocated_population.to_numpy();self.total=self.pop.sum()
        if not np.isfinite(self.pop).all() or (self.pop<0).any() or self.total<=0:raise ValueError('Invalid resident weights')
        self.energy=self.f.sector.isin(['power','oilgas']).to_numpy()
        self.ids=np.flatnonzero(self.energy);self.cell_hours=np.zeros(len(self.c))
        self.node_hours=np.zeros(len(self.ids));self.causes=np.zeros(4);self.frames=[];self.facility_frames=[]
    def __call__(self,h,**s):
        for name,n in [('grid',len(self.c)),('road',len(self.c)),('effective',len(self.f)),('telecom',len(self.f))]:
            a=np.asarray(s[name]);
            if a.shape!=(n,) or not np.isfinite(a).all() or ((a<0)|(a>1)).any():raise ValueError('Invalid observer '+name)
        if np.ndim(s['fuel']) or not np.isfinite(s['fuel']) or not 0<=s['fuel']<=1:raise ValueError('Scalar bounded fuel required')
        deficit=1-s['grid'];self.cell_hours+=deficit
        e=s['effective'][self.energy];self.node_hours+=1-e;self.facility_frames.append(e.copy())
        # Association among unrecovered energy-node hours; no causal partition.
        mask=e<.95;fc=self.f.cell.to_numpy()[self.energy]
        constraints=np.vstack([1-s['road'][fc],1-s['telecom'][self.energy],
            ((s['backup_capacity'][self.energy]>0)&(s['backup'][self.energy]<=1e-12)).astype(float),
            np.full(len(e),1-s['fuel'])])
        self.causes+=(constraints*mask).sum(axis=1)
        self.frames.append(dict(hour=h,energy_supply_retention_proxy=float(1-deficit@self.pop/self.total),energy_facility_availability=float(e.mean()),clp_deficit_proxy=self._mean(deficit,'CLP'),hkei_deficit_proxy=self._mean(deficit,'HKEI'),**{k+'_association':float(v) for k,v in zip(CAUSES,(constraints*mask).sum(axis=1))}))
    def _mean(self,d,op):
        p=self.pop*(self.c.operator.to_numpy()==op)
        if p.sum()<=0:raise ValueError('Positive operator resident support required')
        return float(d@p/p.sum())
    def recovery(self):
        out={};a=np.array([r['energy_facility_availability'] for r in self.frames])
        for n in [50,90,95,99]:
            v,c=recovery_time(a,n/100);out[f'energy_t{n}_h']=v;out[f'energy_t{n}_censored']=c
        fs=np.asarray(self.facility_frames);h=len(fs)
        for t in [168,720]:out[f'unrecovered_energy_nodes_{t}h']=int((fs[min(t,h)-1]<.95).sum()) if h>=t else None
        out['snapshot_167h_nodes_below95']=out['unrecovered_energy_nodes_168h']
        out['snapshot_719h_nodes_below95']=out['unrecovered_energy_nodes_720h']
        out['slow_recovery_rate_pct']=float(100*np.mean(fs[-1]<.95))
        out['snapshot_basis']='Beginning-of-hour observations at t=167 and t=719; not sustained recovery or end-of-hour state'
        out['slow_recovery_rate_basis']='Horizon-end fraction below95%, not a time rate; compare only equal horizons'
        out['association_granularity']='Road cell and telecom node deficits; binary backup exhaustion; uniform scalar upstream fuel. Not directly comparable or additive causal shares'
        out['energy_nodes']=len(self.ids);out['horizon_h']=h
        out['repair_floor']=.02;out['structural_deadlock_claimed']=False
        denom=float(np.sum(fs<.95));out['unrecovered_energy_node_hours']=denom
        for k,v in zip(CAUSES,self.causes):
            out[k+'_associated_node_hours']=float(v)
            out[k+'_association_pct']=100*float(v)/denom if denom else 0.
        out['association_additive']=False
        out['backup_association_basis']='Energy-node backup capacity is zero in inherited model; zero depletion association is structural, not evidence of fuel sufficiency'
        return out


def historical_sources():
    sp=CITY_DATA/'hazard/HK_storm_surge_HKO_DB/HKO_storm_surge_db_1954_2025.csv'
    tp=CITY_DATA/'hazard/IBTrACS_WP/ibtracs.WP.list.v04r01.csv'
    s=pd.read_csv(sp);t=pd.read_csv(tp,skiprows=[1],low_memory=False)
    rainpath=SLICE/'digitized-forcing.json';rain=json.loads(rainpath.read_text())['rain']
    rr=[]
    for row in rain['rows']:
        start=pd.Timestamp(row['interval_start_hkt']);end=pd.Timestamp(row['interval_end_hkt'])
        if pd.Timestamp('2023-09-07T00:00:00+08:00')<=start and end<=pd.Timestamp('2023-09-09T00:00:00+08:00'):
            if end-start!=pd.Timedelta(hours=1) or row['rain_mm'] is None or not np.isfinite(row['rain_mm']) or row['rain_mm']<0:raise ValueError('Invalid hourly rain episode')
            rr.append(row)
    if not rr:raise ValueError('Missing September7-8 hourly rain episode')
    peak=max(float(r['rain_mm']) for r in rr)
    rows=[];station_rows=[]
    for year,name in EVENTS:
        a=s[(s.year==year)&s.tc_name_eng.str.casefold().eq(name.casefold())]
        b=t[(t.SEASON==year)&t.NAME.str.casefold().eq(name.casefold())].copy()
        if not len(a) or not len(b) or b.SID.nunique()!=1:raise ValueError('Missing or ambiguous event source')
        for column in ['max_sea_level_m','max_surge_m']:
            if not np.isfinite(a[column].max()):raise ValueError('Missing finite station peak')
        event=f'{year}_'+('Post_Haikui' if name=='Haikui' else name.replace('-','_'))
        station_rows.extend(dict(event_id=event,**rec) for rec in a.to_dict('records'))
        rows.append((dict(event_id=event,incomplete_station_records=int(a.incomplete.ne('N').sum()),incomplete_peak_policy='Published values retained; incomplete observations may underestimate peaks, not certified full records',rain_usage='Episode-filtered hourly source, peak-only initial stress; not temporal hydrology' if name=='Haikui' else 'not coupled',peak_total_station=a.loc[a.max_sea_level_m.idxmax(),'station_name'],peak_surge_station=a.loc[a.max_surge_m.idxmax(),'station_name'],year=year,name=name,station_records=len(a),max_sea_level_m=float(a.max_sea_level_m.max()),max_residual_surge_m=float(a.max_surge_m.max()),rain_peak_mm_h=peak if name=='Haikui' else None,rain_total_digitized_mm=sum(float(r['rain_mm']) for r in rr if r['rain_mm'] is not None) if name=='Haikui' else None,track_sid=b.SID.iloc[0],track_records=len(b),surge_source=str(sp),track_source=str(tp),rain_source=str(rainpath) if name=='Haikui' else 'NOT_COUPLED_OTHER_EVENT_RAIN',surge_role='cyclone_context_not_rain_episode_forcing' if name=='Haikui' else 'observed_station_peak_envelope_forcing',hazard_status='OBSERVED_PEAK_FORCING_NOT_INDEPENDENT_HAZARD_PREDICTION',operator_outage_prediction='NOT_SCORED',independent_historical_predictive_metrics_scored=0),b))
    pd.DataFrame(station_rows).to_csv(ROOT/'tables/historical_station_forcing.csv',index=False)
    return rows,[fingerprint(x) for x in [sp,tp,rainpath,CITY_DATA/'energy_end_use/HK/2025/table02.csv']]


def wind_template(w,event,track):
    """Original read-only CLIMADA H08 driver at active-cell centroids, no gust conversion."""
    cache=ROOT/'data/round3-wind';cache.mkdir(exist_ok=True)
    out=cache/(event+'.npz');specpath=cache/(event+'.json')
    # USA agency uses one-minute winds; no silent mixing of HKO ten-minute winds.
    vals=track.copy()
    for k in ['LAT','LON','USA_WIND','USA_PRES','USA_RMW','USA_POCI']:
        vals[k]=pd.to_numeric(vals[k],errors='coerce')
    vals=vals.dropna(subset=['LAT','LON','USA_WIND','USA_PRES']).sort_values('ISO_TIME').drop_duplicates('ISO_TIME')
    dist=np.hypot((vals.LON-114.16)*103,(vals.LAT-22.28)*111)
    near=np.flatnonzero(dist<1000)
    if not len(near):raise ValueError('Track has no Hong Kong regional support')
    vals=vals.iloc[max(0,near[0]-1):min(len(vals),near[-1]+2)]
    if len(vals)<2:raise ValueError('Insufficient track points')
    def finite_list(series):return [float(x) if np.isfinite(x) else None for x in series]
    spec=dict(model='H08',time_step_h=1.,intensity_thres=0.,max_dist_eye_km=1500,
        track=dict(time=vals.ISO_TIME.tolist(),lat=vals.LAT.tolist(),lon=vals.LON.tolist(),vmax_kn=vals.USA_WIND.tolist(),pres_hpa=vals.USA_PRES.tolist(),rmw_nm=finite_list(vals.USA_RMW),penv_hpa=finite_list(vals.USA_POCI),basin='WP',sid=vals.SID.iloc[0],name=event,provider='IBTrACS USA one-minute'))
    # JSON null converts to nan in the original numeric-array driver.
    content=json.dumps(spec,indent=2,allow_nan=False)+'\n'
    points=cache/'cell-centroids.npz'
    if not points.exists():np.savez(points,lon=w['cells'].lon.to_numpy(),lat=w['cells'].lat.to_numpy())
    with np.load(points) as pts:
        if not np.array_equal(pts['lon'],w['cells'].lon.to_numpy()) or not np.array_equal(pts['lat'],w['cells'].lat.to_numpy()):raise ValueError('Stale wind centroid cache')
    driver=CANONICAL_ZEUS/'_sandbox/2026-10-29-citytwin/ct/plugins/driver_io.py'
    python=CANONICAL_ZEUS/'_sandbox/2026-10-29-citytwin/data/venv/drivers/bin/python'
    receiptpath=cache/(event+'-receipt.json')
    source_identity=dict(driver=fingerprint(driver),centroids=fingerprint(points),spec=spec)
    def read_valid(path):
        with np.load(path) as data:v=data['v1'].copy()
        if v.shape!=(len(w['cells']),) or not np.isfinite(v).all() or (v<0).any():raise ValueError('Invalid H08 wind field')
        return v
    valid_cache=False
    try:
        if out.exists() and receiptpath.exists() and specpath.read_text()==content:
            old=json.loads(receiptpath.read_text())
            valid_cache=old.get('sources')==source_identity and old.get('output')==fingerprint(out)
            if valid_cache:v=read_valid(out)
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):valid_cache=False
    if not valid_cache:
        specpath.write_text(content)
        pending=cache/(event+'-pending.npz')
        env=dict(os.environ,MPLCONFIGDIR=str(cache/'mpl'),PYTHONDONTWRITEBYTECODE='1')
        with (cache/(event+'.log')).open('w') as log:
            subprocess.run([str(python),'-B',str(driver),'windfield',str(specpath),str(points),str(pending)],stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=300)
        v=read_valid(pending)
        pending.replace(out)
        receiptpath.write_text(json.dumps(dict(sources=source_identity,output=fingerprint(out)),indent=2,allow_nan=False)+'\n')
    return v,[fingerprint(x) for x in [driver,specpath,out,points,receiptpath]]


def event_override(w,meta,wind):
    """Transparent conditional stress, NOT hazard fragility.

    Amplitude uses modelled wind / 60 m/s and observed max residual / 3.4m;
    equal means and unit caps are scenario sensitivity choices. Total sea-level
    elevation screening is uniform upper-envelope context, not a local depth.
    Rain is a one-station episode-peak proxy times existing slope ordering; no flood.
    """
    from .model_end import rank01
    c=w['cells']
    for idx in [w['facilities'].cell.to_numpy(),np.asarray(w['roadcell'])]:
        if not np.issubdtype(idx.dtype,np.integer) or (idx<0).any() or (idx>=len(c)).any():raise ValueError('Invalid event asset cell mapping')
    if np.shape(wind)!=(len(c),) or not np.isfinite(wind).all() or (wind<0).any():raise ValueError('Invalid event wind field')
    amp=np.clip(wind/60,0,1)
    level=np.maximum(0,meta['max_sea_level_m']-.146-c.z_m.to_numpy())
    coastal=np.exp(-c.coast_m.to_numpy()/1500)
    surge=np.clip(level/5,0,1)*coastal*np.clip(meta['max_residual_surge_m']/3.4,0,1)
    stress=(amp+surge)/2
    if meta['name']=='Haikui':
        # Rainfall episode has its own temporal source. TC wind/surge not treated
        # as coincident September 7-8 rainfall: only rainfall stress drives this case.
        stress=np.clip(meta['rain_peak_mm_h']/158.1,0,1)*rank01(c.slope.to_numpy())
    stress=np.clip(stress*.4,0,1)  # disclosed common response sensitivity scale
    return dict(cells=stress,facilities=stress[w['facilities'].cell.to_numpy()],roads=stress[w['roadcell']],corridors=stress[cKDTree(c[['x','y']]).query(w['lines'].loc[w['lines'].sector.isin(['power','oilgas']),['x','y']])[1]])


def grouped_rows(w,obs,meta,result,annual_gwh):
    c=w['cells'];cross=pd.read_csv(ROOT/'tables/cell_district_exposure.csv')
    if cross.duplicated(['cell','district_proxy']).any() or not pd.api.types.is_integer_dtype(cross.cell) or not cross.cell.between(0,len(c)-1).all():raise ValueError('Invalid split district crosswalk')
    bycell=cross.groupby('cell').allocated_population.sum().reindex(range(len(c)),fill_value=0).to_numpy()
    if not np.isfinite(cross.allocated_population).all() or cross.allocated_population.lt(0).any() or not np.allclose(bycell,c.allocated_population,rtol=1e-10,atol=1e-7):raise ValueError('District crosswalk population not conserved')
    groups=[('city','Hong Kong',np.arange(len(c)),c.allocated_population.to_numpy())]
    for op in ['CLP','HKEI']:
        ix=np.flatnonzero(c.operator.eq(op));groups.append(('operator',op,ix,c.allocated_population.to_numpy()[ix]))
    for d,group in cross.groupby('district_proxy'):
        groups.append(('district',DISTRICTS[int(d)][0],group.cell.to_numpy(int),group.allocated_population.to_numpy()))
    out=[];ch=obs.cell_hours;hours=len(obs.frames);energy_total=ch@obs.pop
    for scale,name,ix,pop in groups:
        eh=float(ch[ix]@pop);den=float(pop.sum())
        if den<=0:raise ValueError('Positive regional resident support required')
        loss=eh/(den*hours)
        share=eh/energy_total if energy_total>0 else den/obs.total
        out.append(dict(**meta,scale=scale,region=name,allocated_population=den,urban_energy_security_loss_idx=loss,energy_supply_retention_proxy=1-loss,energy_deficit_resident_hours=eh,unserved_energy_proxy_gwh_eq=annual_gwh/8760*eh/obs.total,energy_proxy_basis='Annual electricity /8760 times resident-weighted grid deficit, not metered energy or gas delivery',outage_mperson_h=result.get('outage_mperson_h',0)*share,economic_loss_hkd_b=result.get('economic_loss_hkd_b',0)*share,economic_loss_usd_b=result.get('economic_loss_usd_b',0)*share,downstream_spatial_basis='City common-service/DIIM totals allocated by energy deficit share, resident share if zero energy deficit; not local economic predictions',horizon_h=hours,energy_security_scope='Resident-weighted electricity proxy; power/gas facility recovery is a separate equal-node endpoint',evidence_basis=BASIS))
    for scale in ['district','operator']:
        if not np.isclose(sum(r['energy_deficit_resident_hours'] for r in out if r['scale']==scale),energy_total,rtol=1e-10,atol=1e-7):raise ArithmeticError('Regional energy deficit not conserved')
    return out


def run(w):
    status=ROOT/'tables/energy_security_run_status.json'
    status.write_text(json.dumps(dict(status='IN_PROGRESS',tables_stale_until_complete=True))+'\n')
    try:
        result=_run(w)
    except Exception as exc:
        status.write_text(json.dumps(dict(status='FAILED',tables_stale_until_complete=True,error=type(exc).__name__))+'\n');raise
    outputs=[fingerprint(p) for p in sorted((ROOT/'tables').glob('*.csv')) if p.name.startswith(('exp1_','exp2_','exp3_','historical_','energy_','cross_city_'))]
    status.write_text(json.dumps(dict(status='COMPLETE',tables_stale_until_complete=False,outputs=outputs),indent=2)+'\n')
    return result


def _run(w):
    sources,receipts=historical_sources();t=ROOT/'tables'
    emsd=pd.read_csv(CITY_DATA/'energy_end_use/HK/2025/table02.csv').set_index('Year')
    annual=float(str(emsd.loc[2023,'Electricity (Unit : Terajoule)']).replace(',',''))/3.6
    if not np.isfinite(annual) or abs(annual-45527)>.5:raise ValueError('EMSD electricity control differs')
    historical=[];exp1=[];exp2=[];exp3=[];curves=[];nodes=[]
    cases=[]
    for m,track in sources:
        wind,r=wind_template(w,m['event_id'],track);receipts+=r
        m.update(wind_role='cyclone_context_only_for_later_rain_case' if m['name']=='Haikui' else 'conditional_event_peak_wind_forcing',h08_peak_sea_1min_ms=float(wind.max()),h08_mean_sea_1min_ms=float(wind.mean()),wind_unit='modelled one-minute 10m sea wind m/s; NOT peak gust')
        if m['name']=='Mangkhut' and 'mangkhut_sea_1min_peak_ms' in w['cells']:
            original=w['cells'].mangkhut_sea_1min_peak_ms.to_numpy();m['h08_existing_template_mae_ms']=float(np.mean(np.abs(wind-original)));m['h08_existing_template_comparison']='Same H08 kernel but different track agency/time/centroid support; model-to-model diagnostic, not observed wind validation'
        override=event_override(w,m,wind);historical.append(m)
        cases.append((m['event_id'],'historical',FAMILIES[1] if m['name']=='Haikui' else FAMILIES[0],4,'E0',override,720))
    for l in range(1,6):
        for e in ['E0','E1','E2']:
            cases.append((f'compound_L{l}_{e}','synthetic',FAMILIES[2],l,e,None,720 if l>=4 and e in ['E1','E2'] else 168))
    for case,kind,family,level,energy,override,hours in cases:
        for model in MODELS:
            obs=EnergyObserver(w)
            result=simulate(w,family,level,energy,model,hours=hours,initial_unavailability=override,observer=obs)
            meta=dict(case_id=case,case_kind=kind,model=model,energy=energy,family=family,level=level)
            rows=grouped_rows(w,obs,meta,result,annual);exp2.extend(rows)
            if kind=='historical' and model==MODELS[0]:
                city=rows[0];exp1.append(dict(**city,urban_energy_security_direct_idx=1-obs.frames[0]['energy_supply_retention_proxy'],initial_power_gas_asset_impairment_proxy=float(np.mean(override['facilities'][obs.energy])),independent_historical_prediction=False))
            exp3.append(dict(**meta,**obs.recovery(),evidence_basis=BASIS))
            for frame in obs.frames:curves.append(dict(**meta,**frame))
            fs=np.asarray(obs.facility_frames)
            # All actual power/gas facilities, not a fictitious capacity network.
            for j,i in enumerate(obs.ids):
                tt,cc=recovery_time(fs[:,j],.95)
                nodes.append(dict(**meta,node=int(i),source_id=w['facilities'].id.iloc[i],sector=w['facilities'].sector.iloc[i],operator=w['facilities'].operator.iloc[i],district_proxy=int(w['facilities'].district_proxy.iloc[i]),energy_t95_h=tt,energy_t95_censored=cc,unrecovered_168h=bool(fs[min(168,hours)-1,j]<.95),unrecovered_720h=bool(fs[719,j]<.95) if hours>=720 else None,unavailable_node_hours=float(obs.node_hours[j]),node_weight_basis='equal facility weights, not MW or gas capacity'))
        print('energy-security',case,flush=True)
    hist=pd.DataFrame(historical);hist.to_csv(t/'historical_events_10_validation.csv',index=False)
    df=pd.DataFrame(exp2)
    keys=['case_id','scale','region'];baseline=df[df.model.eq(MODELS[0])].set_index(keys).urban_energy_security_loss_idx
    one=df[df.model.eq(MODELS[1])].set_index(keys).urban_energy_security_loss_idx
    if not baseline.index.is_unique or not one.index.is_unique:raise ValueError('Duplicate contrast keys')
    for i,row in df.iterrows():
        k=tuple(row[x] for x in keys);m0=baseline[k];m1=one[k];v=row.urban_energy_security_loss_idx
        df.loc[i,'amplification_vs_m0']=v/m0 if m0>0 else np.nan
        df.loc[i,'upstream_oneway_increment_idx']=m1-m0
        df.loc[i,'closed_loop_increment_idx']=v-m1 if row.model==MODELS[2] else np.nan
    df.to_csv(t/'exp2_indirect_cascade_energy_security.csv',index=False)
    pd.DataFrame(exp1).to_csv(t/'exp1_direct_10events_energy_security.csv',index=False)
    pd.DataFrame(exp3).to_csv(t/'exp3_facility_recovery_and_stalling.csv',index=False)
    pd.DataFrame(curves).to_csv(t/'energy_security_trajectories.csv',index=False)
    pd.DataFrame(nodes).to_csv(t/'energy_facility_recovery.csv',index=False)
    # A rank comparison between forcing and response is sensitivity, not hazard prediction skill.
    z=hist.merge(pd.DataFrame(exp1),left_on='event_id',right_on='case_id')
    ranks=[]
    for subset,zz in [('all_ten_mixed_hazards',z),('nine_cyclone_forcing_cases',z[z.name!='Haikui'])]:
        for x in ['max_residual_surge_m','max_sea_level_m','h08_mean_sea_1min_ms']:
            for method,fn in [('spearman',spearmanr),('kendall',kendalltau)]:
                r=fn(zz[x],zz.urban_energy_security_direct_idx)
                ranks.append(dict(subset=subset,metric=method,forcing=x,value=float(r.statistic) if np.isfinite(r.statistic) else None,pvalue=float(r.pvalue) if np.isfinite(r.pvalue) else None,n=len(zz),status='CONDITIONAL_FORCING_RESPONSE_ASSOCIATION_NOT_PREDICTIVE_SKILL'))
    pd.DataFrame(ranks).to_csv(t/'historical_energy_rank_diagnostics.csv',index=False)
    planning=run_recovery_portfolios(w,annual)
    cross_city(w,df,pd.DataFrame(exp3))
    from .energy_portfolios import run as run_recovery_extension
    extension=run_recovery_extension(w,annual)
    summary=dict(recovery_extension=extension,events=10,exp2_rows=len(df),exp3_cases=len(exp3),annual_electricity_gwh=annual,energy_proxy_normalization_rounded_gwh=45527,energy_facility_count=int(EnergyObserver(w).energy.sum()),historical_energy_predictions_scored=0,structural_deadlock_claimed=False,planning_recovery_rows=len(planning),rank_diagnostics=ranks)
    (t/'energy_security_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    w['energy_security_sources']=list({r['path']:r for r in receipts+w.get('energy_security_sources',[])}.values());w['energy_security_summary']=summary
    return summary


def run_recovery_portfolios(w,annual):
    """Same 48 finite action sets, 720h compound L5/E2; no retuning actions."""
    t=ROOT/'tables';plans=pd.read_csv(t/'planning_portfolios.csv');alloc=pd.read_csv(t/'planning_allocations.csv')
    baseobs=EnergyObserver(w);base=simulate(w,FAMILIES[2],5,'E2',MODELS[2],hours=720,observer=baseobs);br=baseobs.recovery();rows=[];district=[]
    for plan in plans.itertuples():
        chosen=[dict(node=int(r.node),action=r.action) for r in alloc[alloc.portfolio.eq(plan.portfolio)].itertuples()]
        obs=EnergyObserver(w);r=simulate(w,FAMILIES[2],5,'E2',MODELS[2],hours=720,intervention=chosen,observer=obs);rr=obs.recovery()
        bounds=restoration_savings(br['energy_t95_h'],br['energy_t95_censored'],rr['energy_t95_h'],rr['energy_t95_censored'])
        saved=bounds['estimate']
        rows.append(dict(portfolio=plan.portfolio,strategy=plan.strategy,cost_multiplier=plan.cost_multiplier,spent_billion_HKD=plan.spent_billion_HKD,case_id='compound_L5_E2',**rr,energy_t95_hours_saved=saved,energy_t95_savings_status=bounds['status'],energy_t95_savings_lower_bound_h=bounds['lower'],energy_t95_savings_upper_bound_h=bounds['upper'],avoided_energy_gwh_eq=annual/8760*((baseobs.cell_hours-obs.cell_hours)@obs.pop/obs.total),avoided_outage_mperson_h=base['outage_mperson_h']-r['outage_mperson_h'],avoided_unrecovered_nodes_720h=br['unrecovered_energy_nodes_720h']-rr['unrecovered_energy_nodes_720h'],evidence_basis='Finite scenario action sets, conditional costs and recovery, not welfare optimization'))
        f=w['facilities'].iloc[obs.ids];a=np.asarray(obs.facility_frames);b=np.asarray(baseobs.facility_frames)
        for d in range(18):
            mask=f.district_proxy.eq(d).to_numpy();nn=int(mask.sum());ct,cc=recovery_time(a[:,mask].mean(axis=1),.95) if nn else (None,True);bt,bc=recovery_time(b[:,mask].mean(axis=1),.95) if nn else (None,True)
            dbounds=restoration_savings(bt,bc,ct,cc) if nn else dict(estimate=None,lower=None,upper=None,status='NO_ENERGY_NODES')
            district.append(dict(portfolio=plan.portfolio,district_proxy=d,district=DISTRICTS[d][0],energy_nodes=nn,energy_t95_h=ct,energy_t95_censored=cc,baseline_t95_h=bt,baseline_t95_censored=bc,hours_saved=dbounds['estimate'],savings_status=dbounds['status'],savings_lower_bound_h=dbounds['lower'],savings_upper_bound_h=dbounds['upper']))
        print('energy-recovery-portfolio',plan.portfolio,flush=True)
    out=pd.DataFrame(rows);out.to_csv(t/'energy_security_recovery_portfolios.csv',index=False);pd.DataFrame(district).to_csv(t/'energy_security_recovery_districts.csv',index=False)
    return out


def cross_city(w,df,recovery):
    """Stage-specific sourced summaries; non-equivalent measures stay unavailable."""
    tokyo=ROOT.parent/'paper3_tokyo_zeus/tables'
    ts=json.loads((tokyo/'run_summary.json').read_text());ta=pd.read_csv(tokyo/'assessment.csv')
    config=json.loads((tokyo/'scenario_assumptions.json').read_text())
    tokyo_keys=['M0_Uncoupled_Hazus','M1_OneWay_Cascade','M2_TriCoupled_ClosedLoop']
    tv=[ts['flagship'][key]['outage_mperson_h'] for key in tokyo_keys]
    tf=ta[(ta.family=='typhoon-compound')&(ta.level==4)&(ta.regime=='E1')].set_index('model')
    for key,v in zip(tokyo_keys,tv):
        if not np.isclose(v,tf.loc[key,'outage_population_h']/1e6):raise ValueError('Tokyo flagship summary differs from assessment')
    z=df[(df.case_id=='compound_L4_E1')&(df.scale=='city')].set_index('model')
    hk=[float(z.loc[m,'outage_mperson_h']) for m in MODELS]
    rr=recovery[(recovery.case_id=='compound_L4_E1')&(recovery.model==MODELS[2])].iloc[0]
    rows=[]
    for city,values,horizon in [('Hong Kong',hk,int(rr.horizon_h)),('Tokyo',tv,int(config['horizon_h']))]:
        for stage in ['direct','cascade','recovery']:
            metric='M0 common-service disruption' if stage=='direct' else 'M2/M0 common-service amplification' if stage=='cascade' else 'Equal-weight energy facility T99'
            value=values[0] if stage=='direct' else values[2]/values[0] if stage=='cascade' and values[0]>0 else rr.energy_t99_h if stage=='recovery' and city=='Hong Kong' else None
            status='CONDITIONAL_PROXY' if stage!='recovery' else ('RIGHT_CENSORED' if rr.energy_t99_censored else 'OBSERVED_IN_MODEL_WINDOW') if city=='Hong Kong' else 'NOT_SCORED'
            rows.append(dict(city=city,stage=stage,stage_metric=metric,stage_value=value,stage_unit='million person-hours' if stage=='direct' else 'ratio' if stage=='cascade' else 'hours',stage_status=status,districts=len(DISTRICTS) if city=='Hong Kong' else 23,core_nodes=len(w['core']) if city=='Hong Kong' else ts['critical_nodes'],buildings=len(w['buildings']) if city=='Hong Kong' else None,facility_points=len(w['facilities']) if city=='Hong Kong' else None,facilities_and_line_features=len(w['facilities'])+len(w['lines']) if city=='Hong Kong' else None,horizon_h=horizon,flagship_case='compound L4 E1' if city=='Hong Kong' else 'typhoon-compound L4 E1',utility_structure='CLP/HKEI proxy territories' if city=='Hong Kong' else 'Single-utility model',m0_outage_mperson_h=values[0] if stage in ['direct','cascade'] else None,m1_outage_mperson_h=values[1] if stage=='cascade' else None,m2_outage_mperson_h=values[2] if stage=='cascade' else None,energy_t99_h=rr.energy_t99_h if city=='Hong Kong' and stage=='recovery' else None,energy_t99_censored=rr.energy_t99_censored if city=='Hong Kong' and stage=='recovery' else None,stage_metric_comparability='Conceptual stage alignment only; different events, exposure and endpoints. Tokyo energy facility recovery NOT_SCORED; do not numerically rank cities.',source=str(tokyo/'run_summary.json') if city=='Tokyo' else 'Current conditional compound L4 E1 720h'))
    pd.DataFrame(rows).to_csv(ROOT/'tables/cross_city_hk_tokyo_comparison.csv',index=False)
    w.setdefault('energy_security_sources',[]).extend([fingerprint(tokyo/name) for name in ['run_summary.json','assessment.csv','scenario_assumptions.json']])
