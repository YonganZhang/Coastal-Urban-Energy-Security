"""Heterogeneous official event evidence, grouped interval LOOCV and transfer.

Missing peak/T95 labels stay missing. Fits are regularized conditional macro
models, not feeder validation or evidence of meteorological forecast skill.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import spearmanr
from .v5_config import ROOT,P,ROWS
from .v5_coastal_data import field,lognormal_damage,macro_wind_covariate,macro_wind_basis

HKO='https://www.hko.gov.hk/en/publica/tc/'
CLP='https://www.hkexnews.hk/listedco/listconews/sehk/2018/0309/00002_3252463/e_2017e108.pdf'
UKPN='https://media.umbraco.io/uk-power-networks/5jvnwaqb/ukpn-annual-review-2022.pdf'


def official_hko_gust_medians():
 # Parse all rows structurally; malformed HTML headers must not drop stations.
 from lxml import html
 tree=html.fromstring((ROOT/'review/v5-track1b/hko-table352.html').read_bytes());values=[]
 for tr in tree.xpath('//tr'):
  cells=[''.join(x.itertext()).strip() for x in tr.xpath('./td')]
  if len(cells)==5 and all('/' in x for x in cells[1:]):
   values.append([float(x.split('/')[-1].strip()) for x in cells[2:5]])
 if len(values)!=12:raise ValueError('Expected all12 official HKO common wind stations')
 return dict(zip(['2012_Vicente','2017_Hato','2018_Mangkhut'],np.median(values,axis=0)/3.6))


def predicted_t95(tau,phi,road_block):
 hits=np.flatnonzero(1-unrestored(np.arange(2881),tau,phi,road_block)>=.95)
 return (float(hits[0]),False) if len(hits) else (np.nan,True)


def historical_evidence():
 hist=pd.read_csv(ROOT/'tables/historical_events_10_validation.csv').set_index('event_id')
 specs=[
 ('HK_Mangkhut2018','hongkong','2018-09-16','2018_Mangkhut','affected_customers_lower',40000.,None,'CLP affected-customer accounts, not simultaneous peak',HKO+'tc2018/section3_5rpt.html | https://www.worldenergy.org/assets/downloads/Typhoon_Mangkhut_-Extreme_weather_conditions_SEP2019.pdf','Over40000 interrupted; around13500 interruptions exceeded24h; remote tail>4d; most restored within3d is NOT T95.'),
 ('HK_Hato2017','hongkong','2017-08-23','2017_Hato','cml_min',.7,.7,'CLP event customer-average unplanned interruption minutes',CLP,'0.7customer-minutes; not a peak share or a95th-percentile duration.'),
 ('HK_Vicente2012','hongkong','2012-07-23','2012_Vicente','cml_min',1.8,1.8,'CLP event customer-average unplanned interruption minutes',CLP,'1.8customer-minutes reported retrospectively; changing infrastructure is not identified.'),
 ('HK_Saola2023','hongkong','2023-09-01','2023_Saola','qualitative',None,None,'CLP affected customers; completion calendar time, not onset-relative T95','https://www.clpgroup.com/en/media-centre/resources/media-releases.html','All affected CLP customers restored before noon3September; exact first-outage timestamp/peak/T95 not established.'),
 ('HK_Rain2023','hongkong','2023-09-07','2023_Post_Haikui','qualitative',None,None,'Hong Kong weather and local incidents, not city-wide interruption distribution',HKO+'tc2023/section3_4rpt.html','158.1mm/h HKO rain; local transport/access failures do not identify utility peak or T95.'),
 ('LDN_EuniceFranklin2022','london','2022-02-18',None,'restored_within_24h',.95,1.,'UKPN regional600000 affected customers across storm-recovery reporting context; individual interruption duration, not London-only event onset',UKPN,'95% reconnected within24h;1,800 OHL fault locations; no London peak/T95 point is inferred.'),
 ('LDN_Ciaran2023','london','2023-11-02',None,'qualitative',None,None,'UK affected households, not Greater London/UKPN denominator','https://www.metoffice.gov.uk/binaries/content/assets/metofficegovuk/pdf/weather/learn-about/uk-past-events/interesting/2023/2023_09_storm_ciaran_2.pdf','Almost150000 homes without power in UK reporting; peak timing and matched denominator not established.'),
 ('LDN_JulyFlood2021','london','2021-07-25',None,'qualitative',None,None,'Whipps Cross hospital/local July25 flood impacts, not a city utility distribution','https://www.walthamforest.gov.uk/sites/default/files/2022-04/Borough-wide%20Section%2019%20Report%20July_August%202021_Final.pdf','Whipps Cross power-system flooding belongs to25July, not12July. No invented12–24h city T95.'),
 ('LDN_GreatStorm1987','london','1987-10-16',None,'qualitative',None,None,'Southern England local interruption reports, not a modern London account base','https://weather.metoffice.gov.uk/learn-about/weather/case-studies/great-storm','Official case study: many power lines damaged and thousands of households without power>24h. No exact95th percentile or historical account denominator inferred.')]
 rows=[]
 for eid,city,date,hid,metric,low,high,scope,url,note in specs:
  gust=macro_wind_covariate(city,4 if eid=='LDN_EuniceFranklin2022' else 3)
  covar='conditional_'+macro_wind_basis(city)+'_not_observed_event_wind'
  if hid in ['2018_Mangkhut','2017_Hato','2012_Vicente']:
   gust=official_hko_gust_medians()[hid];covar='official_HKO_common_12_station_median_gust_https://www.hko.gov.hk/en/publica/tc/tc2018/table352.html'
  rows.append(dict(event_id=eid,city=city,event_date=date,official_metric=metric,obs_metric_low=low,obs_metric_high=high,obs_metric_unit='customer-minutes/customer' if metric=='cml_min' else 'customers' if metric=='affected_customers_lower' else 'fraction of affected customers' if metric=='restored_within_24h' else 'qualitative',obs_peak_outage_share_pct=None,obs_t95_h=None,obs_restoration_bound_h_low=None,obs_restoration_bound_h_high=24. if metric=='restored_within_24h' else None,obs_denominator_scope=scope,obs_customer_accounts=2597083. if metric=='affected_customers_lower' else None,obs_account_source='CLP2019 sustainability report2018 segment accounts sum206073+17966+2265151+107893' if metric=='affected_customers_lower' else None,source_url=url,notes=note,wind_gust_proxy_ms=gust,covariate_source_class=covar,rainfall_mm_h=158.1 if hid=='2023_Post_Haikui' else 0.,rainfall_is_imputed=hid!='2023_Post_Haikui',tail_label_is_approximate=hid=='2018_Mangkhut',rainfall_covariate_source='Official 158.1mm/h' if hid=='2023_Post_Haikui' else 'Missing observed rain; zero-excess scenario imputation, not an observed zero',overhead_share=P['overhead_hk' if city=='hongkong' else 'overhead_london'],source_class='official_heterogeneous_macro_evidence',scored_commensurate=metric!='qualitative',private_feeder_scada_validated=False,obs_restored_most_bound_h_high=72. if hid=='2018_Mangkhut' else None,obs_remote_tail_lower_h=96. if hid=='2018_Mangkhut' else None,obs_interruption_gt24h_count=13500. if hid=='2018_Mangkhut' else None,obs_est_eens_mwh=None,obs_direct_loss_hkd=None))
 return pd.DataFrame(rows)


def macro_state(theta,gust,rain,overhead,road_block=0.):
 # Registered conditional mixture; coefficients are engineering scenarios.
 loga,logtau,tail_logit=theta
 wind=np.log(max(gust,1)/45.)
 outage=float(expit(loga+np.log(max(overhead,1e-6))+P['outage_wind_slope']*wind+max(0,rain-50)/158.1))
 phi=float(expit(tail_logit+P['tail_wind_slope']*wind+P['tail_rain_slope']*max(0,rain-50)/158.1+P['tail_road_slope']*road_block+np.log(max(overhead,1e-6)/.15)))
 return outage,float(np.exp(logtau)),phi


def unrestored(t,tau,phi,road_block=0.):
 return (1-phi)*np.exp(-np.asarray(t)/P['tau_fast_h'])+phi*np.exp(-np.asarray(t)/(tau*(1+P['gamma_road']*road_block)))


def predicted_metric(theta,row):
 damage=float(lognormal_damage(row.wind_gust_proxy_ms,P['tree_wind_median'],P['tree_wind_beta']))*P['tree_exposure_share']
 outage,tau,phi=macro_state(theta,row.wind_gust_proxy_ms,row.rainfall_mm_h,row.overhead_share,damage)
 if row.official_metric=='cml_min':return outage*((1-phi)*P['tau_fast_h']+phi*tau*(1+P['gamma_road']*damage))*60
 if row.official_metric=='affected_customers_lower':return outage*row.obs_customer_accounts
 if row.official_metric=='restored_within_24h':return 1-unrestored(24,tau,phi,damage)
 return np.nan


def residual(theta,frame,priors=True):
 out=[]
 for row in frame[frame.scored_commensurate].itertuples():
  pred=predicted_metric(theta,row);lo=row.obs_metric_low;hi=row.obs_metric_high
  if row.official_metric=='restored_within_24h':out.append((min(0,pred-lo)+max(0,pred-hi))/.05)
  else:
   logp=np.log(max(pred,1e-12));lower=np.log(max(lo,1e-12));upper=np.log(hi) if pd.notna(hi) else np.inf
   out.append(min(0,logp-lower)+max(0,logp-upper))
  if pd.notna(row.obs_interruption_gt24h_count):
   damage=float(lognormal_damage(row.wind_gust_proxy_ms,P['tree_wind_median'],P['tree_wind_beta']))*P['tree_exposure_share']
   p0,tau,phi=macro_state(theta,row.wind_gust_proxy_ms,row.rainfall_mm_h,row.overhead_share,damage)
   tail=p0*row.obs_customer_accounts*unrestored(24,tau,phi,damage)
   ratio=np.log(max(tail,1e-12)/row.obs_interruption_gt24h_count);tol=P['tail_fit_relative_tolerance']
   out.append(min(0,ratio-np.log(1-tol))+max(0,ratio-np.log(1+tol)))
 if priors:out.extend(np.sqrt(P['macro_regularization'])*(theta-np.array([np.log(P['macro_prior_outage_scale']),np.log(P['macro_prior_repair_h']),P['macro_prior_tail_logit']])))
 return np.asarray(out)


def fit(frame):
 start=np.array([np.log(P['macro_prior_outage_scale']),np.log(P['macro_prior_repair_h']),P['macro_prior_tail_logit']]);active=frame.scored_commensurate.sum()
 if not active:return start,dict(fit_performed=False,training_observations=0,parameter_identified=False)
 result=least_squares(lambda t:residual(t,frame),start,bounds=([-12,np.log(.1),-5],[5,np.log(1000),5]),max_nfev=500)
 # Priors cannot manufacture identification. Count observation-only numerical rank.
 eps=1e-5;j=np.column_stack([(residual(result.x+np.eye(3)[k]*eps,frame,False)-residual(result.x-np.eye(3)[k]*eps,frame,False))/(2*eps) for k in range(3)])
 rank=int(np.linalg.matrix_rank(j)) if j.size else 0
 singular=np.linalg.svd(j,compute_uv=False) if j.size else np.array([]);condition=float(singular[0]/singular[-1]) if len(singular) and singular[-1]>1e-12 else None
 active_equations=int((np.linalg.norm(j,axis=1)>1e-9).sum())
 contributing_events=0
 for event in frame[frame.scored_commensurate].event_id:
  one=frame[frame.event_id.eq(event)]
  ej=np.column_stack([(residual(result.x+np.eye(3)[k]*eps,one,False)-residual(result.x-np.eye(3)[k]*eps,one,False))/(2*eps) for k in range(3)])
  contributing_events+=bool(np.any(np.linalg.norm(ej,axis=1)>1e-9))
 identified=bool(rank==3 and active_equations>3 and contributing_events>=4 and condition is not None and condition<100)
 return result.x,dict(fit_performed=bool(result.success),training_observations=int(len(residual(result.x,frame,False))),training_events=int(active),active_nonzero_equations=active_equations,active_distinct_events=int(contributing_events),identification_scope='Local rank conditioned on fixed engineering slopes, overhead, fast time and road impedance; not predictive identification',data_jacobian_rank=rank,parameter_identified=identified,data_jacobian_condition_number=condition,identification_condition_limit=100,regularized=True)


def evaluate():
 evidence=historical_evidence();theta,info=fit(evidence);rows=[]
 for row in evidence.itertuples():
  train=evidence[evidence.event_id.ne(row.event_id)];fold,fi=fit(train)
  other=evidence[evidence.city.ne(row.city)];trans,ti=fit(other)
  pred=predicted_metric(fold,row);transfer=predicted_metric(trans,row)
  low=row.obs_metric_low;high=row.obs_metric_high;hit=bool(pred>=low-1e-9 and (pd.isna(high) or pred<=high+1e-9)) if row.scored_commensurate else None
  logerror=float(abs(np.log10(pred/low))) if row.official_metric=='cml_min' else None
  base=evidence[evidence.city.eq(row.city)&evidence.official_metric.eq(row.official_metric)&evidence.event_id.ne(row.event_id)]
  baseline=float(base.obs_metric_low.dropna().median()) if base.obs_metric_low.notna().any() else None
  road_damage=float(lognormal_damage(row.wind_gust_proxy_ms,P['tree_wind_median'],P['tree_wind_beta']))*P['tree_exposure_share']
  outage,tau,phi=macro_state(fold,row.wind_gust_proxy_ms,row.rainfall_mm_h,row.overhead_share,road_damage)
  rows.append(dict(**row._asdict(),loocv_pred_same_metric=pred,transfer_pred_same_metric=transfer,loocv_interval_hit=hit,transfer_interval_hit=bool(transfer>=low-1e-9 and (pd.isna(high) or transfer<=high+1e-9)) if row.scored_commensurate else None,pred_outage_share_pct=100*outage,pred_tau_struct_h=tau,pred_tail_fraction=phi,pred_road_block=road_damage,pred_fast_tau_h=P['tau_fast_h'],pred_t95_h=predicted_t95(tau,phi,road_damage)[0],pred_t95_censored=predicted_t95(tau,phi,road_damage)[1],pred_t95_is_observed_truth=False,pred_restored_fraction_24h=1-unrestored(24,tau,phi,road_damage),pred_restored_fraction_72h=1-unrestored(72,tau,phi,road_damage),pred_customers_interruption_gt24h=outage*row.obs_customer_accounts*unrestored(24,tau,phi,road_damage) if pd.notna(row.obs_customer_accounts) else None,affected_count_mapping='Model assumes single initial affected cohort; cumulative affected and instantaneous outage are not empirically interchangeable',abs_err_t95_h=None,log10_ratio_err=logerror,within_factor_2=bool(logerror<=np.log10(2)) if logerror is not None else None,pred_cml_min=pred if row.official_metric=='cml_min' else None,abs_err_same_metric=abs(pred-low) if row.official_metric=='cml_min' else None,baseline_same_metric=baseline,training_event_ids=json.dumps(train.event_id.tolist()),training_parameters=json.dumps(fold.tolist()),fold_identified=fi.get('parameter_identified',False),transfer_identified=ti.get('parameter_identified',False),macro_interval_calibrated=fi['fit_performed'],macro_loocv_validated=False,validation_status='LOOCV_evaluated_not_independently_validated',model_limitation='Sparse heterogeneous interval labels; reconstructed covariates and assumed overhead shares; no independent outage accuracy claim'))
 result=pd.DataFrame(rows);summary=[]
 mangkhut=result[result.event_id.eq('HK_Mangkhut2018')].iloc[0]
 summary.extend([dict(city='hongkong',metric='Mangkhut_approx_observed_customers_gt24h',value=13500.,n=1,unit='customers',status='OFFICIAL_APPROXIMATE_DURATION_TAIL_REFERENCE_NOT_POINT_T95'),dict(city='hongkong',metric='Mangkhut_LOOCV_model_customers_gt24h',value=float(mangkhut.pred_customers_interruption_gt24h),n=1,unit='customers',status='GROUPED_HELDOUT_DURATION_TAIL_DIAGNOSTIC')])
 for city in ['hongkong','london']:summary.append(dict(city=city,metric='cross_city_common_endpoint_Spearman_rho',value=None,n=0,unit='rho',status='NOT_SCORED_NO_COMMON_COMMENSURATE_ENDPOINT'))
 for city,g in result.groupby('city'):
  eligible=g[g.scored_commensurate];points=g[g.official_metric.eq('cml_min')];n=len(points)
  summary.extend([dict(city=city,metric='macro_interval_loocv_hit_rate',value=float(eligible.loocv_interval_hit.mean()) if len(eligible) else None,n=len(eligible),unit='fraction',status='INTERVAL_CONSTRAINT_CHECK_NOT_SCADA_VALIDATION'),dict(city=city,metric='cross_city_transfer_interval_hit_rate',value=float(eligible.transfer_interval_hit.mean()) if len(eligible) else None,n=len(eligible),unit='fraction',status='REGULARIZED_TRANSFER_NOT_IDENTIFIED_IF_FEW_TRAINING_LABELS'),dict(city=city,metric='CML_MedAE',value=float(points.abs_err_same_metric.median()) if n else None,n=n,unit='min/customer',status='SCORED_COMMENSURATE' if n else 'NOT_SCORED'),dict(city=city,metric='CML_RMSE',value=float(np.sqrt(np.mean(points.abs_err_same_metric**2))) if n else None,n=n,unit='min/customer',status='SCORED_COMMENSURATE' if n else 'NOT_SCORED'),dict(city=city,metric='CML_Spearman_rho',value=float(spearmanr(points.obs_metric_low,points.loocv_pred_same_metric).statistic) if n>1 else None,n=n,unit='rho',status='SMALL_N_DIAGNOSTIC' if n>1 else 'NOT_SCORED'),dict(city=city,metric='CML_factor_of_2_hit_rate',value=float(points.within_factor_2.mean()) if n else None,n=n,unit='fraction',status='SCORED_COMMENSURATE' if n else 'NOT_SCORED')])
  if n:summary.append(dict(city=city,metric='CML_heldout_median_baseline_MAE',value=float(np.mean(abs(points.baseline_same_metric-points.obs_metric_low))),n=n,unit='min/customer',status='UNTRAINED_SAME_ENDPOINT_COMPARATOR'))
  for name in ['T95_MedAE','T95_RMSE','T95_Spearman_rho','exact_peak_share_error']:
   summary.append(dict(city=city,metric=name,value=None,n=0,unit='not scored',status='NOT_SCORED_NO_IDENTIFIED_POINT_LABELS'))
 # Preserve existing reference metrics as reference checks, not predictions.
 refs=pd.read_csv(ROOT/'tables/validation_scored.csv')
 for row in refs.itertuples():summary.append(dict(city='hongkong',metric=row.metric,value=row.value,n=row.n,unit=row.unit,status='EMPIRICAL_REFERENCE_NOT_INDEPENDENT_PREDICTION',source=row.source))
 solar=json.loads((ROOT.parent/'_sandbox/2026-10-28-earth-dashboard/site/data/hongkong/solar/meta.json').read_text())
 for row in solar.get('wsd_floating_pv',[]):summary.append(dict(city='hongkong',metric='WSD_FPV_2024_25_'+row['RESERVOIR'].split('/')[0].strip(),value=row['RENEWABLE_ENERGY']/1e6,n=1,unit='GWh (source kWh)',status='OBSERVED_YIELD_REFERENCE_CAPACITY_MATCH_NOT_IDENTIFIED',source='WSD CSDI wsd_rcd_1668136411916_32010; solar/meta.json'))
 return result,pd.DataFrame(summary),theta,info
