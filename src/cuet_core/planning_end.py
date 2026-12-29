"""Finite heuristic portfolio comparisons. Costs are arbitrary scenario inputs."""
import numpy as np
import pandas as pd
from .data_loader import ROOT
from .model_end import simulate,MODELS,FAMILIES
COST_BHKD={'hardening':.8,'autonomy':.4,'corridor':1.2}
BUDGETS=[10,30,50,100]
CASES=[(FAMILIES[0],4,'E1'),(FAMILIES[1],4,'E2'),(FAMILIES[2],4,'E1'),(FAMILIES[2],5,'E2')]
def run_criticality(w):
 base=simulate(w,FAMILIES[2],4,'E1',MODELS[2]);rows=[];f=w['facilities']
 for j,i in enumerate(w['core']):
  r=simulate(w,FAMILIES[2],4,'E1',MODELS[2],forced_node=int(i));rows.append(dict(node=int(i),id=f.id.iloc[i],name=f.name.iloc[i],sector=f.sector.iloc[i],subtype=f.subtype.iloc[i],marginal_footprint_m2h=r['footprint_hours_m2h']-base['footprint_hours_m2h'],marginal_hospital_isolation_m2h=r['hospital_mode_iv_m2h']-base['hospital_mode_iv_m2h'],**{('marginal_'+k):r[k]-base[k] for k in ['outage_mperson_h','economic_loss_hkd_b','total_loss_hkd_b'] if k in r}))
  if j%100==0:print('criticality',j,flush=True)
 df=pd.DataFrame(rows);df.to_csv(ROOT/'tables/node_criticality.csv',index=False);return df

def run_planning(w):
 crit=pd.read_csv(ROOT/'tables/node_criticality.csv');f=w['facilities'];c=w['cells'];base=[simulate(w,a,b,d,MODELS[2]) for a,b,d in CASES];rows=[];alloc=[];outcomes=[]
 # Restrict expensive action screening to 32 source-priority candidates per action.
 # This defines a finite candidate pool, not a search over all engineering options.
 demand=np.zeros(len(f))
 for sec,idx in w['catch'].items():np.add.at(demand,idx,c.footprint_m2.values)
 crit['source_priority']=crit.marginal_footprint_m2h.clip(lower=0)+crit.marginal_hospital_isolation_m2h.clip(lower=0)
 crit['catchment_tiebreak']=demand[crit.node.values]
 screen=[];reference=base[2]
 for action in COST_BHKD:
  eligible=crit
  if action=='autonomy':eligible=eligible[eligible.sector.isin(['water','telecom','health','transport','education'])]
  # Forced-outage sensitivity screens sources; catchment is only a tie-breaker.
  eligible=eligible.sort_values(['source_priority','catchment_tiebreak'],ascending=False).head(32)
  for row in eligible.itertuples():
   trial=simulate(w,*CASES[2],MODELS[2],intervention=[dict(node=int(row.node),action=action)])
   gain=reference['footprint_hours_m2h']-trial['footprint_hours_m2h'];health=reference['sector_health_m2h']-trial['sector_health_m2h']
   score=max(0.,gain)+max(0.,health)
   screen.append(dict(node=int(row.node),action=action,utility_gain_m2h=gain,hospital_effective_gain_m2h=health,screen_score=score,reference_case='compound_L4_E1',model_scope='M2_only'))
 candidates=pd.DataFrame(screen);candidates.to_csv(ROOT/'tables/planning_action_screen.csv',index=False)
 for mult in [.5,1.,2.]:
  for budget in BUDGETS:
   for strategy in ['S1','S2','S3','S4']:
    options=[]
    actions={'S1':['hardening'],'S2':['autonomy'],'S3':['corridor'],'S4':['hardening','autonomy','corridor']}[strategy]
    for row in candidates.itertuples():
     if row.action not in actions or row.screen_score<=1e-4:continue
     cost=COST_BHKD[row.action]*mult;options.append((row.screen_score/cost,int(row.node),row.action,cost))
    options.sort(reverse=True);spent=0.;chosen=[]
    for score,node,action,cost in options:
     if score<=0 or spent+cost>budget+1e-9:continue
     spent+=cost;chosen.append(dict(node=node,action=action))
    pid=f'{strategy}_B{budget}_C{mult:g}'
    for a in chosen:alloc.append(dict(portfolio=pid,**a,node_name=f.name.iloc[a['node']],district_proxy=int(f.district_proxy.iloc[a['node']]),cost_billion_HKD=COST_BHKD[a['action']]*mult))
    avoid=[];isol=[];cascade=[];extra_outcomes=[]
    for (family,level,energy),ref in zip(CASES,base):
     r=simulate(w,family,level,energy,MODELS[2],intervention=chosen);a=ref['footprint_hours_m2h']-r['footprint_hours_m2h'];b=ref['hospital_mode_iv_m2h']-r['hospital_mode_iv_m2h'];cc=ref['mode_II_m2h']-r['mode_II_m2h'];avoid.append(a);isol.append(b);cascade.append(cc);extra={k:r[k] for k in ['pop_outage_person_hours','outage_mperson_h','direct_damage_hkd_b','direct_damage_usd_b','economic_loss_hkd_b','economic_loss_usd_b','gdp_value_added_loss_hkd_b','total_loss_hkd_b','total_loss_usd_b','disrupted_footprint_m2_hours','disrupted_floor_area_m2_hours','clp_outage_mperson_h','hkei_outage_mperson_h','clp_vs_hkei_outage_ratio'] if k in r};extra.update({('avoided_'+k):ref[k]-r[k] for k in ['outage_mperson_h','economic_loss_hkd_b','total_loss_hkd_b'] if k in r});extra_outcomes.append(extra);outcomes.append(dict(portfolio=pid,model_scope='M2_only',independent_historical_validation=False,family=family,level=level,energy=energy,avoided_footprint_m2h=a,avoided_hospital_mode_iv_m2h=b,avoided_cascade_mode_II_m2h=cc,**extra))
    rows.append(dict(portfolio=pid,strategy=strategy,model_scope='M2_only',evidence_basis='hypothetical_counterfactual',independent_historical_validation=False,budget_billion_HKD=budget,cost_multiplier=mult,spent_billion_HKD=spent,unspent_billion_HKD=budget-spent,actions=len(chosen),unique_nodes=len({a['node'] for a in chosen}),avoided_footprint_m2h=np.mean(avoid),avoided_hospital_mode_iv_m2h=np.mean(isol),avoided_cascade_mode_II_m2h=np.mean(cascade),annual_EAL='NOT_SCORED',annual_welfare_BCR='NOT_SCORED',**({key:float(np.mean([x[key] for x in extra_outcomes])) for key in extra_outcomes[0] if key!='clp_vs_hkei_outage_ratio'} if extra_outcomes and extra_outcomes[0] else {})))
    print('planning',pid,flush=True)
 df=pd.DataFrame(rows)
 if 'clp_outage_mperson_h' in df:df['clp_vs_hkei_outage_ratio']=df.clp_outage_mperson_h/df.hkei_outage_mperson_h.replace(0,np.nan)
 df['pareto_finite_candidates']=False
 for mult,ix in df.groupby('cost_multiplier').groups.items():
  for i in ix:
   a=df.loc[i];others=df.loc[ix];no_worse=(others.spent_billion_HKD<=a.spent_billion_HKD);strict=(others.spent_billion_HKD<a.spent_billion_HKD)
   for metric in ['avoided_footprint_m2h','avoided_hospital_mode_iv_m2h','avoided_cascade_mode_II_m2h']:
    no_worse &= others[metric]>=a[metric];strict |= others[metric]>a[metric]
   df.loc[i,'pareto_finite_candidates']=not (no_worse&strict).any()
 df.to_csv(ROOT/'tables/planning_portfolios.csv',index=False);pd.DataFrame(alloc).to_csv(ROOT/'tables/planning_allocations.csv',index=False);pd.DataFrame(outcomes).to_csv(ROOT/'tables/planning_outcomes.csv',index=False)
 if 'outage_mperson_h' in df:
  allocation=pd.DataFrame(alloc)
  if len(allocation):
   roadmap=allocation.groupby(['district_proxy','action']).agg(action_count=('node','size'),scenario_cost_hkd_b=('cost_billion_HKD','sum')).reindex(pd.MultiIndex.from_product([range(18),list(COST_BHKD)],names=['district_proxy','action']),fill_value=0).reset_index()
   roadmap['scope']='All finite portfolios pooled; counts/costs not a recommended single plan'
   roadmap.to_csv(ROOT/'tables/district_planning_roadmap.csv',index=False)
 return df
