"""Finite recovery-objective extension; preserves the legacy 48 stress rows.

Same state equations and costs. The new screen targets energy-node hours below
95% over 720h; it is not a pure objective-only ablation of the frozen 168h
service screen. Both share the original core-node universe and top32/action cap.
"""
import json
import numpy as np
import pandas as pd
from .data_loader import ROOT,DISTRICTS
from .model_end import simulate,MODELS,FAMILIES
from .planning_end import COST_BHKD,BUDGETS
from .energy_security import EnergyObserver,historical_sources,wind_template,event_override,recovery_time,restoration_savings


def evaluate(w,case,actions=None):
    obs=EnergyObserver(w)
    result=simulate(w,case['family'],case['level'],case['energy'],MODELS[2],hours=720,initial_unavailability=case.get('override'),intervention=actions,observer=obs)
    return result,obs,obs.recovery()


def metrics(base,trial,annual):
    br,bo,b=base;r,o,q=trial;row={}
    for n in [90,95,99]:
        before=b[f'energy_t{n}_h'];after=q[f'energy_t{n}_h'];bc=b[f'energy_t{n}_censored'];ac=q[f'energy_t{n}_censored'];bounds=restoration_savings(before,bc,after,ac)
        row.update({f'baseline_t{n}_h':before,f'portfolio_t{n}_h':after,f'baseline_t{n}_censored':bc,f'portfolio_t{n}_censored':ac,f'delta_t{n}_h':bounds['estimate'],f'delta_t{n}_status':bounds['status'],f'delta_t{n}_lower_bound_h':bounds['lower'],f'delta_t{n}_upper_bound_h':bounds['upper']})
    row.update(baseline_unrecovered_energy_node_hours=b['unrecovered_energy_node_hours'],portfolio_unrecovered_energy_node_hours=q['unrecovered_energy_node_hours'],avoided_unrecovered_energy_node_hours=b['unrecovered_energy_node_hours']-q['unrecovered_energy_node_hours'],avoided_unserved_energy_gwh_eq=float(annual/8760*((bo.cell_hours-o.cell_hours)@o.pop/o.total)),avoided_outage_mperson_h=br['outage_mperson_h']-r['outage_mperson_h'],energy_nodes=q['energy_nodes'],horizon_h=720,independent_historical_prediction=False,annual_welfare_BCR='NOT_SCORED')
    return row


def finite_select(screen,strategy,budget,multiplier):
    allowed={'S1':['hardening'],'S2':['autonomy'],'S3':['corridor'],'S4':['hardening','autonomy','corridor']}[strategy]
    options=[]
    for r in screen.itertuples():
        if r.action not in allowed or r.score<=0:continue
        cost=COST_BHKD[r.action]*multiplier
        options.append((r.score/cost,int(r.node),r.action,cost))
    options.sort(reverse=True);spent=0.;chosen=[]
    for _,node,action,cost in options:
        if spent+cost<=budget+1e-9:
            chosen.append(dict(node=node,action=action));spent+=cost
    return chosen,spent


def run(w,annual):
    t=ROOT/'tables'
    historical=next((m,tr) for m,tr in historical_sources()[0] if m['event_id']=='2018_Mangkhut')
    wind,receipts=wind_template(w,historical[0]['event_id'],historical[1]);override=event_override(w,historical[0],wind)
    cases=[dict(case_id='compound_L4_E1',family=FAMILIES[2],level=4,energy='E1'),dict(case_id='2018_Mangkhut',family=FAMILIES[0],level=4,energy='E0',override=override),dict(case_id='compound_L5_E2',family=FAMILIES[2],level=5,energy='E2')]
    baseline={c['case_id']:evaluate(w,c) for c in cases}
    for c in cases[:2]:
        if baseline[c['case_id']][2]['energy_t95_censored']:raise AssertionError('Reference baseline T95 unexpectedly censored')
    f=w['facilities'];core=np.asarray(w['core']);ref=baseline['compound_L4_E1'][1]
    # Screening universe identical to the original 747 forced-node universe.
    priority=np.zeros(len(f));burden=np.sum(np.asarray(ref.facility_frames)<.95,axis=0)
    priority[ref.ids]=burden
    support=np.zeros(len(f))
    for sector in ['water','telecom']:
        np.add.at(support,w['mapping'][sector][ref.ids],burden)
    candidates=[];screenrows=[];reference=cases[0]
    for action in COST_BHKD:
        eligible=core[np.isin(f.sector.to_numpy()[core],['water','telecom','health','transport','education'])] if action=='autonomy' else core
        weights=support if action=='autonomy' else priority+support
        ordered=sorted(eligible,key=lambda i:(-weights[i],int(i)))[:32]
        for i in ordered:
            trial=evaluate(w,reference,[dict(node=int(i),action=action)])
            score=baseline[reference['case_id']][2]['unrecovered_energy_node_hours']-trial[2]['unrecovered_energy_node_hours']
            screenrows.append(dict(node=int(i),action=action,score=float(max(0,score)),raw_avoided_unrecovered_energy_node_hours=float(score),candidate_priority=float(weights[i]),screening_objective='energy_node_recovery',reference_case='compound_L4_E1',reference_horizon_h=720,candidate_universe='original747core',per_action_cap=32))
        print('energy-objective-screen',action,len(ordered),flush=True)
    screen=pd.DataFrame(screenrows);screen.to_csv(t/'energy_recovery_action_screen.csv',index=False)
    oldplans=pd.read_csv(t/'planning_portfolios.csv');oldalloc=pd.read_csv(t/'planning_allocations.csv')
    for p in oldplans.itertuples():
        actions=[dict(node=int(r.node),action=r.action) for r in oldalloc[oldalloc.portfolio.eq(p.portfolio)].itertuples()]
        candidates.append(dict(portfolio=p.portfolio,strategy=p.strategy,budget_billion_HKD=p.budget_billion_HKD,cost_multiplier=p.cost_multiplier,spent_billion_HKD=p.spent_billion_HKD,screening_objective='service_disruption',actions=actions))
    allocations=[]
    for mult in [.5,1.,2.]:
        for budget in BUDGETS:
            for strategy in ['S1','S2','S3','S4']:
                actions,cost=finite_select(screen,strategy,budget,mult);pid=f'ENERGY_{strategy}_B{budget}_C{mult:g}'
                candidates.append(dict(portfolio=pid,strategy=strategy,budget_billion_HKD=budget,cost_multiplier=mult,spent_billion_HKD=cost,screening_objective='energy_node_recovery',actions=actions))
                allocations.extend(dict(portfolio=pid,node=a['node'],action=a['action'],cost_billion_HKD=COST_BHKD[a['action']]*mult) for a in actions)
    pd.DataFrame(allocations,columns=['portfolio','node','action','cost_billion_HKD']).to_csv(t/'energy_recovery_allocations.csv',index=False)
    cross=pd.read_csv(t/'cell_district_exposure.csv');weights=np.zeros((18,len(w['cells'])))
    np.add.at(weights,(cross.district_proxy.to_numpy(int),cross.cell.to_numpy(int)),cross.allocated_population.to_numpy())
    if not np.allclose(weights.sum(axis=0),w['cells'].allocated_population):raise ValueError('District population not conserved')
    rows=[];districts=[];fs=f.iloc[ref.ids];legacy=pd.read_csv(t/'energy_security_recovery_portfolios.csv').set_index('portfolio')
    for plan in candidates:
        metadata={k:v for k,v in plan.items() if k!='actions'}
        for case in cases:
            trial=evaluate(w,case,plan['actions']);base=baseline[case['case_id']];m=metrics(base,trial,annual)
            row=dict(**metadata,case_id=case['case_id'],**m,screening_scope='Finite screen, not global optimization; legacy service screen168h vs new energy screen720h, not objective-only causal ablation')
            if plan['screening_objective']=='service_disruption' and case['case_id']=='compound_L5_E2':
                frozen=legacy.loc[plan['portfolio']]
                for new,old in [('avoided_unserved_energy_gwh_eq','avoided_energy_gwh_eq'),('avoided_outage_mperson_h','avoided_outage_mperson_h')]:
                    if not np.isclose(row[new],frozen[old],rtol=1e-9,atol=1e-7):raise AssertionError('Legacy stress result changed')
                if bool(frozen.energy_t95_censored)!=row['portfolio_t95_censored']:raise AssertionError('Legacy censor changed')
            rows.append(row)
            bframes=np.asarray(base[1].facility_frames);qframes=np.asarray(trial[1].facility_frames)
            be=weights@base[1].cell_hours;qe=weights@trial[1].cell_hours
            bshare=be/be.sum() if be.sum()>0 else weights.sum(axis=1)/weights.sum()
            qshare=qe/qe.sum() if qe.sum()>0 else weights.sum(axis=1)/weights.sum()
            for d in range(18):
                mask=fs.district_proxy.eq(d).to_numpy();nn=int(mask.sum());record=dict(**metadata,case_id=case['case_id'],district_proxy=d,district=DISTRICTS[d][0],energy_nodes=nn,horizon_h=720)
                for n in [90,95,99]:
                    b,bc=recovery_time(bframes[:,mask].mean(axis=1),n/100) if nn else (None,True);q,qc=recovery_time(qframes[:,mask].mean(axis=1),n/100) if nn else (None,True);bounds=restoration_savings(b,bc,q,qc) if nn else dict(estimate=None,lower=None,upper=None,status='NO_ENERGY_NODES')
                    record.update({f'baseline_t{n}_h':b,f'portfolio_t{n}_h':q,f'baseline_t{n}_censored':bc,f'portfolio_t{n}_censored':qc,f'delta_t{n}_h':bounds['estimate'],f'delta_t{n}_status':bounds['status'],f'delta_t{n}_lower_bound_h':bounds['lower'],f'delta_t{n}_upper_bound_h':bounds['upper']})
                record['avoided_unserved_energy_gwh_eq']=float(annual/8760*(be[d]-qe[d])/weights.sum())
                record['avoided_outage_mperson_h']=float(base[0]['outage_mperson_h']*bshare[d]-trial[0]['outage_mperson_h']*qshare[d])
                record['downstream_spatial_basis']='City common-service totals allocated by each run energy-deficit share; not independent local service prediction'
                record['avoided_unrecovered_energy_node_hours']=int(np.sum(bframes[:,mask]<.95)-np.sum(qframes[:,mask]<.95))
                districts.append(record)
        print('recovery-comparison',plan['portfolio'],flush=True)
    df=pd.DataFrame(rows);df.to_csv(t/'energy_recovery_comparison.csv',index=False);pd.DataFrame(districts).to_csv(t/'energy_recovery_district_comparison.csv',index=False)
    pd.DataFrame([dict(case_id=c['case_id'],**baseline[c['case_id']][2]) for c in cases]).to_csv(t/'energy_recovery_baselines.csv',index=False)
    summary=dict(comparison_rows=len(df),district_rows=len(districts),portfolios_per_objective=48,objectives=['service_disruption','energy_node_recovery'],cases=[c['case_id'] for c in cases],screen_single_actions=len(screen),screen_reference='compound_L4_E1_720h',legacy48_L5E2_unchanged=True,baseline_t95_h={c['case_id']:baseline[c['case_id']][2]['energy_t95_h'] for c in cases},resolved=[])
    for (case,objective),g in df.groupby(['case_id','screening_objective']):
        finite=g.delta_t95_h.dropna();summary['resolved'].append(dict(case_id=case,screening_objective=objective,uncensored_pairs=int(len(finite)),delta_t95_range=[float(finite.min()),float(finite.max())] if len(finite) else None,avoided_node_hours_range=[float(g.avoided_unrecovered_energy_node_hours.min()),float(g.avoided_unrecovered_energy_node_hours.max())],avoided_energy_gwh_eq_range=[float(g.avoided_unserved_energy_gwh_eq.min()),float(g.avoided_unserved_energy_gwh_eq.max())],t95_status_counts={str(k):int(v) for k,v in g.delta_t95_status.value_counts().items()},portfolio_t95_range=[float(g.portfolio_t95_h.min()),float(g.portfolio_t95_h.max())] if g.portfolio_t95_h.notna().any() else None,strict_lower_bound_range=[float(g.delta_t95_lower_bound_h.min()),float(g.delta_t95_lower_bound_h.max())] if g.delta_t95_status.eq('STRICT_LOWER_BOUND').all() else None))
    (t/'energy_recovery_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    w.setdefault('energy_security_sources',[]).extend(receipts)
    return summary
