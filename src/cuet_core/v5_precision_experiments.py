"""Registered V5.3 counterfactuals with individually controlled changes."""
import numpy as np
import pandas as pd
from .v5_config import P,CITIES
from .v5_solver import dispatch,economic_recovery,allocation,annualized_cost,grid_trajectory
from .v5_coastal_data import solar_profile
from .v5_network import topology


def prior_counterfactual(sites,theta):
 from .v5_coastal_coupled_model import run_case,price_table
 rows=[]
 for source,vector in [('theta_fit',theta),('theta_prior',np.array([np.log(.1),np.log(72.),-1.]))]:
  for city in CITIES:
   profiles=[];economics=[];cases={}
   for level in range(1,6):
    sm,_,ec,_,_,grid=run_case(city,level,sites,vector)
    sm['return_period_yr']=[10,50,100,500,1000][level-1];ec['return_period_yr']=sm.return_period_yr.iloc[0]
    profiles.append(sm);economics.append(ec);cases[level]=(sm,grid)
   prices=price_table(pd.concat(profiles),pd.concat(economics))
   bcr=float(prices[prices.portfolio_index.eq(2)&prices.price_scenario.eq('base')&prices.discount_rate.eq(.05)].bcr_dual_use_voll_12k.iloc[0])
   for level in range(1,6):
    sm,grid=cases[level]
    static_sm,_,_,_,_,static=run_case(city,level,sites,vector,{'road_only_freeze':True})
    row=dict(city=city,level=level,parameter_source=source,macro_log_outage_scale=vector[0],tau_struct_h=float(np.exp(vector[1])),macro_tail_logit=vector[2],p0=grid['initial_outage_fraction'],phi=grid['tail_fraction'],coupled_grid_t95_days=grid['t95_days'],static_grid_t95_days=static['t95_days'],delta_grid_t95_days=static['t95_days']-grid['t95_days'],strict_monotone_ranking=bool(np.all(np.diff(sm.eens_72h_mwh)<0)),p2_dual_use_bcr_12k=bcr)
    row.update({f'p{i}_eens_72h_mwh':float(sm.loc[sm.portfolio_index.eq(i),'eens_72h_mwh'].iloc[0]) for i in range(8)})
    row.update({f'static_p{i}_eens_72h_mwh':float(static_sm.loc[static_sm.portfolio_index.eq(i),'eens_72h_mwh'].iloc[0]) for i in range(8)})
    row['static_strict_monotone_ranking']=bool(np.all(np.diff(static_sm.eens_72h_mwh)<0));rows.append(row)
 return pd.DataFrame(rows)


def single_factor_ablations(sites,theta):
 from .v5_coastal_coupled_model import run_case
 rows=[]
 for city in CITIES:
  for level in [3,5]:
   base,frames,econ,_,network,grid=run_case(city,level,sites,theta)
   for label,cfg,bundled in [('road_only_freeze',{'road_only_freeze':True},False),('flat_load_only',{'flat_load_only':True},False),('bundled_uncoupled',{},True)]:
    sm,_,ec,_,_,gg=run_case(city,level,sites,theta,cfg,uncoupled=bundled)
    for pid in [0,2,6,7]:
     a=base[base.portfolio_index.eq(pid)].iloc[0];b=sm[sm.portfolio_index.eq(pid)].iloc[0];ae=econ[econ.portfolio_index.eq(pid)].iloc[0];be=ec[ec.portfolio_index.eq(pid)].iloc[0]
     rows.append(dict(city=city,level=level,ablation=label,portfolio_index=pid,eens_72h_mwh=b.eens_72h_mwh,delta_eens_72h_mwh=b.eens_72h_mwh-a.eens_72h_mwh,grid_t95_days=gg['t95_days'],delta_grid_t95_days=gg['t95_days']-grid['t95_days'],diim_loss_usd_m=be.diim_loss_usd_m,delta_diim_loss_usd_m=be.diim_loss_usd_m-ae.diim_loss_usd_m))
   for pid in [0,2,6,7]:
    a=base[base.portfolio_index.eq(pid)].iloc[0];ae=econ[econ.portfolio_index.eq(pid)].iloc[0];be=ae.matched_boundary_unlinked_diim_usd_m
    rows.append(dict(city=city,level=level,ablation='io_only_unlinked',portfolio_index=pid,eens_72h_mwh=a.eens_72h_mwh,delta_eens_72h_mwh=0.,grid_t95_days=grid['t95_days'],delta_grid_t95_days=0.,diim_loss_usd_m=be,delta_diim_loss_usd_m=be-ae.diim_loss_usd_m))
   for screened_pid,unscreened_pid in [(2,1),(4,3)]:
    a=base[base.portfolio_index.eq(screened_pid)].iloc[0];b=base[base.portfolio_index.eq(unscreened_pid)].iloc[0];ae=econ[econ.portfolio_index.eq(screened_pid)].iloc[0];be=econ[econ.portfolio_index.eq(unscreened_pid)].iloc[0]
    rows.append(dict(city=city,level=level,ablation='siting_only_unscreened',portfolio_index=screened_pid,comparison_portfolio_index=unscreened_pid,eens_72h_mwh=b.eens_72h_mwh,delta_eens_72h_mwh=b.eens_72h_mwh-a.eens_72h_mwh,grid_t95_days=grid['t95_days'],delta_grid_t95_days=0.,diim_loss_usd_m=be.diim_loss_usd_m,delta_diim_loss_usd_m=be.diim_loss_usd_m-ae.diim_loss_usd_m))
 out=pd.DataFrame(rows)
 out['intervention_scope']=np.where(out.ablation.eq('road_only_freeze'),'Only road access is frozen; includes direct sector road-dependency shock, repair clock, and refueling channels over the full horizon','Single declared intervention; bundled_uncoupled changes multiple states')
 out['road_only_is_grid_clock_only']=False
 out['k2_backup_route_clearance_static']=False
 out['k2_backup_route_clearance_scope']='Dynamic network k=2 road_hourly retained, including road_only_freeze; primary repair/refuel/direct-sector road trajectory frozen'
 return out


def transfer_sensitivity(sites,theta):
 from .v5_coastal_coupled_model import run_case
 rows=[]
 for city in CITIES:
  for level in [3,5]:
   for label,delay,cap in [('upper_bound_automated_transfer_scenario',0,1.),('manual_2h_cap50',2,.5),('manual_4h_cap50',4,.5)]:
    sm,_,ec,_,_,grid=run_case(city,level,sites,theta,{'k2_transfer_delay_h':delay,'k2_transfer_cap':cap})
    r=sm[sm.portfolio_index.eq(7)].iloc[0].to_dict();r.update(scenario=label,k2_transfer_delay_h=delay,k2_transfer_cap=cap,grid_t95_days=grid['t95_days'],diim_loss_usd_m=float(ec.loc[ec.portfolio_index.eq(7),'diim_loss_usd_m'].iloc[0]));rows.append(r)
 return pd.DataFrame(rows)


def oat_economics(base):
 from .v5_coastal_coupled_model import risk_integral,annual_solar_value
 rows=[]
 for city in CITIES:
  g=base[base.city.eq(city)];base_eal=risk_integral(g[g.portfolio_index.eq(0)],'city_weighted_eens_72h_mwh');route=float(topology(city)[0].d_k2_km.mean())
  from .v5_corroboration import observed_solar_climate_factor
  observed=observed_solar_climate_factor(city)
  levers={'capex_only':[.7,1.,1.3],'tariff_only':[.7,1.,1.3],'solar_climate_factor':[.5,observed,.65,.8],'fuel_only':[.7,1.3],'discount_rate':[.03,.05,.08],'voll':[5000,12000,20000]}
  for pid in [2,6,7]:
   pf=g[g.portfolio_index.eq(pid)];ref=pf[pf.level.eq(3)].iloc[0].to_dict();avoid=base_eal-risk_integral(pf,'city_weighted_eens_72h_mwh');fuel=risk_integral(pf,'city_weighted_diesel_energy_mwh')*P['diesel_fuel_om_mwh']/1e6;solar,mwh,av=annual_solar_value(pf)
   for lever,values in levers.items():
    for value in values:
     cf=value if lever=='capex_only' else 1.;tf=value if lever=='tariff_only' else 1.;ff=value if lever=='fuel_only' else 1.;cl=value if lever=='solar_climate_factor' else .65;rate=value if lever=='discount_rate' else .05;voll=value if lever=='voll' else 12000
     cap,cost=annualized_cost(ref,route,price_factor=cf,discount=rate);cost+=fuel*ff;sv=solar*tf*cl/.65
     rows.append(dict(city=city,portfolio_index=pid,lever=lever,lever_value=value,capex_factor=cf,tariff_factor=tf,fuel_factor=ff,solar_climate_factor=cl,discount_rate=rate,voll_usd_mwh=voll,capex_usd_m=cap,annualized_total_cost_usd_m=cost,annual_solar_value_usd_m=sv,expected_annual_avoided_eens_mwh=avoid,bcr_resilience_only=avoid*voll/1e6/cost,bcr_dual_use=(sv+avoid*voll/1e6)/cost,net_annualized_cost_signed_usd_m=cost-sv,observed_climate_factor=observed))
 return pd.DataFrame(rows)


def equalized_cross_city(sites,theta,native,n=250):
 from scipy.stats import qmc
 from .v5_coastal_coupled_model import run_case,prcc,lhs_draws,draw_case_inputs
 names=['wind_fragility_median','flood_fragility_median','storm_cloud_transmittance','pv_pr_ghi','bess_rt_eff_inv','road_flood_depth_thresh','tau_clear','tau_repair','diim_sector_amp','voll_usd_mwh','gamma_road','overhead_share','macro_outage_scale','macro_tau_struct_h','macro_tail_logit']

 sample=lhs_draws(n,overhead_bounds=(.12,.35));rows=[]
 for city in CITIES:
  eq=[]
  for i,v in sample.iterrows():
   draw_theta,cfg=draw_case_inputs(city,v,overhead_equalized=True);cfg['solar_date']='2025-09-01'
   sm,_,_,_,_,grid=run_case(city,5,sites,draw_theta,cfg,all_economics=False,return_frames=False);r={name:float(v[name]) for name in names};r.update(p6_eens_72h_mwh=float(sm.loc[sm.portfolio_index.eq(6),'eens_72h_mwh'].iloc[0]),grid_t95_days=grid['t95_days'],bess_recharge_72h_mwh=float(sm.loc[sm.portfolio_index.eq(6),'bess_charge_offgrid_mwh'].iloc[0]));eq.append(r)
   if i%50==0:print('V5 equalized',city,i,'/',n,flush=True)
  for assumption,g in [('native',native[native.city.eq(city)&native.level.eq(5)]),('equalized',pd.DataFrame(eq))]:
   for output in ['p6_eens_72h_mwh','grid_t95_days','bess_recharge_72h_mwh']:
    vals=g[output].to_numpy();q=np.quantile(vals,[.025,.5,.975]);r,_=prcc(g[names].to_numpy(),vals);order=np.flatnonzero(np.isfinite(r));order=order[np.argsort(-np.abs(r[order]))][:3]
    row=dict(city=city,level=5,assumptions=assumption,output=output,n=len(g),median=q[1],ci95_low=q[0],ci95_high=q[2],overhead_low=.12 if assumption=='equalized' else (.08 if city=='hongkong' else .15),overhead_high=.35 if assumption=='equalized' else (.25 if city=='hongkong' else .5),overhead_midpoint=.235 if assumption=='equalized' else (.165 if city=='hongkong' else .325),solar_date='2025-09-01' if assumption=='equalized' or city=='hongkong' else '2025-02-18')
    row['sensitivity_status']='ESTIMABLE' if len(order) else 'CONSTANT_OUTPUT_NOT_ESTIMABLE'
    for k in range(1,4):row[f'top_driver_{k}']=None;row[f'top_prcc_{k}']=None
    for k,j in enumerate(order,1):row[f'top_driver_{k}']=names[j];row[f'top_prcc_{k}']=r[j]
    rows.append(row)
 return pd.DataFrame(rows)


def clearance_regime_sensitivity(sites,theta):
 """Finite road reopening delays versus an explicitly extreme static bound."""
 from .v5_coastal_coupled_model import run_case
 rows=[]
 for source,vector in [('theta_prior',np.array([np.log(.1),np.log(72.),-1.])),('theta_fit',theta)]:
  for city in CITIES:
   cases=[]
   for label,tau,static in [('3d',72.,False),('7d',168.,False),('14d',336.,False),('28d',672.,False),('no_reopening_static_bound',72.,True)]:
    sm,_,ec,_,_,grid=run_case(city,5,sites,vector,{'tau_clear_h':tau,'road_only_freeze':static,'freeze_k2_road_clearance':static})
    row=dict(city=city,level=5,parameter_source=source,clearance_regime=label,tau_clear_h=tau if not static else np.nan,static=static,grid_t95_days=grid['t95_days'],is_right_censored=grid['is_right_censored'])
    for pid in [6,7]:
     row[f'p{pid}_eens_72h_mwh']=float(sm.loc[sm.portfolio_index.eq(pid),'eens_72h_mwh'].iloc[0]);row[f'p{pid}_diim_loss_usd_m']=float(ec.loc[ec.portfolio_index.eq(pid),'diim_loss_usd_m'].iloc[0])
    cases.append(row)
   for row in cases:
    row['delta_t95_vs_no_reopening_days']=cases[-1]['grid_t95_days']-row['grid_t95_days'];row['delta_t95_vs_3d_days']=row['grid_t95_days']-cases[0]['grid_t95_days'];row['difference_sign_convention']='static minus regime; regime minus 3d';row['k2_backup_clearance_scope']='All primary and backup road reopening frozen at hour zero' if row['static'] else 'Primary and backup road reopening use the finite clearance regime';rows.append(row)
 return pd.DataFrame(rows)


def state_exact_vs_fractional(sites, theta):
 """Registered-case Jensen diagnostic; never clip or repair a negative bias."""
 from .v5_coastal_coupled_model import run_case
 rows=[]
 for city in CITIES:
  for level in (3,5):
   _,_,_,_,network,grid=run_case(city,level,sites,theta,all_economics=False)
   screened=allocation(sites,city,level);unscreened=allocation(sites,city,level,screened=False)
   for pid in range(8):
    _,exact=dispatch(city,pid,network,grid,screened,unscreened,dispatch_mode='state_exact')
    _,proxy=dispatch(city,pid,network,grid,screened,unscreened,dispatch_mode='fractional_proxy')
    e=exact['eens_72h_mwh'];f=proxy['eens_72h_mwh'];bias=e-f
    if bias < -1e-9:raise AssertionError(f'Registered Jensen diagnostic failed: {city} L{level} P{pid}: {bias}')
    rows.append(dict(
     city=city,level=level,portfolio_index=pid,eens_exact_state_mwh=e,
     eens_fractional_proxy_mwh=f,jensen_bias_mwh=bias,jensen_bias_pct=100*bias/e if e else 0.,
     bess_charge_offgrid_mwh=exact['bess_charge_offgrid_mwh'],bess_charge_total_mwh=exact['bess_charge_total_mwh'],
     bess_discharge_offgrid_mwh=exact['bess_discharge_offgrid_mwh'],
     bess_discharge_total_mwh=exact['bess_discharge_total_mwh'],
     bess_discharge_fractional_proxy_total_mwh=proxy['bess_discharge_total_mwh'],
     bess_discharge_fractional_proxy_offgrid_mwh=proxy['bess_discharge_offgrid_mwh'],
     bess_discharge_basis=exact['bess_discharge_basis'],
     scope='Exact expectation over monotone binary reconnection time; comparison with fractional availability plug-in, registered cases only',
    ))
 return pd.DataFrame(rows)


def water_dependence_dispatch_sensitivity(sites, theta):
    """Propagate registered PV water dependence through dispatch and recovery."""
    from .v5_coastal_coupled_model import run_case

    rows = []
    for city in CITIES:
        for level in (3, 5):
            baseline, _, _, _, network, grid = run_case(
                city, level, sites, theta, all_economics=False, return_frames=False)
            common, _, _, _, common_network, common_grid = run_case(
                city, level, sites, theta, {'pv_water_dependence': 'common_cause'},
                all_economics=False, return_frames=False)
            baseline = baseline.set_index('portfolio_index')
            common = common.set_index('portfolio_index')
            for pid in (2, 6, 7):
                a, b = baseline.loc[pid], common.loc[pid]
                rows.append(dict(
                    city=city, level=level, portfolio_index=pid,
                    independent_survivable_pv_mw=a.survivable_pv_mw,
                    common_cause_survivable_pv_mw=b.survivable_pv_mw,
                    delta_survivable_pv_mw=b.survivable_pv_mw - a.survivable_pv_mw,
                    independent_eens_72h_mwh=a.eens_72h_mwh,
                    common_cause_eens_72h_mwh=b.eens_72h_mwh,
                    delta_eens_72h_mwh=b.eens_72h_mwh - a.eens_72h_mwh,
                    independent_road_access_d0=network['road_access_d0'],
                    common_cause_road_access_d0=common_network['road_access_d0'],
                    max_abs_road_access_trajectory_difference=float(
                        np.max(np.abs(common_grid['road'] - grid['road']))),
                    independent_grid_t95_days=grid['t95_days'],
                    common_cause_grid_t95_days=common_grid['t95_days'],
                    delta_grid_t95_days=common_grid['t95_days'] - grid['t95_days'],
                    independent_grid_t95_right_censored=grid['is_right_censored'],
                    common_cause_grid_t95_right_censored=common_grid['is_right_censored'],
                    fixed_pre_disaster_portfolio=True,
                    pv_water_dependence_basis='Independent product versus maximum of pluvial and surge damage',
                    road_depth_basis='Maximum pluvial and surge depths in both cases',
                    absolute_water_level_datum_identified=False,
                ))
    return pd.DataFrame(rows)


def two_way_feedback_sensitivity(sites, theta_fit):
 """Uncalibrated bidirectional-feedback scenario; beta=0 is the primary model."""
 from .v5_coastal_coupled_model import run_case
 rows=[]
 for source,theta in [('theta_prior',np.array([np.log(.1),np.log(72.),-1.])),('theta_fit',theta_fit)]:
  for city in CITIES:
   for level in (3,5):
    baseline=None
    for beta in (0.,.25,.50):
     sm,_,ec,_,_,grid=run_case(city,level,sites,theta,{'feedback_beta':beta})
     if baseline is None:baseline=grid['t95_days']
     rows.append(dict(city=city,level=level,parameter_source=source,feedback_beta=beta,grid_t95_days=grid['t95_days'],delta_t95_vs_oneway_days=grid['t95_days']-baseline,p6_eens_72h_mwh=float(sm.loc[sm.portfolio_index.eq(6),'eens_72h_mwh'].iloc[0]),p7_eens_72h_mwh=float(sm.loc[sm.portfolio_index.eq(7),'eens_72h_mwh'].iloc[0]),diim_loss_usd_m=float(ec.loc[ec.portfolio_index.eq(7),'diim_loss_usd_m'].iloc[0]),feedback_scope='Uncalibrated electrical-restoration acceleration of road clearance; baseline beta zero'))
 return pd.DataFrame(rows)
