"""Explicit state handoffs, hourly balances and trajectory-driven economics."""
from functools import lru_cache
import numpy as np
import pandas as pd
from numba import njit
from .v5_config import P
from .v5_coastal_data import load_profile,solar_profile,lognormal_damage,rooftop_exposure_pool,pre_disaster_candidate_pool
from .v5_macro import macro_state
from .v5_network import access_trajectory
from zs import city_nexus_engine as CNE

PORTFOLIOS=['P0_GridOnly','P1_UnscreenedPV','P2_ScreenedPV','P3_UnscreenedPV_BESS4h','P4_ScreenedPV_BESS4h','P5_ScreenedPV_BESS8h','P6_ScreenedPV_BESS8h_RoadDiesel','P7_FullCoupled_P6_plus_k2']


def dynamic_allocation(sites,city,level,params=None,screened=True):
 p={**P,**(params or {})}
 floating=sites[sites.city.eq(city)&sites.level.eq(level)&sites.hazard_type.eq('compound')&sites.pv_type.eq('reservoir_fpv')&~sites.local_field_missing].copy()
 s=pd.concat([rooftop_exposure_pool(city,level).copy(),floating],ignore_index=True)
 if not screened and p.get('fpv_min_share',0.)==0:s=s[s.scale.eq('actual_built_footprint_pool')]
 median=np.where(s.pv_type.eq('reservoir_fpv'),p['fpv_wind_median'],p['wind_median']);beta=np.where(s.pv_type.eq('reservoir_fpv'),p['fpv_wind_beta'],p['wind_beta'])
 dw=lognormal_damage(s.peak_gust_ms.to_numpy(),median,beta);df=lognormal_damage(np.maximum(s.local_flood_depth_m.to_numpy()-p['inverter_plinth'],0),p['flood_median'],p['flood_beta']);ds=lognormal_damage(np.maximum(s.local_surge_depth_m.to_numpy()-p['inverter_plinth'],0),p['flood_median'],p['flood_beta']);ds=np.where(s.surge_immune,0,ds)
 # Saturated flood pixels only identify depth>=2.55m: use conservative damage=1 for planning.
 df=np.where(s.local_flood_depth_m.to_numpy()>=2.55,1.,df);ds=np.where(s.local_surge_depth_m.to_numpy()>=2.55,1.,ds)
 s['survival']=(1-dw)*(1-df)*(1-ds);target=p['pv_budget_share']*load_profile(city)[0].max()*p['critical_share']
 if not len(s) or s.raw_candidate_mw.sum()<target:raise ValueError('Insufficient known physical PV candidate capacity')
 if screened:
  s=s.sort_values(['survival','site_id'],ascending=[False,True]).copy();s['available_mw']=s.raw_candidate_mw;remaining=target;chosen=[];quota=p.get('fpv_min_share',0.)*target
  if quota>s[s.pv_type.eq('reservoir_fpv')].available_mw.sum()+1e-9:raise ValueError('Infeasible FPV minimum-share scenario')
  for idx,row in s[s.pv_type.eq('reservoir_fpv')].iterrows():
   amount=min(quota,row.available_mw)
   if amount>0:chosen.append((amount,row.survival,True));s.loc[idx,'available_mw']-=amount;quota-=amount;remaining-=amount
  for row in s.itertuples():
   amount=min(remaining,row.available_mw)
   if amount>0:chosen.append((amount,row.survival,row.pv_type=='reservoir_fpv'));remaining-=amount
   if remaining<=1e-9:break
  effective=sum(x*y for x,y,_ in chosen);fpv=sum(x for x,_,isfpv in chosen if isfpv)/target
 else:
  quota=p.get('fpv_min_share',0.);roof=s[s.scale.eq('actual_built_footprint_pool')];floating=s[s.pv_type.eq('reservoir_fpv')]
  if quota*target>floating.raw_candidate_mw.sum()+1e-9:raise ValueError('Infeasible unscreened FPV quota')
  roof_survival=np.average(roof.survival,weights=roof.raw_candidate_mw);fpv_survival=np.average(floating.survival,weights=floating.raw_candidate_mw) if quota else 0.
  effective=target*((1-quota)*roof_survival+quota*fpv_survival);fpv=quota
 return dict(installed_mw=target,survivable_mw=float(effective),hazard_survival=float(effective/target),fpv_share=float(fpv),known_pool_mw=float(s.loc[~s.local_field_missing,'raw_candidate_mw'].sum()),unresolved_pool_mw=float(s.loc[s.local_field_missing,'raw_candidate_mw'].sum()),matched_capacity_fulfilled=True,fpv_min_share=p.get('fpv_min_share',0.),overlapping_candidate_roofs_excluded=True)


def _survival(gust,flood,surge,is_fpv,surge_immune,p,common_water=False,both=False):
 """Conservative operational survival; saturated payload cells are censored."""
 med=np.where(is_fpv,p['fpv_wind_median'],p['wind_median'])
 beta=np.where(is_fpv,p['fpv_wind_beta'],p['wind_beta'])
 dw=lognormal_damage(gust,med,beta)
 df=lognormal_damage(np.maximum(flood-p['inverter_plinth'],0),p['flood_median'],p['flood_beta'])
 ds=lognormal_damage(np.maximum(surge-p['inverter_plinth'],0),p['flood_median'],p['flood_beta'])
 ds=np.where(surge_immune,0.,ds)
 df=np.where(flood>=2.55,1.,df)
 ds=np.where((surge>=2.55)&~surge_immune,1.,ds)
 if both:return (1-dw)*(1-df)*(1-ds),(1-dw)*(1-np.maximum(df,ds))
 water=(1-np.maximum(df,ds)) if common_water else (1-df)*(1-ds)
 return (1-dw)*water


@lru_cache(None)
def fixed_portfolio(city,strategy,target_mw=None):
 """Lock physical site IDs and nominal capacities once before all storms.

 Individual selected site identities are retained for audit. Identical exact
 five-level forcing histories are grouped only after selection, with summed
 MW, so evaluation changes no physical asset and introduces no bin rounding.
 """
 if strategy not in ('unscreened','screened','screened_fpv_quota25'):
  raise ValueError('Unknown pre-disaster portfolio: '+str(strategy))
 pool=pre_disaster_candidate_pool(city)
 cap=pool['raw_candidate_mw']; fpv=pool['is_fpv']; known=~pool['local_field_missing']
 target=P['pv_budget_share']*load_profile(city)[0].max()*P['critical_share'] if target_mw is None else float(target_mw)
 if not np.isfinite(target) or target<=0:raise ValueError('Fixed PV budget must be positive and finite')
 amount=np.zeros(len(cap),float)
 if strategy=='unscreened':
  valid=known&~fpv; total=cap[valid].sum()
  if total+1e-9<target:raise ValueError('Insufficient known rooftop capacity')
  amount[valid]=cap[valid]*(target/total)
 else:
  # Mask missing fields before sampling: never infer their physical exposure.
  valid=np.flatnonzero(known)
  if cap[valid].sum()+1e-9<target:raise ValueError('Insufficient known candidate capacity')
  scores=np.column_stack([_survival(pool['gust'][valid,j],pool['flood'][valid,j],pool['surge'][valid,j],fpv[valid],pool['surge_immune'][valid],P) for j in range(5)])
  rp=np.array([10.,50.,100.,500.,1000.]); x=1/rp
  # The sign of a descending integration axis is corrected; normalization
  # gives the exceedance-ladder average and leaves the ranking unchanged.
  weights=(x[:-1]-x[1:])/2
  expected=((scores[:,:-1]+scores[:,1:])*weights).sum(axis=1)/(x[0]-x[-1])
  order=np.lexsort((pool['site_id'][valid],-scores[:,2],-scores[:,4],-expected))
  ranked=valid[order]
  def fill(indices,required):
   available=cap[indices]-amount[indices]
   take=np.minimum(available,np.maximum(0.,required-np.r_[0.,np.cumsum(available)[:-1]]))
   amount[indices]+=take
   return float(take.sum())
  quota=.25*target if strategy=='screened_fpv_quota25' else 0.
  if quota and fill(ranked[fpv[ranked]],quota)<quota-1e-8:raise ValueError('Infeasible FPV minimum-share scenario')
  remaining=target-amount.sum()
  if fill(ranked,remaining)<remaining-1e-8:raise ValueError('Insufficient known candidate capacity')
 chosen=np.flatnonzero(amount>0)
 if not np.isclose(amount.sum(),target,rtol=0,atol=1e-7):raise AssertionError('Fixed portfolio budget mismatch')
 # Group only after physical selection, preserving exact float field values.
 fields=np.column_stack([pool['is_fpv'][chosen].astype(float),pool['surge_immune'][chosen].astype(float),pool['gust'][chosen],pool['flood'][chosen],pool['surge'][chosen]])
 unique,inverse=np.unique(fields,axis=0,return_inverse=True)
 grouped=np.bincount(inverse,weights=amount[chosen])
 return dict(city=city,strategy=strategy,site_id=pool['site_id'][chosen],allocated_mw=amount[chosen],
             physical_pool_indices=chosen,installed_mw=float(target),
             fpv_share=float(amount[fpv].sum()/target),known_pool_mw=float(cap[known].sum()),
             unresolved_pool_mw=float(cap[~known].sum()),group_allocated_mw=grouped,
             group_is_fpv=unique[:,0].astype(bool),group_surge_immune=unique[:,1].astype(bool),
             group_gust=unique[:,2:7],group_flood=unique[:,7:12],group_surge=unique[:,12:17],
             fixed_pre_disaster_portfolio=True)


def allocation(sites,city,level,params=None,screened=True):
 """Evaluate the fixed nominal allocation under a draw's damage parameters."""
 if not 1<=int(level)<=5:raise ValueError('level must be 1..5')
 p={**P,**(params or {})}; quota=float(p.get('fpv_min_share',0.))
 if not screened and quota:raise ValueError('Unscreened fixed portfolio has zero FPV quota')
 if screened and not (np.isclose(quota,0.) or np.isclose(quota,.25)):raise ValueError('Only registered 0% and 25% fixed FPV portfolios are available')
 strategy=('screened_fpv_quota25' if quota else 'screened') if screened else 'unscreened'
 budget_changed=(p['pv_budget_share']!=P['pv_budget_share'] or p['critical_share']!=P['critical_share'])
 target=p['pv_budget_share']*load_profile(city)[0].max()*p['critical_share'] if budget_changed else None
 f=fixed_portfolio(city,strategy,target) if budget_changed else fixed_portfolio(city,strategy); j=int(level)-1
 args=(f['group_gust'][:,j],f['group_flood'][:,j],f['group_surge'][:,j],f['group_is_fpv'],f['group_surge_immune'],p)
 survival,common=_survival(*args,both=True)
 dependence=p.get('pv_water_dependence','independent')
 if dependence not in ('independent','common_cause'):
  raise ValueError(f'Unknown PV water dependence: {dependence}')
 selected=common if dependence=='common_cause' else survival
 effective=float(np.dot(f['group_allocated_mw'],selected)); total=f['installed_mw']
 return dict(installed_mw=total,survivable_mw=effective,hazard_survival=effective/total,
             hazard_survival_common_cause_water=float(np.dot(f['group_allocated_mw'],common)/total),
             fpv_share=f['fpv_share'],known_pool_mw=f['known_pool_mw'],unresolved_pool_mw=f['unresolved_pool_mw'],
             matched_capacity_fulfilled=True,fpv_min_share=quota,overlapping_candidate_roofs_excluded=True,
             fixed_pre_disaster_portfolio=True,portfolio_strategy=strategy)


def fixed_siting_diagnostics(sites):
 """Compare locked assets against legacy re-siting and water dependence.

 Site rows retain the original unsaturated point estimate as an upper bound
 at censored depths; portfolio rows impose the conservative zero survival.
 """
 comparisons=[];water=[]
 for city in ('hongkong','london'):
  for level in range(1,6):
   for strategy in ('unscreened','screened','screened_fpv_quota25'):
    screened=strategy!='unscreened';params={'fpv_min_share':.25} if strategy=='screened_fpv_quota25' else {}
    fixed=allocation(sites,city,level,params,screened);dynamic=dynamic_allocation(sites,city,level,params,screened)
    comparisons.append(dict(city=city,level=level,strategy=strategy,installed_mw=fixed['installed_mw'],
     fixed_survival=fixed['hazard_survival'],dynamic_survival=dynamic['hazard_survival'],
     fixed_survivable_mw=fixed['survivable_mw'],dynamic_survivable_mw=dynamic['survivable_mw'],
     fixed_fpv_share=fixed['fpv_share'],dynamic_fpv_share=dynamic['fpv_share'],
     fixed_pre_disaster_portfolio=True,legacy_dynamic_pool_uses_gust_binning=True,
     dynamic_comparison_basis='Legacy level-specific re-siting with 0.25 m/s roof gust bins'))
    water.append(dict(city=city,level=level,unit_type='fixed_portfolio',site_id=strategy,
     independent_survival=fixed['hazard_survival'],common_cause_water_survival=fixed['hazard_survival_common_cause_water'],
     local_field_missing=False,depth_is_lower_bound=False,
     saturation_treatment='Conservative zero survival applied to each saturated allocated asset'))
  selected=sites[(sites.city==city)&(sites.scale=='candidate_site')&(sites.hazard_type=='compound')]
  for row in selected.itertuples():
   water.append(dict(city=city,level=row.level,unit_type='candidate_site',site_id=row.site_id,
    independent_survival=row.hazard_survival_idx,common_cause_water_survival=row.hazard_survival_common_cause_water,
    local_field_missing=bool(row.local_field_missing),depth_is_lower_bound=bool(row.depth_is_lower_bound),
    saturation_treatment='Censored-depth point estimates are upper bounds; no forced zero in site diagnostics'))
 return pd.DataFrame(comparisons),pd.DataFrame(water)


@njit(cache=False)
def _feedback_recovery(road_hourly, n, ceiling, tau_clear, beta, gamma_road,
                       fast_tau, structural_tau, tail_fraction):
    """Advance road clearance age and road-limited grid repair one hour at a time."""
    road = np.empty(n)
    restored = np.zeros(n)
    road_age = np.zeros(n)
    repair_clock = np.zeros(n)
    road[0] = road_hourly[0]
    last_observed_hour = len(road_hourly) - 1
    for hour in range(n - 1):
        # An explicit lag keeps this feedback causal. Roads in the current
        # hour constrain electrical repair during that hour.
        previous_restored = restored[hour - 1] if hour else 0.
        age = road_age[hour] + 1. + beta * previous_restored
        road_age[hour + 1] = age
        if age < last_observed_hour:
            # Age the existing wind-debris and flood-reopening trajectory.
            # Within an hourly interval, interpolate the modeled access.
            lower_hour = int(age)
            fraction = age - lower_hour
            road[hour + 1] = (road_hourly[lower_hour]
                             + fraction * (road_hourly[lower_hour + 1] - road_hourly[lower_hour]))
        else:
            # Age the same exponential clearance tail without reopening
            # geometrically disconnected hubs.
            obstruction = ceiling - road_hourly[-1]
            road[hour + 1] = ceiling - obstruction * np.exp(-(age - last_observed_hour) / tau_clear)
        repair_clock[hour + 1] = repair_clock[hour] + 1. / (1. + gamma_road * (1. - road[hour]))
        unrestored_fast = (1. - tail_fraction) * np.exp(-(hour + 1) / fast_tau)
        unrestored_structural = tail_fraction * np.exp(-repair_clock[hour + 1] / structural_tau)
        restored[hour + 1] = 1. - (unrestored_fast + unrestored_structural)
    return road, restored, road_age, repair_clock


def grid_trajectory(theta, city, gust, rain, state, params=None, static=False, feedback_beta=None):
    p = {**P, **(params or {})}
    n = int(p['restoration_horizon_h'])
    beta = float(p.get('feedback_beta', 0.) if feedback_beta is None else feedback_beta)
    if not np.isfinite(beta) or beta < 0.:
        raise ValueError('feedback_beta must be finite and nonnegative')
    road = access_trajectory(state, n, p['tau_clear_h'], static)
    overhead = p.get('overhead_share', p['overhead_hk' if city == 'hongkong' else 'overhead_london'])
    outage, tau, tail_fraction = macro_state(theta, gust, rain, overhead, 1. - road[0])
    fast_tau = np.clip(p['tau_fast_h'] * p['tau_repair_scale'], 2.5, 6.)
    structural_tau = tau * p['tau_repair_scale']
    feedback_active = beta > 0. and not static
    if feedback_active:
        road, restored, road_age, repair_clock = _feedback_recovery(
            np.asarray(state['road_hourly'][:72], dtype=float), n,
            float(state.get('road_access_ceiling', 1.)), p['tau_clear_h'],
            beta, p['gamma_road'], fast_tau, structural_tau, tail_fraction,
        )
        unrestored = 1. - restored
        repair_rate = 1. / (1. + p['gamma_road'] * (1. - road))
    else:
        # Keep the registered one-way trajectory exactly at beta=0.
        repair_rate = 1. / (1. + p['gamma_road'] * (1. - road))
        repair_clock = np.r_[0., np.cumsum(repair_rate[:-1])]
        hours = np.arange(n)
        road_age = np.zeros(n) if static else hours.astype(float)
        unrestored = ((1. - tail_fraction) * np.exp(-hours / fast_tau)
                      + tail_fraction * np.exp(-repair_clock / structural_tau))
        restored = 1. - unrestored
    hits = np.flatnonzero(restored >= p['restoration_target'])
    censored = not len(hits)
    t95 = float(hits[0] / 24) if len(hits) else n / 24
    return dict(
        grid=1. - outage * unrestored, feeder=restored, road=road,
        repair_access_rate=repair_rate, road_impedance_prior=p['gamma_road'],
        initial_outage_fraction=outage, repair_tau_h=structural_tau, tail_fraction=tail_fraction,
        fast_tau_h=fast_tau, restored_fraction=restored, t95_days=t95, is_right_censored=censored,
        t95_basis='95% of initially disrupted grid service restored; not95% absolute city service',
        feedback_beta=beta, feedback_active=feedback_active,
        road_clearance_clock_h=road_age, structural_repair_clock_h=repair_clock,
    )


def reconnection_distribution(hourly_availability):
    """Convert a 72-hour availability curve into a single-reconnection PMF."""
    availability = np.asarray(hourly_availability, dtype=float)
    if availability.shape != (72,) or not np.isfinite(availability).all():
        raise ValueError('Reconnection distribution requires 72 finite hourly probabilities')
    effective = np.maximum.accumulate(np.clip(availability, 0., 1.))
    weights = np.diff(np.r_[0., effective, 1.])
    total = float(weights.sum())
    if abs(total - 1.) >= 1e-12 or np.any(weights < -1e-15):
        raise ValueError('Invalid reconnection-time probability mass')
    if total != 1. or np.any(weights < 0.):
        weights = np.maximum(weights, 0.)
        weights /= weights.sum()
    return effective, weights


_DISPATCH_COLUMNS = (
    'grid_mw', 'pv_used_mw', 'bess_charge_mw', 'bess_discharge_mw', 'curtailment_mw',
    'diesel_mw', 'unserved_mw', 'bess_soc', 'bess_soc_before', 'diesel_fuel_mwh',
    'served_frac', 'bess_charge_offgrid_mw', 'prob_served_ge85', 'bess_discharge_offgrid_mw',
)


@njit(cache=False)
def _dispatch_paths(load, pv, effective, weights, refuel_open, diesel_limit, battery_power,
                    capacity, initial_soc, min_soc, max_soc, eta, diesel_power, fuel_capacity,
                    diesel_first_policy, fractional):
    """Dispatch each reconnection path before taking its weighted expectation."""
    expected = np.zeros((len(_DISPATCH_COLUMNS), len(load)))
    compensation = np.zeros_like(expected)
    max_power_residual = 0.
    max_pv_residual = 0.
    for reconnection_hour in range(len(weights)):
        weight = weights[reconnection_hour]
        stored = initial_soc * capacity
        fuel = fuel_capacity
        for hour in range(len(load)):
            online = hour >= reconnection_hour
            if fractional:
                grid_supply = load[hour] * effective[hour]
            else:
                grid_supply = load[hour] if online else 0.
            pv_to_load = min(pv[hour], max(0., load[hour] - grid_supply))
            remaining = max(0., load[hour] - grid_supply - pv_to_load)
            stored_before = stored

            if diesel_power and refuel_open[hour]:
                fuel = min(fuel_capacity, fuel + diesel_power)
            diesel_first = diesel_first_policy and refuel_open[hour] and fuel > 0.
            diesel = 0.
            if diesel_first:
                diesel = min(remaining, diesel_limit[hour], fuel)
                fuel -= diesel
                remaining -= diesel

            battery_output = min(remaining, battery_power, max(0., stored - capacity * min_soc) * eta)
            stored -= battery_output / eta
            remaining -= battery_output
            charge = min(max(0., pv[hour] - pv_to_load), battery_power,
                         max(0., capacity * max_soc - stored) / eta)
            stored += charge * eta

            if not diesel_first:
                diesel = min(remaining, diesel_limit[hour], fuel)
                fuel -= diesel
                remaining -= diesel

            unserved = max(0., remaining)
            curtail = pv[hour] - pv_to_load - charge
            served = 1. - unserved / load[hour] if load[hour] > 0. else 1.
            values = (
                grid_supply, pv_to_load, charge, battery_output, curtail,
                diesel, unserved, stored / capacity if capacity else 0.,
                stored_before / capacity if capacity else 0., fuel, served,
                charge if not online else 0., 1. if served >= .85 else 0.,
                battery_output if not online else 0.,
            )
            # Compensated summation keeps the weighted balance accurate even
            # when most paths share a large common grid or curtailment term.
            for column in range(len(values)):
                delta = weight * values[column] - compensation[column, hour]
                updated = expected[column, hour] + delta
                compensation[column, hour] = (updated - expected[column, hour]) - delta
                expected[column, hour] = updated

            power_residual = grid_supply + pv_to_load + battery_output + diesel + unserved - load[hour]
            pv_residual = pv_to_load + charge + curtail - pv[hour]
            max_power_residual = max(max_power_residual, abs(power_residual))
            max_pv_residual = max(max_pv_residual, abs(pv_residual))
    return expected, max_power_residual, max_pv_residual


def dispatch(city, portfolio, network, grid, screened, unscreened, onset=14., thermal=0.,
             params=None, uncoupled=False, return_frame=True, dispatch_policy=None,
             dispatch_mode='state_exact'):
    """Evaluate state-exact conditional dispatch or its fractional-grid diagnostic."""
    p = {**P, **(params or {})}
    pid = int(portfolio)
    hours = np.arange(72)
    local_hour = (onset + hours) % 24
    profile = load_profile(city, thermal)[0]
    base_peak = load_profile(city)[0].max() * p['critical_share']
    load = np.interp(local_hour, np.arange(25), np.r_[profile, profile[0]]) * p['critical_share']
    policy = p.get('dispatch_policy', 'battery_first_greedy') if dispatch_policy is None else dispatch_policy
    if policy not in ('battery_first_greedy', 'diesel_first_when_refuel_open'):
        raise ValueError(f'Unknown dispatch policy: {policy}')
    if dispatch_mode not in ('state_exact', 'fractional_proxy'):
        raise ValueError(f'Unknown dispatch mode: {dispatch_mode}')
    fractional = dispatch_mode == 'fractional_proxy'
    if uncoupled or p.get('flat_load_only', False):
        load[:] = load.mean()

    availability = np.asarray(grid['feeder'][:72], dtype=float).copy()
    road = np.asarray(grid['road'][:72], dtype=float)
    if uncoupled:
        availability[:] = availability[0]
    elif pid == 7:
        delay = int(p.get('k2_transfer_delay_h', 0))
        transfer_cap = float(p.get('k2_transfer_cap', 1.))
        gain = network['k2_gain_hourly']
        availability += (1. - availability) * gain * transfer_cap * (hours >= delay)
    # Compare both dispatch modes at the same hourly grid marginals.
    effective, weights = reconnection_distribution(availability)

    chosen = unscreened if pid in (1, 3) else screened
    _, sun, _ = solar_profile(city, p.get('solar_date'))
    sun_now = np.interp(local_hour, np.arange(25), np.r_[sun, sun[0]])
    usable_pv = chosen['installed_mw'] if uncoupled else chosen['survivable_mw']
    pv = usable_pv * sun_now * p['pv_pr'] * p['storm_cloud'] if pid else np.zeros(72)
    duration = 4 if pid in (3, 4) else 8 if pid >= 5 else 0
    battery_power = p['bess_power_share'] * base_peak if duration else 0.
    capacity = battery_power * duration
    diesel_power = p['diesel_power_share'] * base_peak if pid >= 6 else 0.
    expected, state_power_residual, state_pv_residual = _dispatch_paths(
        load, pv, effective, np.ones(1) if fractional else weights,
        uncoupled | (road >= p['refuel_gate']),
        diesel_power * np.exp(-p['diesel_decay_per_hour'] * hours),
        battery_power, capacity, p['soc_init'], p['soc_min'], p['soc_max'],
        np.sqrt(p['bess_rt_eff']), diesel_power, diesel_power * p['diesel_fuel_hours'],
        policy == 'diesel_first_when_refuel_open', fractional,
    )
    flows = dict(zip(_DISPATCH_COLUMNS, expected))
    if fractional:
        # A partly supplied proxy hour has no binary off-grid interpretation.
        flows['bess_charge_offgrid_mw'] = np.full(72, np.nan)
        flows['bess_discharge_offgrid_mw'] = np.full(72, np.nan)
    power_residual = (flows['grid_mw'] + flows['pv_used_mw'] + flows['bess_discharge_mw']
                      + flows['diesel_mw'] + flows['unserved_mw'] - load)
    pv_residual = flows['pv_used_mw'] + flows['bess_charge_mw'] + flows['curtailment_mw'] - pv
    mean_power_residual = float(np.max(np.abs(power_residual)))
    mean_pv_residual = float(np.max(np.abs(pv_residual)))
    max_power_residual = max(mean_power_residual, state_power_residual)
    max_pv_residual = max(mean_pv_residual, state_pv_residual)
    if not (max_power_residual < 1e-12 and max_pv_residual < 1e-12):
        raise ArithmeticError(f'Hourly dispatch balance exceeds tolerance: {max_power_residual:g} MW power, '
                              f'{max_pv_residual:g} MW PV for {city} P{pid} in {dispatch_mode}')
    frame = None
    if return_frame:
        frame = pd.DataFrame(dict(
            hour=hours, local_clock_hour=local_hour, crit_load_mw=load, p_grid=effective,
            p_grid_city_cohort=grid['grid'][:72], p_grid_feeder=grid['feeder'][:72],
            p_grid_feeder_after_k2=availability, p_grid_feeder_effective=effective,
            pv_gen_mw=pv, **flows, bess_capacity_mwh=capacity, bess_power_mw=battery_power,
            bess_rt_eff=p['bess_rt_eff'], road_access_idx=road, balance_residual_mw=power_residual,
            pv_balance_residual_mw=pv_residual, dispatch_mode=dispatch_mode,
        ))

    eens = float(flows['unserved_mw'].sum())
    diesel_energy = float(flows['diesel_mw'].sum())
    critical_energy = float(load.sum())
    initial_outage = grid['initial_outage_fraction']
    summary = dict(
        city=city, portfolio=PORTFOLIOS[pid], portfolio_index=pid, onset_hour=onset, thermal_surge_c=thermal,
        eens_72h_mwh=eens, city_weighted_eens_72h_mwh=float(initial_outage * eens),
        initial_outage_fraction=initial_outage,
        dispatch_scope='Conditional storm-disrupted critical feeder; city-normalized catchment nameplate',
        dispatch_mode=dispatch_mode, reconnection_state_count=0 if fractional else len(weights),
        critical_energy_mwh=critical_energy,
        critical_continuity_pct=float(100 * (1. - eens / critical_energy)) if critical_energy else 100.,
        lifeline_ge85_pct_hours=float(100 * flows['prob_served_ge85'].mean()),
        lifeline_ge85_basis='Expected share of hours meeting 85% service, calculated within each dispatch path',
        survivable_pv_mw=float(chosen['survivable_mw']) if pid else 0.,
        installed_pv_mw=float(chosen['installed_mw']) if pid else 0.,
        fpv_capacity_share=chosen['fpv_share'] if pid else 0., fpv_min_share_scenario=p.get('fpv_min_share', 0.),
        pv_selection_basis='Actual built-footprint-weighted hazard-blind rooftop siting versus survival-prioritized allocation; identical nameplate',
        k2_supply_bridge_is_engineering_scenario=pid == 7, grid_t95_metric_is_portfolio_independent=True,
        bess_capacity_mwh=capacity, bess_power_mw=battery_power, diesel_power_mw=diesel_power,
        bess_charge_offgrid_mwh=float(flows['bess_charge_offgrid_mw'].sum()),
        bess_charge_total_mwh=float(flows['bess_charge_mw'].sum()),
        bess_charge_basis=('PV-only total charging under fractional supply; off-grid quantity undefined'
                           if fractional else 'PV-only charging: off-grid before reconnection; total includes post-reconnection'),
        bess_discharge_offgrid_mwh=float(flows['bess_discharge_offgrid_mw'].sum()),
        bess_discharge_total_mwh=float(flows['bess_discharge_mw'].sum()),
        bess_discharge_basis=('Total discharge under fractional supply; off-grid quantity undefined'
                              if fractional else 'Discharge before reconnection; total also includes any later discharge'),
        diesel_energy_mwh=diesel_energy, city_weighted_diesel_energy_mwh=float(initial_outage * diesel_energy),
        max_balance_residual_mw=max_power_residual, max_pv_residual_mw=max_pv_residual,
        max_pv_balance_residual_mw=max_pv_residual,
        max_state_balance_residual_mw=state_power_residual, max_state_pv_balance_residual_mw=state_pv_residual,
        max_expected_balance_residual_mw=mean_power_residual, max_expected_pv_balance_residual_mw=mean_pv_residual,
        pv_budget_basis='Registered PV share of 0 C baseline city critical peak; fixed for onset/thermal comparisons',
        storage_duration_h=duration, source_class='coupled_conditional_scenario',
    )
    return frame, summary


def economic_matrix(city,params=None):
 p={**P,**(params or {})};profile=CNE.CITY_IO_PROFILES[city];sectors=profile['sectors'];w=np.array([s[2] for s in sectors]);w/=w.sum();power=np.array([s[3] for s in sectors]);road=np.array([s[4] for s in sectors])
 A=np.outer(p['io_outer_scale']*w,p['io_power_weight']*power+p['io_road_weight']*road+p['io_intercept'])
 for i,s in enumerate(sectors):
  if s[0] in ['UTL','TRA','ICT','INF']:A[i,:]=np.maximum(A[i,:],p['io_special_row_floor']*(power if s[0]=='UTL' else road if s[0]=='TRA' else p['io_other_floor']))
 np.fill_diagonal(A,np.clip(np.diag(A)*p['io_diagonal_scale'],p['io_diagonal_min'],p['io_diagonal_max']));s=A.sum(axis=0);A[:,s>p['io_column_cap']]*=p['io_column_cap']/s[s>p['io_column_cap']]
 # Feasible intermediate-output allocation as well as input-cost column sums.
 allocation=(A*w[None,:])/w[:,None];factor=min(1.,p['io_column_cap']/max(float(allocation.sum(axis=1).max()),1e-12));A*=factor
 return A,w,power,road,profile['annual_gdp_usd']


def economic_recovery(city,frame,grid,params=None,uncoupled=False):
 p={**P,**(params or {})};A,w,power,rdep,gdp=economic_matrix(city,p);f=grid['grid'].copy();f[:72]=grid['grid'][:72]+grid['initial_outage_fraction']*p['critical_share']*(frame.served_frac.to_numpy()-grid['feeder'][:72]);r=grid['road'];shock=np.clip(np.outer(1-f,power)+np.outer(1-r,rdep),0,1)*p['diim_amp'];shock=np.clip(shock,0,1)
 if uncoupled:
  # Unlinked sectors, same trajectory boundary; no Leontief propagation.
  A=np.zeros_like(A)
 hourly=gdp/8760*w;Astar=(A*hourly[None,:])/hourly[:,None];invB=np.linalg.inv(np.eye(len(w))-Astar)
 total=_diim_integral(shock,Astar,p['diim_k_per_h'],hourly)
 unlinked=_diim_integral(shock,np.zeros_like(Astar),p['diim_k_per_h'],hourly)
 # Ghosh row-vector supply shock is in USD/h before propagation, not a fraction.
 ghosh=float(np.minimum((shock*hourly)@invB,hourly).sum())

 return dict(diim_loss_usd_m=float(total/1e6),matched_boundary_unlinked_diim_usd_m=float(unlinked/1e6),matched_boundary_sector_propagation_increment_usd_m=float((total-unlinked)/1e6),city_power_service_mapping='City grid + p0*critical_share*(conditional feeder dispatch - conditional feeder grid); tail city grid only',io_normalization='Astar = diag(output)^-1 A diag(output)',io_max_allocation_row_sum=float(Astar.sum(axis=1).max()),io_max_technical_column_sum=float(A.sum(axis=0).max()),ghosh_supply_sensitivity_usd_m=float(ghosh/1e6),integrated_service_deficit_h=float((1-f).sum()),restoration_deficit_idx=float((1-f).mean()),structural_loss_idx=float(grid['initial_outage_fraction']),economic_horizon_h=len(f),io_spectral_radius=float(np.max(abs(np.linalg.eigvals(Astar)))),io_source_class='assumed_CNE_sector_matrix_not_measured_city_IO',bcr_with_diim_is_welfare=False)


@njit(cache=False)
def _diim_integral(shock,A,k,output):
 n=len(output);q=np.zeros(n);total=0.
 for t in range(len(shock)):
  new=np.empty(n)
  for i in range(n):
   value=0.
   for j in range(n):value+=A[i,j]*q[j]
   new[i]=min(1.,max(0.,q[i]+k*(value+shock[t,i]-q[i])))
   total+=new[i]*output[i]
  q=new
 return total


def annualized_cost(summary,mean_route_km,params=None,price_factor=1.,discount=None):
 p={**P,**(params or {})};r=p['discount_rate'] if discount is None else discount;n=p['project_life'];crf=r*(1+r)**n/((1+r)**n-1);pv_kw=1000*summary['installed_pv_mw'];fpv=summary['fpv_capacity_share'];pv=pv_kw*((1-fpv)*p['pv_capex_kw']+fpv*p['fpv_capex_kw']);bess=1000*(summary['bess_power_mw']*p['bess_power_capex_kw']+summary['bess_capacity_mwh']*p['bess_energy_capex_kwh']);diesel=1000*summary['diesel_power_mw']*p['diesel_capex_kw'];mesh=(mean_route_km*p['feeder_cost_km']+p['switchgear_cost'])*(18 if summary['city']=='hongkong' else 33) if summary['portfolio_index']==7 else 0.
 capex=price_factor*(pv+bess+diesel+mesh);cost=capex*(crf+p['fixed_opex_fraction'])
 return capex/1e6,cost/1e6
