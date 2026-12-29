"""Sizing, dispatch order, and conditional economic stress tests."""
import numpy as np
import pandas as pd

from .v5_config import CITIES, P
from .v5_corroboration import observed_solar_climate_factor
from .v5_network import topology
from .v5_solver import annualized_cost, dispatch


def _sizing_row(city, level, experiment, design, sizing, policy, summary, frame):
    critical, pv, bess, diesel = sizing
    return dict(
        city=city, level=level, experiment=experiment, design=design,
        dispatch_policy=policy, portfolio_index=summary['portfolio_index'],
        portfolio=summary['portfolio'], critical_share=critical, pv_budget_share=pv,
        bess_power_share=bess, diesel_power_share=diesel,
        critical_energy_72h_mwh=summary['critical_energy_mwh'],
        installed_pv_mw=summary['installed_pv_mw'], survivable_pv_mw=summary['survivable_pv_mw'],
        bess_power_mw=summary['bess_power_mw'], bess_capacity_mwh=summary['bess_capacity_mwh'],
        bess_capacity_pct_of_72h_critical_energy=(
            100 * summary['bess_capacity_mwh'] / summary['critical_energy_mwh']),
        diesel_power_mw=summary['diesel_power_mw'], eens_72h_mwh=summary['eens_72h_mwh'],
        diesel_energy_mwh=summary['diesel_energy_mwh'],
        bess_discharge_mwh=summary['bess_discharge_total_mwh'],
        bess_discharge_offgrid_mwh=summary['bess_discharge_offgrid_mwh'],
        bess_discharge_total_mwh=summary['bess_discharge_total_mwh'],
        bess_charge_offgrid_mwh=summary['bess_charge_offgrid_mwh'],
        bess_charge_total_mwh=summary['bess_charge_total_mwh'],
        final_soc=float(frame.bess_soc.iloc[-1]) if summary['bess_capacity_mwh'] else np.nan,
        critical_continuity_pct=summary['critical_continuity_pct'],
        max_balance_residual_mw=summary['max_balance_residual_mw'],
        max_pv_residual_mw=summary['max_pv_residual_mw'], dispatch_scope=summary['dispatch_scope'],
        cost_and_dispatch_sizing_basis='Asset power shares of 0 C critical peak',
        pv_siting_basis='Fixed pre-disaster ranking and selection at each nominal budget',
        p7_transfer_basis='Automated upper bound, zero delay and full available transfer',
    )


def _offgrid_pv_sizing_rows(city, network, grid, baseline, baseline_frame):
    """Hold storm, BESS and diesel fixed and bracket the ideal PV surplus onset."""
    load = baseline_frame.crit_load_mw.to_numpy()
    critical_peak = baseline['installed_pv_mw'] / P['pv_budget_share']
    # Same hourly solar profile, storm transmittance and PR as exact dispatch.
    pv_per_surviving_mw = baseline_frame.pv_gen_mw.to_numpy() / baseline['survivable_pv_mw']
    island_probability = 1. - baseline_frame.p_grid_feeder_effective.to_numpy()
    candidate_hours = (pv_per_surviving_mw > 0.) & (island_probability > 0.)
    hourly_ratios = np.full(len(load), np.inf)
    np.divide(load, critical_peak * pv_per_surviving_mw, out=hourly_ratios, where=candidate_hours)
    first_surplus_hour = int(np.argmin(hourly_ratios))
    threshold = float(hourly_ratios[first_surplus_hour])
    # Unit irradiance, no fragility, and the smallest load at any hour yield
    # only a necessary lower bound. The simultaneous hourly threshold is exact
    # for intact PV under this forcing, with strictly positive surplus above it.
    unit_irradiance_factor = P['storm_cloud'] * P['pv_pr']
    lower_bound = float(load.min() / (critical_peak * unit_irradiance_factor))
    cases = [('registered_fixed_portfolio', P['pv_budget_share'], baseline, baseline_frame)]
    for design, share in [*((f'ideal_pv_{s:.2f}', s) for s in (.20, .50, 1., 1.50, 1.90, 2.)),
                          ('ideal_below_simultaneous_threshold', .99 * threshold),
                          ('ideal_above_simultaneous_threshold', 1.01 * threshold)]:
        ideal_pv_mw = critical_peak * share
        ideal_pv = dict(installed_mw=ideal_pv_mw, survivable_mw=ideal_pv_mw, fpv_share=0.)
        frame, summary = dispatch(city, 6, network, grid, ideal_pv, ideal_pv,
                                  params={'pv_budget_share': share})
        cases.append((design, share, summary, frame))
    rows = []
    for design, share, summary, frame in cases:
        sizing = (P['critical_share'], share, P['bess_power_share'], P['diesel_power_share'])
        row = _sizing_row(city, 5, 'offgrid_pv_surplus_threshold', design, sizing,
                          'battery_first_greedy', summary, frame)
        idealized = design != 'registered_fixed_portfolio'
        row.update(
            pv_siting_basis=('Ideal intact nameplate stress test without physical siting limits'
                             if idealized else 'Registered fixed pre-disaster physical portfolio'),
            idealized_unconstrained_pv=idealized,
            critical_peak_mw=critical_peak,
            min_critical_load_mw=float(load.min()),
            transmittance_times_pr=unit_irradiance_factor,
            unit_irradiance_intact_pv_output_mw=summary['installed_pv_mw'] * unit_irradiance_factor,
            max_modeled_storm_pv_output_mw=float(frame.pv_gen_mw.max()),
            unit_irradiance_min_load_lower_bound_pv_share=lower_bound,
            simultaneous_surplus_threshold_pv_share=threshold,
            simultaneous_surplus_threshold_local_hour=float(baseline_frame.local_clock_hour.iloc[first_surplus_hour]),
            expected_offgrid_pv_surplus_before_charge_limits_mwh=float(np.dot(
                island_probability, np.maximum(frame.pv_gen_mw.to_numpy() - load, 0.))),
        )
        rows.append(row)
    return rows


def sizing_dispatch_sensitivity(sites, theta):
    """Return one row per design, forcing, portfolio, and dispatch rule."""
    from .v5_coastal_coupled_model import run_case

    greedy = 'battery_first_greedy'
    reserve = 'diesel_first_when_refuel_open'
    sizing_portfolios = (2, 5, 6, 7)
    cases = [
        ('critical_share', f'critical_{share:.2f}', 5, (share, .20, .20, .15),
         greedy, sizing_portfolios)
        for share in (.10, .15, .20, .25)
    ]
    cases.extend(
        ('asset_sizing', label, 5, (.15, pv, bess, diesel), greedy, sizing_portfolios)
        for label, pv, bess, diesel in [
            ('low', .10, .10, .075), ('baseline', .20, .20, .15),
            ('high', .30, .30, .225),
        ]
    )
    cases.extend(
        ('dispatch_policy', policy, level, (.15, .20, .20, .15), policy, (6, 7))
        for level in (3, 5) for policy in (greedy, reserve)
    )
    rows = []
    for city in CITIES:
        results = {}
        for experiment, design, level, sizing, policy, portfolios in cases:
            critical, pv, bess, diesel = sizing
            key = (level, sizing, policy)
            if key not in results:
                params = dict(critical_share=critical, pv_budget_share=pv,
                              bess_power_share=bess, diesel_power_share=diesel,
                              dispatch_policy=policy)
                summaries, frames, _, _, network, grid = run_case(
                    city, level, sites, theta, params, all_economics=False)
                results[key] = summaries.set_index('portfolio_index', drop=False), frames, network, grid
            summaries, frames, network, grid = results[key]
            for pid in portfolios:
                summary = summaries.loc[pid]
                frame = frames.loc[frames.portfolio_index.eq(pid)].sort_values('hour')
                rows.append(_sizing_row(city, level, experiment, design, sizing, policy, summary, frame))
            if experiment == 'asset_sizing' and design == 'baseline':
                baseline = summaries.loc[6]
                baseline_frame = frames.loc[frames.portfolio_index.eq(6)].sort_values('hour')
                rows.extend(_offgrid_pv_sizing_rows(city, network, grid, baseline, baseline_frame))
    return pd.DataFrame(rows)


def _positive_reciprocal(value):
    return 1 / value if value > 0 else np.nan


def conditional_incremental_bcr(base, prices):
    """Value L3/L5 events and solve P2 thresholds from the nominal price table.

    The event ratio divides a single event's conditional avoided EENS value
    by one year of fixed cost (annualized CAPEX plus registered fixed O&M).
    It represents one assumed severe event per year. No p0 or truncated
    frequency weighting is applied to those event benefits. Event fuel is
    exposed as a separate variable cost, since its annual cost depends on
    the same unknown recurrence frequency.
    """
    rows = []
    rate = P['discount_rate']
    nominal = prices[prices.price_scenario.eq('base') & prices.discount_rate.eq(rate)]
    for city in CITIES:
        dispatch = base[base.city.eq(city)].set_index(['level', 'portfolio_index'])
        annual = nominal[nominal.city.eq(city)].set_index('portfolio_index')
        route = float(topology(city)[0].d_k2_km.mean())
        for level in (3, 5):
            for reference, portfolios in [(0, (2, 4, 5, 6, 7)), (2, (4, 5, 6, 7))]:
                ref = dispatch.loc[(level, reference)]
                ref_capex, ref_fixed = annualized_cost(
                    {**ref.to_dict(), 'portfolio_index': reference}, route, discount=rate)
                for pid in portfolios:
                    case = dispatch.loc[(level, pid)]
                    capex, fixed = annualized_cost(
                        {**case.to_dict(), 'portfolio_index': pid}, route, discount=rate)
                    avoided = float(ref.eens_72h_mwh - case.eens_72h_mwh)
                    fixed_usd = (fixed - ref_fixed) * 1e6
                    ann_capex_usd = (capex - ref_capex) * 1e6 * (
                        rate / (1 - (1 + rate) ** -P['project_life']))
                    event_fuel_usd = float(case.diesel_energy_mwh - ref.diesel_energy_mwh) * P['diesel_fuel_om_mwh']
                    for voll, suffix in [(5000, '5k'), (12000, '12k'), (20000, '20k')]:
                        benefit_usd = avoided * voll
                        frequency = fixed_usd / benefit_usd if benefit_usd > 0 else np.nan
                        net_benefit = benefit_usd - event_fuel_usd
                        fuel_frequency = fixed_usd / net_benefit if net_benefit > 0 else np.nan
                        rows.append(dict(
                            row_type='conditional_event', valuation_boundary='conditional_single_event_incremental', city=city, level=level,
                            portfolio_index=pid, reference_portfolio_index=reference,
                            discount_rate=rate, voll_usd_mwh=voll,
                            reference_eens_72h_mwh=ref.eens_72h_mwh,
                            portfolio_eens_72h_mwh=case.eens_72h_mwh,
                            avoided_conditional_eens_mwh=avoided,
                            incremental_capex_usd=(capex-ref_capex)*1e6,
                            annualized_incremental_capex_usd_per_year=ann_capex_usd,
                            annualized_incremental_fixed_cost_usd_per_year=fixed_usd,
                            incremental_event_fuel_cost_usd=event_fuel_usd,
                            single_event_avoided_interruption_value_usd=benefit_usd,
                            conditional_single_event_bcr=benefit_usd / fixed_usd,
                            conditional_single_event_capex_only_bcr=benefit_usd / ann_capex_usd,
                            break_even_event_frequency_per_year=frequency,
                            break_even_return_period_years=_positive_reciprocal(frequency),
                            break_even_capex_only_event_frequency_per_year=(
                                ann_capex_usd / benefit_usd if benefit_usd > 0 else np.nan),
                            break_even_fuel_inclusive_frequency_per_year=fuel_frequency,
                            break_even_fuel_inclusive_return_period_years=(
                                _positive_reciprocal(fuel_frequency)),
                            citywide_truncated_resilience_bcr_vs_p0=annual.loc[
                                pid, f'bcr_resilience_only_voll_{suffix}'],
                            citywide_truncated_dual_use_bcr_vs_p0=annual.loc[
                                pid, f'bcr_dual_use_voll_{suffix}'],
                            benefit_scope='Conditional disrupted feeder EENS, no p0 weighting',
                            cost_scope='Fixed annual cost includes annualized CAPEX and fixed O&M',
                            frequency_scope='Hypothetical repeated identical events, not fitted recurrence',
                        ))
        pv = annual.loc[2]
        tariff = P['hk_tariff_usd_kwh' if city == 'hongkong' else 'london_tariff_usd_kwh']
        resilience_usd = pv.expected_annual_avoided_eens_mwh * P['voll']
        fixed_usd = pv.annualized_total_cost_usd_m * 1e6  # P2 has no diesel.
        baseline_cloud = P['annual_cloud_factor']
        for scenario, climate in [('baseline', baseline_cloud),
                                  ('observed', observed_solar_climate_factor(city))]:
            annual_kwh = pv.annual_bluesky_solar_generation_mwh * 1000 * climate / baseline_cloud
            benefit_usd = annual_kwh * tariff + resilience_usd
            tariff_threshold = (fixed_usd - resilience_usd) / annual_kwh
            capex_multiplier = benefit_usd / fixed_usd
            rows.append(dict(
                row_type='p2_dual_use_break_even', valuation_boundary='citywide_p0_weighted_scenario_index', city=city, portfolio_index=2,
                reference_portfolio_index=0, discount_rate=rate, voll_usd_mwh=P['voll'],
                solar_climate_scenario=scenario, solar_climate_factor=climate,
                annual_solar_generation_mwh=annual_kwh/1000, baseline_tariff_usd_kwh=tariff,
                annualized_incremental_fixed_cost_usd_per_year=fixed_usd,
                citywide_truncated_resilience_bcr_vs_p0=resilience_usd/fixed_usd,
                citywide_truncated_dual_use_bcr_vs_p0=capex_multiplier,
                break_even_capex_multiplier=capex_multiplier,
                break_even_tariff_usd_kwh=tariff_threshold,
                expected_annual_avoided_eens_mwh=pv.expected_annual_avoided_eens_mwh,
                benefit_scope='Scenario-weighted annualized valuation index: city-weighted truncated marginal RP10–RP1000 EENS plus solar; not an empirical probability integral',
                cost_scope='P2 CAPEX and proportional fixed O&M scale together',
            ))
    # A level-specific represented disrupted critical cohort. All capacities,
    # costs, clean generation and exact conditional losses scale by its SAME
    # fraction. No facility count or observed clinical load is inferred.
    cohorts=[]
    for row in rows:
        if row['row_type'] != 'conditional_event':
            continue
        city=row['city'];level=row['level'];pid=row['portfolio_index']
        reference=row['reference_portfolio_index']
        case=base[base.city.eq(city)&base.level.eq(level)&base.portfolio_index.eq(pid)].iloc[0]
        nominal_city=nominal[nominal.city.eq(city)].set_index('portfolio_index')
        fraction=float(case.initial_outage_fraction)
        solar_usd=float(nominal_city.loc[pid,'annual_bluesky_solar_value_usd_m']-nominal_city.loc[reference,'annual_bluesky_solar_value_usd_m'])*1e6*fraction
        item=dict(row)
        # Scale extensive quantities only; frequencies and event/fixed ratios
        # are invariant to a consistently defined protected cohort size.
        for key in ['reference_eens_72h_mwh','portfolio_eens_72h_mwh','avoided_conditional_eens_mwh','incremental_capex_usd','annualized_incremental_capex_usd_per_year','annualized_incremental_fixed_cost_usd_per_year','incremental_event_fuel_cost_usd','single_event_avoided_interruption_value_usd']:
            item[key] *= fraction
        item.update(row_type='matched_critical_facility_cohort',valuation_boundary='matched_critical_facility_cohort',cohort_fraction_of_city_critical_load=fraction,cohort_fraction_basis='Modeled initially disrupted fraction p0; represented cohort, not identified individual facilities',cohort_installed_pv_mw=float(case.installed_pv_mw)*fraction,cohort_bess_capacity_mwh=float(case.bess_capacity_mwh)*fraction,cohort_diesel_power_mw=float(case.diesel_power_mw)*fraction,annual_incremental_clean_solar_value_usd=solar_usd,assumed_event_frequency_per_year=1.,benefit_scope='Matched represented disrupted critical-facility cohort; exact EENS, asset sizes, CAPEX, O&M and clean generation share one boundary',cost_scope='Installed capacities and fixed costs scaled to the same modeled disrupted cohort',valuation_scope='One identical conditional event per year is an illustrative assumption; no empirical recurrence calibration')
        fixed=item['annualized_incremental_fixed_cost_usd_per_year'];fuel=item['incremental_event_fuel_cost_usd'];benefit=item['single_event_avoided_interruption_value_usd']
        item['matched_cohort_resilience_only_bcr_one_event_per_year']=benefit/(fixed+fuel) if fixed+fuel>0 else np.nan
        item['matched_cohort_dual_use_bcr_one_event_per_year']=(benefit+solar_usd)/(fixed+fuel) if fixed+fuel>0 else np.nan
        item['matched_cohort_break_even_event_frequency_per_year']=max(0.,fixed-solar_usd)/(benefit-fuel) if benefit>fuel else np.nan
        cohorts.append(item)
    rows.extend(cohorts)
    result=pd.DataFrame(rows)
    result['citywide_annualization_label']='scenario-weighted annualized valuation index'
    result['empirical_joint_event_probability_validated']=False
    return result
