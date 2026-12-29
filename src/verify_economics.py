"""Lifecycle checks in USD, MW and MWh. Annual table costs are in million USD."""
from itertools import product
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd


from src.build_v6_external_validation import check, near


def crf(rate):
    return rate / (1 - (1 + rate)**-20)


def verify_economics(data):
    def load(name):
        return pd.read_csv(data / ("v5_" + name + ".csv"), float_precision="round_trip")

    base = load("exp2_coupled_72h_summary").query("onset_hour == 14 and thermal_surge_c == 0")
    prices = load("exp5_techno_economics_pareto")
    events = load("exp5_conditional_incremental_bcr")
    dispatch = base.set_index(["city", "portfolio_index", "level"], verify_integrity=True).sort_index()
    annual = prices.set_index(["city", "portfolio_index", "price_scenario", "discount_rate"],
                              verify_integrity=True)
    check((len(base), len(prices), len(events)) == (80, 144, 220), "Table 8 coverage")
    factors = {"base": 1., "low": .7, "high": 1.3}
    cities = {"hongkong": (2355.9950767432165, .14), "london": (1579.6269398315264, .18)}
    voll = {5000: "5k", 12000: "12k", 20000: "20k"}
    for city, (ghi, tariff) in cities.items():
        for pid in range(8):
            g = dispatch.loc[(city, pid), :].sort_index(ascending=False)
            check(list(g.index) == [5, 4, 3, 2, 1], "risk levels")
            prob = 1 / g.return_period_yr.to_numpy()
            check(list(prob) == [.001, .002, .01, .02, .1], "risk ladder")

            def integral(values):
                return float(np.trapezoid(values, prob))

            for field in ("eens_72h_mwh", "diesel_energy_mwh"):
                weighted = g.initial_outage_fraction * g[field]
                for a, b in zip(weighted, g["city_weighted_" + field]):
                    near(a, b, (city, pid, field))
            loss = integral(g.city_weighted_eens_72h_mwh)
            if pid == 0:
                baseline = loss
            avoided = baseline - loss
            mw = g.installed_pv_mw.iloc[0]
            availability = 1 - integral(1 - g.survivable_pv_mw / mw) * 168/8760 if mw else 1.
            solar = mw * ghi * .65 * .8 * availability
            fuel = 250 * integral(g.city_weighted_diesel_energy_mwh)
            for scenario, rate in product(factors, [.03, .05, .08]):
                key = (city, pid, scenario, rate)
                r = annual.loc[key]
                factor = factors[scenario]
                near(r.price_factor, factor, key)
                near(r.expected_annual_avoided_eens_mwh, avoided, key)
                near(r.annual_pv_availability, availability, key)
                near(r.annual_bluesky_solar_generation_mwh, solar, key)
                revenue = solar * 1000 * tariff * factor
                near(r.annual_bluesky_solar_value_usd_m * 1e6, revenue, key)
                cost = r.capex_usd_m * 1e6 * (crf(rate) + .02) + fuel * factor
                near(r.annualized_total_cost_usd_m * 1e6, cost, key)
                for value, suffix in voll.items():
                    for name, benefit in [("bcr", 0), ("bcr_resilience_only", 0),
                                          ("bcr_dual_use", revenue)]:
                        ratio = r[name + "_voll_" + suffix]
                        if pid == 0:
                            check(cost == 0 and np.isnan(ratio), key)
                        else:
                            near(ratio, (avoided * value + benefit) / cost, (key, name, suffix))

    observed = set()
    for e in events.itertuples():
        city, pid, ref = e.city, e.portfolio_index, e.reference_portfolio_index
        r, r0 = [annual.loc[city, i, "base", .05] for i in (pid, ref)]
        near(e.discount_rate, .05, city)
        suffix = voll[e.voll_usd_mwh]
        near(e.citywide_truncated_resilience_bcr_vs_p0, r["bcr_voll_" + suffix], city)
        if e.row_type == "p2_dual_use_break_even":
            key = (city, e.solar_climate_scenario)
            check((pid, ref, e.voll_usd_mwh) == (2, 0, 12000), key)
            climate = {"baseline": .65, "observed": {"hongkong": .5693454172468962,
                       "london": .7177856184960532}[city]}[e.solar_climate_scenario]
            near(e.solar_climate_factor, climate, key)
            kwh = r.annual_bluesky_solar_generation_mwh * 1000 * climate / .65
            near(e.annual_solar_generation_mwh * 1000, kwh, key)
            cost = r.annualized_total_cost_usd_m * 1e6
            near(e.annualized_incremental_fixed_cost_usd_per_year, cost, key)
            near(e.baseline_tariff_usd_kwh, cities[city][1], key)
            near(e.expected_annual_avoided_eens_mwh, r.expected_annual_avoided_eens_mwh, key)
            emergency = 12000 * r.expected_annual_avoided_eens_mwh
            ratio = (emergency + kwh * cities[city][1]) / cost
            near(e.break_even_tariff_usd_kwh, (cost - emergency) / kwh, key)
            near(e.break_even_capex_multiplier, ratio, key)
            near(e.citywide_truncated_dual_use_bcr_vs_p0, ratio, key)
        else:
            cohort = e.row_type == "matched_critical_facility_cohort"
            key = (e.row_type, city, e.level, pid, ref, suffix)
            check((cohort or e.row_type == "conditional_event") and e.level in (3, 5)
                  and ref in (0, 2) and pid in (2, 4, 5, 6, 7) and pid > ref, key)
            case, original = [dispatch.loc[city, i, e.level] for i in (pid, ref)]
            f = case.initial_outage_fraction if cohort else 1
            capex = (r.capex_usd_m - r0.capex_usd_m) * 1e6 * f
            fixed = capex * (crf(.05) + .02)
            avoided = (original.eens_72h_mwh - case.eens_72h_mwh) * f
            benefit = avoided * e.voll_usd_mwh
            fuel = (case.diesel_energy_mwh - original.diesel_energy_mwh) * 250 * f
            near(e.reference_eens_72h_mwh, original.eens_72h_mwh * f, key)
            near(e.portfolio_eens_72h_mwh, case.eens_72h_mwh * f, key)
            near(e.incremental_capex_usd, capex, key)
            near(e.annualized_incremental_capex_usd_per_year, capex * crf(.05), key)
            near(e.annualized_incremental_fixed_cost_usd_per_year, fixed, key)
            near(e.avoided_conditional_eens_mwh, avoided, key)
            near(e.single_event_avoided_interruption_value_usd, benefit, key)
            near(e.incremental_event_fuel_cost_usd, fuel, key)
            near(e.conditional_single_event_bcr, benefit / fixed, key)
            near(e.conditional_single_event_capex_only_bcr, benefit / (capex * crf(.05)), key)
            near(e.citywide_truncated_dual_use_bcr_vs_p0, r["bcr_dual_use_voll_" + suffix], key)
            if cohort:
                solar = (r.annual_bluesky_solar_value_usd_m - r0.annual_bluesky_solar_value_usd_m) * 1e6 * f
                near(e.cohort_fraction_of_city_critical_load, f, key)
                near(e.assumed_event_frequency_per_year, 1, key)
                near(e.annual_incremental_clean_solar_value_usd, solar, key)
                near(e.matched_cohort_resilience_only_bcr_one_event_per_year, benefit/(fixed+fuel), key)
                near(e.matched_cohort_dual_use_bcr_one_event_per_year, (benefit+solar)/(fixed+fuel), key)
        check(key not in observed, key)
        observed.add(key)
    return {"annual_rows": len(prices), "conditional_rows": len(observed), "dispatch_rows": len(base)}


def replacement_ledger(data, rate=.05, year=0):
    """USD million per year. Year 0 is the undiscounted single-event convention."""
    from src.run_cuet_minimal_demo import read
    prices = read(data, "v5_exp5_techno_economics_pareto")
    annual = prices.query("price_scenario=='base' and discount_rate==@rate").set_index(
        ["city", "portfolio_index"], verify_integrity=True)
    solar = read(data, "v5_exp5_conditional_incremental_bcr").query(
        "row_type=='p2_dual_use_break_even' and solar_climate_scenario=='observed'")
    factors = solar.set_index("city", verify_integrity=True).solar_climate_factor
    cases = read(data, "v5_exp2_coupled_72h_summary").query("onset_hour==14 and thermal_surge_c==0")
    out = {}
    for city, pid in product(("hongkong", "london"), (1, 2, 6, 7)):
        case = cases.query("city==@city and portfolio_index==@pid").sort_values("level")
        check(list(case.level) == [1, 2, 3, 4, 5], "S22 ladder")
        damage = 1-case.survivable_pv_mw.to_numpy()/case.installed_pv_mw.to_numpy()
        loss = np.trapezoid(damage[::-1], [.001, .002, .01, .02, .1])
        row = annual.loc[city, pid]
        pv_cost = annual.loc[(city, min(pid, 2)), "capex_usd_m"]
        single = pv_cost * crf(rate) / (1+rate)**year
        revenue = row.annual_bluesky_solar_value_usd_m * np.array([1., factors[city]/.65])
        benefit = revenue + row.expected_annual_avoided_eens_mwh * .012
        ledger = {}
        for key, extra in (("none", 0.), ("annual", pv_cost*loss),
                           ("L3", damage[2]*single), ("L5", damage[4]*single)):
            bcr = benefit / (row.annualized_total_cost_usd_m + extra)
            ledger[key] = [float(extra), *bcr.tolist()]
        out[f"{city}_P{pid}"] = ledger
    return out


def verify_replacement(data):
    """Compare with independent USD ledgers, including PV-only replacement in P6/P7."""
    import json
    reference = json.loads((data/"replacement_reference.json").read_text())
    rows = replacement_ledger(data)
    check(reference.keys() == rows.keys(), "S22 Table 8 portfolios")
    for key, cases in reference.items():
        required = {"none", "L5"}
        if key.endswith(("P1", "P2")):
            required.update(["annual", "L3"])
        check(set(cases) == required, "S22 scenarios")
        for name, values in cases.items():
            check(len(values) == 3, "S22 outlay and two BCRs")
            for number, ref in zip(rows[key][name], values):
                near(number, ref, ("S22", key, name))
    return {key: {k: rows[key][k] for k in cases} for key, cases in reference.items()}


if __name__ == "__main__":
    tables = Path(__file__).resolve().parents[1]/"tables"
    counts = verify_economics(tables)
    scenarios = verify_replacement(tables)
    print("Table 8 and S22 PASS |", counts, "|", len(scenarios), "base/observed and L5 pairs")
