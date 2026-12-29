"""Forward CUET calculations from portable forcing, inventory and parameter data.

Only NumPy, pandas and SciPy are required. The input weather, service trajectories
and city load profiles remain scenarios, not forecasts or raw GIS reconstructions.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

TABLES = Path(__file__).resolve().parents[1] / "tables"
CITIES = ("hongkong", "london")
CASES = ["city", "level", "onset_hour", "thermal_surge_c", "portfolio_index"]
# Strict containment of the four roof-site coordinates in the original ward polygons.
ROOFS = {"HK_RTPV_KowloonUrban": "YTM", "HK_RTPV_NewTerritoriesInd": "YL",
         "LDN_RTPV_CityCanary": "LDN31", "LDN_RTPV_OuterResidential": "LDN10"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def match(x, y, label, tol=1e-9):
    if not np.allclose(x, y, rtol=0, atol=tol):
        raise ValueError(f"{label} expected agreement, max difference {np.max(np.abs(np.asarray(x)-y))}")


def read(data, name):
    return pd.read_csv(data / (name + ".csv"), float_precision="round_trip")


def parameters(data):
    return read(data, "v5_parameter_registry").set_index("parameter_name", verify_integrity=True).value


def solar_sites(data, p):
    """Eq. 1. Separate the frozen shear-only inputs from a ward FAR sensitivity."""
    v4 = read(data, "v4_exp1_pv_hazard_screening_hk_london")
    sites = v4.drop_duplicates("site_id").set_index("site_id")
    require(len(sites) == 10 and len(v4) == 60, "ten V4 sites over six views")
    v5 = read(data, "v5_exp1_coastal_pv_physics_siting")
    fields = v5.query("scale=='candidate_site' and hazard_type=='compound'").copy()
    require(len(fields) == 50 and not fields.local_field_missing.any(), "V5 site forcings")
    fields = fields.join(sites[["candidate_area_km2", "est_capacity_mw_dc"]], on="site_id")
    far = read(data, "v5_51districts_morphology_transport_attribution").set_index("unit_code").far_proxy
    floating = fields.site_id.str.contains("_FPV_")
    capacity = fields.candidate_area_km2 * np.where(floating, p.fpv_surface_coverage, p.roof_coverage) * p.module_density
    match(capacity, fields.raw_candidate_mw, "nominal MW")
    match([round(float(x), 2) for x in capacity], fields.est_capacity_mw_dc, "V4 nameplate")
    shear = np.where(floating, 1., (np.maximum(10., fields.roof_height_proxy_m)/10)**p.roof_wind_shear_exponent)
    match(shear, fields.roof_exposure_factor, "roof shear")
    reference = fields.peak_gust_ms / fields.roof_exposure_factor
    shelter = np.array([1. if fpv else 1/(1+far[ROOFS[key]]) for fpv, key in zip(floating, fields.site_id)])

    def fragility(x, median, beta):
        return np.where(x > 0, ndtr(np.log(np.maximum(x, 1e-15)/median)/beta), 0.)

    df, ds = [fragility(depth-p.inverter_plinth, p.flood_median, p.flood_beta)
              for depth in (fields.local_flood_depth_m, fields.local_surge_depth_m)]
    for label, factor in (("frozen", 1.), ("ward_far", shelter)):
        dw = fragility(reference*shear*factor, np.where(floating, p.fpv_wind_median, p.wind_median),
                       np.where(floating, p.fpv_wind_beta, p.wind_beta))
        damage = 1-(1-dw)*(1-df)*(1-ds)
        fields[label+"_mw"] = capacity*(1-damage)
        fields[label+"_class"] = np.select([damage < .15, damage < .35], ["suitable", "harden"], "exclude")
    match(fields.frozen_mw, fields.survivable_pv_mw, "Eq. 1 survival")
    return fields[["site_id", "level", "frozen_mw", "ward_far_mw", "frozen_class", "ward_far_class"]]


def dispatch_inputs(data):
    hourly = read(data, "v5_exp2_coupled_72h_factorial_dispatch").sort_values(CASES+["hour"])
    summary = read(data, "v5_exp2_coupled_72h_summary").sort_values(CASES).reset_index(drop=True)
    require(len(summary) == 240 and not summary.duplicated(CASES).any(), "dispatch cases")
    require(len(hourly) == 72*len(summary) and hourly.dispatch_mode.eq("state_exact").all(), "dispatch rows")
    require(hourly[CASES].reset_index(drop=True).equals(summary.loc[summary.index.repeat(72), CASES].reset_index(drop=True)),
            "dispatch key mismatch")
    require(np.array_equal(hourly.hour, np.tile(np.arange(72), len(summary))), "dispatch hour mismatch")
    return hourly, summary


def forward_dispatch(data, p, inputs=None):
    """Eqs. 2–4. Parallelize across cases and all 73 possible reconnection times."""
    h, s = inputs if inputs is not None else dispatch_inputs(data)
    n = len(s)
    def matrix(key):
        return h[key].to_numpy().reshape(n, 72)

    # Registry profiles include the thermal adjustment. Do not apply it twice.
    loads, solar = [], []
    for row in s.itertuples():
        clock = (row.onset_hour + np.arange(72)) % 24
        def interp(prefix):
            profile = [p[f"{row.city}_{prefix}{i}"] for i in range(24)]
            return np.interp(clock, np.arange(25), profile + profile[:1])
        loads.append(interp(f"total_load_input_temp{int(row.thermal_surge_c)}_hour")*p.critical_share)
        solar.append(row.survivable_pv_mw*interp("event_clear_sky_ghi_hour_")*p.pv_pr*p.storm_cloud)
    load, pv = np.array(loads), np.array(solar)
    match(load, matrix("crit_load_mw"), "Eq. 2 load")
    match(pv, matrix("pv_gen_mw"), "PV supply")
    avail = np.maximum.accumulate(np.clip(matrix("p_grid_feeder_after_k2"), 0., 1.), axis=1)
    weights = np.diff(np.column_stack([np.zeros(n), avail, np.ones(n)]), axis=1)
    match(weights.sum(1), 1., "path mass")
    match(avail, matrix("p_grid"), "feeder availability")
    road = matrix("road_access_idx")
    pid = s.portfolio_index.to_numpy()
    peak = np.array([p.critical_share*max(p[f"{city}_total_load_input_temp0_hour{i}"] for i in range(24))
                     for city in s.city])
    rating = np.where(pid >= 3, peak*p.bess_power_share, 0.)
    cap = rating*np.where(pid >= 5, 8., 4.)
    diesel = np.where(pid >= 6, peak*p.diesel_power_share, 0.)
    match(matrix("bess_capacity_mwh"), cap[:, None], "hourly BESS capacity")
    match(matrix("bess_power_mw"), rating[:, None], "hourly BESS power")
    match(matrix("bess_rt_eff"), p.bess_rt_eff, "hourly round-trip efficiency")
    for col, val in zip(["bess_power_mw", "bess_capacity_mwh", "diesel_power_mw"], [rating, cap, diesel]):
        match(s[col], val, col)
    cap, rating, diesel = [v[:, None] for v in (cap, rating, diesel)]
    fuel_max = diesel*p.diesel_fuel_hours
    fuel = np.broadcast_to(fuel_max, weights.shape).copy()
    stored = np.broadcast_to(cap*p.soc_init, weights.shape).copy()
    eta = np.sqrt(p.bess_rt_eff)
    columns = ["grid_mw", "pv_used_mw", "bess_charge_mw", "bess_discharge_mw", "diesel_mw",
               "unserved_mw", "curtailment_mw", "bess_soc", "prob_served_ge85", "served_frac",
               "bess_soc_before", "diesel_fuel_mwh", "bess_charge_offgrid_mw", "bess_discharge_offgrid_mw"]
    expected = {key: np.empty((n, 72)) for key in columns}
    maxima = np.zeros((n, 5))
    minima = np.ones(n)
    high = np.zeros(n)
    simultaneous = 0
    for t in range(72):
        demand = load[:, t, None]
        generation = pv[:, t, None]
        grid = demand*(np.arange(73) <= t)
        used = np.minimum(generation, demand-grid)
        need = np.maximum(0., demand-grid-used)
        before = stored
        dis = np.minimum(np.minimum(need, rating), np.maximum(0., before-cap*p.soc_min)*eta)
        after = before-dis/eta
        chg = np.minimum(np.minimum(np.maximum(0., generation-used), rating),
                         np.maximum(0., cap*p.soc_max-after)/eta)
        stored = after+chg*eta
        fuel = np.minimum(fuel_max, fuel+diesel*(road[:, t, None] >= p.refuel_gate))
        gen = np.minimum(np.minimum(need-dis, diesel*np.exp(-p.diesel_decay_per_hour*t)), fuel)
        fuel -= gen
        unmet = np.maximum(0., need-dis-gen)
        spill = generation-used-chg
        served = 1-unmet/demand
        soc = np.divide(stored, cap, out=np.zeros_like(stored), where=cap > 0)
        simultaneous += np.count_nonzero((chg > 0) & (dis > 0))
        residuals = [grid+used+dis+gen+unmet-demand, used+chg+spill-generation,
                     (stored-before)-chg*eta+dis/eta, dis, gen]
        maxima = np.maximum(maxima, np.stack([np.abs(v).max(1) for v in residuals], axis=1))
        minima = np.minimum(minima, soc.min(1))
        high = np.maximum(high, soc.max(1))
        previous = np.divide(before, cap, out=np.zeros_like(before), where=cap > 0)
        flows = [grid, used, chg, dis, gen, unmet, spill, soc, served >= .85, served,
                 previous, fuel, chg*(grid == 0.), dis*(grid == 0.)]
        for key, values in zip(columns, flows):
            expected[key][:, t] = (weights*values).sum(axis=1)
    require(simultaneous == 0 and np.max(maxima[:, :3]) < 1e-12, f"path residuals {maxima.max(0)}")
    require(np.all((minima >= p.soc_min-1e-12) | (pid < 3)) and np.all(high <= p.soc_max+1e-12), "SOC bounds")
    require(np.all(maxima[:, 3] <= rating.ravel()) and np.all(maxima[:, 4] <= diesel.ravel()), "path power limit")
    for key in columns:
        match(expected[key], matrix(key), "path expectation "+key)
    match(100*expected["prob_served_ge85"].mean(1), s.lifeline_ge85_pct_hours, "continuity")
    match(100*(1-expected["unserved_mw"].sum(1)/load.sum(1)), s.critical_continuity_pct, "served energy")
    mean_both = (expected["bess_charge_mw"] > 0) & (expected["bess_discharge_mw"] > 0)
    require(np.count_nonzero(mean_both) == 264, "S21 expected overlap")
    diagnostics = s[CASES].copy()
    diagnostics[["max_path_discharge", "max_path_diesel"]] = maxima[:, 3:]
    diagnostics["min_soc"], diagnostics["max_soc"] = minima, high
    return {"cases": n, "paths_per_case": 73, "path_overlaps": int(simultaneous),
            "mean_overlaps": int(mean_both.sum()), "power_mw": float(maxima[:, 0].max()),
            "pv_mw": float(maxima[:, 1].max()), "soc_mwh": float(maxima[:, 2].max())}, diagnostics, expected


def economic_matrix(p, city, scale):
    """Rebuild A including floors and both caps before converting to A*."""
    codes = [k.split("_")[1] for k in p.index if k.startswith(city+"_") and k.endswith("_output_share")]
    w, power, road = [np.array([p[f"{city}_{k}_{field}"] for k in codes])
                      for field in ("output_share", "power_dependency", "road_dependency")]
    require(len(w) == 9, "sector vector length")
    w /= w.sum()
    a = np.outer(scale*w, p.io_power_weight*power+p.io_road_weight*road+p.io_intercept)
    for i, code in enumerate(codes):
        if code in ("UTL", "TRA", "ICT", "INF"):
            floor = {"UTL": power, "TRA": road}.get(code, p.io_other_floor)
            a[i] = np.maximum(a[i], p.io_special_row_floor*floor)
    np.fill_diagonal(a, np.clip(a.diagonal()*p.io_diagonal_scale, p.io_diagonal_min, p.io_diagonal_max))
    a *= np.minimum(1., p.io_column_cap/a.sum(0))
    a *= min(1., p.io_column_cap/(a*w/w[:, None]).sum(1).max())
    y = p[city+"_gdp_output_proxy_usd"]/8760*w
    return a, (a*y)/y[:, None], y, power, road


def loss(shock, link, output, k):
    q = np.zeros(9)
    total = 0.
    for force in shock:
        q = np.clip(q + k*(link@q+force-q), 0., 1.)
        total += output@q
    return total/1e6


def diim(data, p, summary, expected, scales=(.28,)):
    """Eq. 5 with fixed city service paths for nested shock contrasts."""
    trajectories = read(data, "v5_exp3_hourly_recovery_trajectories").query("mode=='coupled'")
    records = read(data, "v5_exp3_coupled_clearance_topology_restoration")
    reference = json.loads((data/"si_reference.json").read_text())
    rows = []
    for city in CITIES:
        for scale in scales:
            a, link, y, power, road = economic_matrix(p, city, scale)
            if scale == p.io_outer_scale:
                match(a, reference[city], "S8/S9 at four decimals", .00005000000001)
            for level in (3, 5):
                paths = trajectories.query("city==@city and level==@level").sort_values("hour")
                require(np.array_equal(paths.hour, np.arange(2880)), "120-day forcing")
                for pid in (0, 7):
                    case = summary.query("city==@city and level==@level and onset_hour==14 and thermal_surge_c==0 and portfolio_index==@pid")
                    f = paths.p_grid_city_cohort.to_numpy().copy()
                    f[:72] += case.initial_outage_fraction.item()*p.critical_share*(
                        expected["served_frac"][case.index.item()]-paths.p_grid_feeder.to_numpy()[:72])
                    grid = np.outer(1-f, power)
                    joint = grid + np.outer(1-paths.road_access_idx.to_numpy(), road)
                    def shock(x):
                        return np.clip(np.clip(x, 0, 1)*p.diim_amp, 0, 1)
                    m0 = loss(shock(grid), np.zeros_like(link), y, p.diim_k_per_h)
                    m1 = loss(shock(grid), link, y, p.diim_k_per_h)
                    m2 = loss(shock(joint), link, y, p.diim_k_per_h)
                    if scale == p.io_outer_scale:
                        frozen = records.query("city==@city and level==@level and portfolio_index==@pid")
                        match(m2, frozen.diim_loss_usd_m.item(), "V5 coupled DIIM USD million", 1e-8)
                    rows.append(dict(city=city, level=level, pid=pid, scale=scale,
                                     M0=m0, M1=m1, M2=m2, grid=m1-m0, joint=m2-m1,
                                     hidden_pct=100*(m2-m0)/m2, amplification=m2/m0))
    return rows


def restoration_curve(hours, fit, beta=.7, surge=4., gating="dynamic"):
    """Eq. 6. Change road access separately from the 24 h crew ramp."""
    require(gating in ("dynamic", "open", "static"), "road variant")
    u = np.arange(0., hours[-1]+.25, .25)
    block = fit.pred_road_block
    access = {"dynamic": 1-block*np.exp(-u/24), "open": 1., "static": 1-block}[gating]
    crew = (1./fit.pred_tau_struct_h)*np.where(u <= 24, u/24, 1+(surge-1)*(1-np.exp(-(u-24)/24)))
    integrated = np.cumsum(crew*access)*.25
    fast = np.exp(-(hours/fit.pred_fast_tau_h)**beta)
    slow = np.exp(-np.interp(hours, u, integrated))
    return np.clip(1-((1-fit.pred_tail_fraction)*fast+fit.pred_tail_fraction*slow), 0., 1.)


def restoration(data, **variant):
    # Match the benchmark builder's default CSV parser for the LOOCV fit.
    history = pd.read_csv(data/"v5_exp0_historical_calibration_loocv.csv")
    fit = history.set_index("event_id").loc["LDN_EuniceFranklin2022"]
    observations = json.loads((data/"ukpn_aggregates.json").read_text())
    hours = np.arange(501.)
    raw = restoration_curve(hours, fit, **variant)
    results = {}
    for name, t0 in (("greater_london_full", 0), ("long_tail_gt24h_all_ukpn", 24)):
        t, y = np.asarray(observations[name]["hour_fraction_pairs"]).T
        curve = raw if not t0 else np.clip((raw-raw[t0])/(1-raw[t0]), 0., 1.)
        hits = np.flatnonzero(curve >= .95)
        results[name] = {"rmse": float(np.sqrt(np.mean((np.interp(t, hours, curve)-y)**2))),
                         "t95": int(hits[0]) if len(hits) else None}
    if not variant:
        frozen = json.loads((data/"v6_literature_validation_summary.json").read_text())
        for name, values in results.items():
            ref = frozen["benchmark_3_london_ukpn_iis"][name]["models"]["ours_coupled"]
            match(values["rmse"], ref["restoration_curve_rmse_1h"], "Eunice RMSE", 1e-12)
            match(values["t95"], ref["predicted_t95_h"], "Eunice T95")
    return results


def run(data=TABLES):
    p = parameters(data)
    sites = solar_sites(data, p)
    inputs = dispatch_inputs(data)
    audit, _, expected = forward_dispatch(data, p, inputs)
    return {"screening": sites.to_dict("records"), "dispatch": audit,
            "diim_usd_m": diim(data, p, inputs[1], expected), "eunice": restoration(data)}


if __name__ == "__main__":
    result = run()
    print("Eq. 1 PASS | 10 sites × 5 levels | frozen wind shear and separate ward FAR sensitivity")
    for site in result["screening"]:
        if site["level"] == 5:
            print(site["site_id"], "L5 MW", site["frozen_mw"], "ward FAR MW", site["ward_far_mw"])
    print("Eqs. 2–4 PASS |", result["dispatch"])
    print("Eq. 5 PASS | S8 and S9 | 2,880 hours | USD million")
    for row in result["diim_usd_m"]:
        print(row["city"], "L", row["level"], "P", row["pid"], row["M0"], row["M1"], row["M2"])
    print("Eq. 6 PASS |", result["eunice"])
    print("CUET forward demo PASS")
