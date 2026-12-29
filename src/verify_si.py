"""Offline checks for the numerical inputs of SI Tables S1 through S22."""
import json
from collections import Counter
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, qmc, spearmanr

from src.build_v6_external_validation import check, near, read_json, hotspot_scores
from src.build_v6_literature_baselines_validation import LEGCO_MAP

CITIES = ("hongkong", "london")
CORE = Path(__file__).resolve().parent / "cuet_core"
REQUIRED = {
    "__init__", "energy_security", "v4_tri_port_hk_london", "v5_config",
    "v5_coastal_data", "v5_solver", "v5_coastal_coupled_model",
    "v5_dispatch_economics_sensitivity", "v5_evidence", "v5_macro",
    "v5_network", "v5_network_sensitivity", "v5_corroboration",
}


def verify_core(folder=CORE):
    files = sorted(folder.glob("*.py"))
    check(REQUIRED <= {path.stem for path in files}, "CUET source files")
    for path in files:
        compile(path.read_bytes(), path.name, "exec")
    return len(files)


def csv(data, name):
    return pd.read_csv(data / (name + ".csv"), float_precision="round_trip")


def compare(values, expected, label, tolerance=1e-11):
    a, b = np.asarray(values, dtype=float), np.asarray(expected, dtype=float)
    check(a.shape == b.shape and np.isfinite(a).all()
          and np.allclose(a, b, rtol=0, atol=tolerance), f"{label} expected {b}, got {a}")


def physical(data, registry):
    replay = csv(data, "validation_station_replay")
    grid = csv(data, "grid_exposure")
    with np.load(data / "cell-centroids.npz") as coords:
        for key in ("lon", "lat"):
            compare(grid[key], coords[key], "S1 centroid " + key)
    with np.load(data / "2018_Mangkhut.npz") as wind:
        modeled = wind["v1"].astype(float)

    def metrics(x, y):
        delta = np.asarray(x) - np.asarray(y)
        return [np.corrcoef(x, y)[0, 1], spearmanr(x, y).statistic,
                delta.mean(), np.abs(delta).mean(), np.sqrt((delta**2).mean())]

    tide = metrics(replay.digitized_mcd, replay.gauge_mcd)
    gust = metrics(modeled, grid.mangkhut_sea_1min_peak_ms)
    check((len(replay), len(grid)) == (150, 2861), "S1 coverage")
    compare(tide, [.9974806647583166, .994683366883961, .01280354564755839,
                   .034652802547770714, .04762209962179674], "S1 sea level")
    compare(gust, [.993799361875344, .9940203854260289, .6756590477177563,
                   .6756590477177563, .7275914997974935], "S1 wind")
    compare(tide[-2:], csv(data, "validation_scored").value.iloc[:2], "S1 scored")
    hist = csv(data, "historical_events_10_validation")
    direct = csv(data, "exp1_direct_10events_energy_security")
    cases = hist.merge(direct, left_on="event_id", right_on="case_id", validate="one_to_one")
    ranks = csv(data, "historical_energy_rank_diagnostics")
    check(len(cases) == 10 and len(ranks) == 12, "S2 coverage")
    ref = ranks.set_index(["subset", "metric", "forcing"], verify_integrity=True)
    for name, sample in (("all_ten_mixed_hazards", cases),
                         ("nine_cyclone_forcing_cases", cases[cases.name != "Haikui"])):
        for field in ("max_residual_surge_m", "max_sea_level_m", "h08_mean_sea_1min_ms"):
            for kind, func in (("spearman", spearmanr), ("kendall", kendalltau)):
                row = ref.loc[(name, kind, field), :]
                r, p = func(sample[field], sample.urban_energy_security_direct_idx)
                compare([len(sample), r, p], [row.n, row.value, row.pvalue], "S2 " + field)

    hours = csv(data, "v5_exp2_coupled_72h_factorial_dispatch")
    base = hours.query("portfolio_index==0 and onset_hour==14 and thermal_surge_c==0 and level==3 and hour<24")
    daily = {}
    near(registry.critical_share, .15, "S3 critical fraction")
    for city, target in zip(CITIES, [163898/3.6, 34642.]):
        sub = base[base.city == city]
        check(sorted(sub.hour) == list(range(24)), "S3 hours")
        near(registry[city + "_annual_electricity_gwh"], target, "S3 inventory")
        daily[city] = sub.crit_load_mw.sum()/registry.critical_share
        near(daily[city], round(target*1000/365, 2), "S3 daily MWh")
    return {"S1": {"gauge": tide, "wind": gust}, "S2": len(ranks), "S3": daily}


# Same ordering as MONTE_CARLO_BOUNDS in cuet_core/v5_coastal_coupled_model.py.
BOUNDS = {
    "wind_fragility_median": (46.4, 69.6), "flood_fragility_median": (.18, .42),
    "storm_cloud_transmittance": (.15, .55), "pv_pr_ghi": (.72, .88),
    "bess_rt_eff_inv": (1/.96, 1/.84), "road_flood_depth_thresh": (.2, .4),
    "tau_clear": (36., 108.), "tau_repair": (.7, 1.3), "diim_sector_amp": (.7, 1.3),
    "voll_usd_mwh": (5000., 20000.), "gamma_road": (4., 12.), "overhead_share": (0., 1.),
    "macro_outage_scale": (.05, .20), "macro_tau_struct_h": (36., 120.),
    "macro_tail_logit": (-2., 0.),
}
SAVINGS = [[552., 729.2, 903.8], [481.7, 903.2, 2039.2],
           [117.7, 259.7, 578.8], [682., 1866.4, 4243.8]]
NULL = [
    [29.46500647179205, 1.8276654030847423, .051139033404646934, 5.870442847722677],
    [18.620716232430485, .7071992533025595, .0403985941597792, 3.0822358127688445],
    [9.09170805638366, .13348277524967597, .010964930993702555, .5095257794417208],
    [15.34196000282496, .1590275904330681, .0010028823254534466, .840470703993977],
]


def uncertainty(data, registry):
    draws = csv(data, "v5_exp6_mc_draws")
    near(registry.seed, 20261120, "S4 seed")
    limits = np.array(list(BOUNDS.values()))
    ranks = qmc.LatinHypercube(len(BOUNDS), seed=int(registry.seed)).random(500)
    design = pd.DataFrame(qmc.scale(ranks, *limits.T), columns=list(BOUNDS))
    topology = csv(data, "v5_exp3_operator_topology_k2")
    check(len(draws) == 2000 and sum(topology.scale == "city") == 4, "S4–6 counts")
    savings, nulls = {}, {}
    for i, (city, level) in enumerate((c, lv) for c in CITIES for lv in (3, 5)):
        group = draws[(draws.city == city) & (draws.level == level)].sort_values("draw")
        check(group.draw.tolist() == list(range(500)), "S4 paired draw IDs")
        offset, width = (.08, .17) if city == "hongkong" else (.15, .35)
        for key in BOUNDS:
            target = design[key] if key != "overhead_share" else offset + width*design[key]
            compare(group[key], target, "S4 " + key)
        diff = -np.diff(group[[f"p{pid}_eens_mwh" for pid in range(8)]].to_numpy(), axis=1)
        check(np.isfinite(diff).all() and (diff > 1e-9).all(), "S5 strict ordering")
        label = f"{city}_L{level}"
        quantiles = np.quantile(diff[:, -1], [.025, .5, .975])
        compare(quantiles.round(1), SAVINGS[i], "S5 " + label)
        savings[label] = {"strict": len(group), "quantiles": quantiles.tolist()}
        sub = topology[(topology.city == city) & (topology.level == level)]
        district = sub[sub.scale == "district"]
        check(len(district) == (18 if city == "hongkong" else 33), "S6 districts")
        row = sub[sub.scale == "city"].iloc[0]
        near(row.null_permutations, 1000, "S6 permutations")
        near(row.null_permutation_p_value, 1/1001, "S6 permutation p")
        for field in ("topology_driven_k2_reduction_pct", "null_shuffled_k2_reduction_pct"):
            near(row[field], np.average(district[field], weights=district.night_pop), "S6 " + field)
        stats = [row.topology_driven_k2_reduction_pct, row.null_shuffled_k2_reduction_pct,
                 row.null_k2_reduction_ci95_low_pct, row.null_k2_reduction_ci95_high_pct]
        compare(stats, NULL[i], "S6 " + label)
        nulls[label] = stats
    return {"S4": len(BOUNDS), "S5": savings, "S6": nulls}


def sectors(registry, reference):
    check(len(reference["sectors"]) == 54, "S7 vector lengths")
    for key, value in reference["sectors"].items():
        near(registry[key], value, "S7 " + key)
    out = {"S7": 54}
    for city, tab, gdp in zip(CITIES, ("S8", "S9"), (382e9, 690e9)):
        near(registry[city+"_gdp_output_proxy_usd"], gdp, "S7 GDP")
        codes = [k.split("_")[1] for k in reference["sectors"]
                 if k.startswith(city+"_") and k.endswith("_output_share")]
        w, p, r = [np.array([registry[f"{city}_{code}_{key}"] for code in codes])
                   for key in ("output_share", "power_dependency", "road_dependency")]
        near(w.sum(), 1, "S7 shares")
        w /= w.sum()
        a = np.outer(registry.io_outer_scale*w, registry.io_power_weight*p
                     + registry.io_road_weight*r + registry.io_intercept)
        for i, code in enumerate(codes):
            if code in ("UTL", "TRA", "ICT", "INF"):
                floor = {"UTL": p, "TRA": r}.get(code, registry.io_other_floor)
                a[i] = np.maximum(a[i], registry.io_special_row_floor * floor)
        np.fill_diagonal(a, np.clip(a.diagonal()*registry.io_diagonal_scale,
                                    registry.io_diagonal_min, registry.io_diagonal_max))
        cap = registry.io_column_cap
        near(cap, .72, tab)
        a *= np.minimum(1., cap / a.sum(axis=0))
        a *= min(1., cap / (a*w/w[:, None]).sum(axis=1).max())
        compare(a, reference[city], tab, tolerance=.00005000000001)
        out[tab] = a.tolist()
    return out


def benchmarks(data, reference, spatial, result):
    events = csv(data, "v5_exp0_historical_calibration_loocv")
    archive = reference["archive"]
    check(events[list(archive[0])].to_dict("records") == archive and len(events) == 9
          and events.scored_commensurate.sum() == 4, "S10 archive")
    for row in events.itertuples():
        check(set(json.loads(row.training_event_ids)) == set(events.event_id) - {row.event_id},
              "S10 leave-one-event-out")
    scores = read_json(data/"v6_literature_validation_summary.json")["benchmark_1_hk_mangkhut_gt24h"]
    check(set(reference["t95"]) == set(scores) == set(result["b1_hk_gt24h"]), "S11 models")
    for m, v in scores.items():
        near(v["predicted_t95_h"], reference["t95"][m], "S11 T95 " + m)
        near(v["relative_error"], abs(v["predicted_households"]-13500)/13500, "S11 count " + m)
    x = spatial.query("city_key == 'hongkong'")
    labels = Counter(LEGCO_MAP[r["district"]] for r in read_json(data/"legco_mangkhut_village_durations.json"))
    positives = x.unit_code.isin(labels)
    check(len(x) == 18 and positives.sum() == 6, "S12 pairs")
    power = x.abs_power_loss_d0
    road = 1 + .005*x.road_blockage_d0_pct
    mesh = 1 - .5*x.k2_mesh_density_idx
    far = 1 + x.far_proxy
    variants = [power*mesh*road/far, power*mesh*road, power*mesh/far, power*road/far]
    credits = [hotspot_scores(score, positives)[0]*72 for score in variants]
    compare(credits, [61, 57, 63, 61], "S12 pair credits")
    counts = {}
    for col, expected in zip(("abs_power_loss_d0", "resp_eens_per_cap_kwh", "l3_wind_t95_h_k1"),
                             (2, 50, 51)):
        tests = result["matched_attribution"][col]["lodo"]["by_unit"]
        counts[col] = sum(p < .05 for p in tests.values())
        check(len(tests) == 51 and counts[col] == expected, "S13 omissions")
    return {"S10": len(events), "S11": len(scores), "S12": credits, "S13": counts}


def sites_and_phase(data, reference):
    sites = csv(data, "v4_exp1_pv_hazard_screening_hk_london")
    other = csv(data, "v5_exp1_coastal_pv_physics_siting").query("scale=='candidate_site'")
    codes = ["HK-PC", "HK-HI", "HK-TL", "HK-KL", "HK-NT",
             "LDN-QM", "LDN-KG", "LDN-WG", "LDN-CC", "LDN-OI"]
    key = dict(zip(codes, reference["sites"], strict=True))
    fields = list(reference["sites"][0])
    check(sites[fields].drop_duplicates().to_dict("records") == reference["sites"], "S14 directory")
    for frame in (sites, other):
        check(frame.site_id.nunique() == 10, "S14 count")
        for code, site in key.items():
            locations = frame.loc[frame.site_id == site["site_id"], ["lon", "lat"]].drop_duplicates()
            compare(locations, [[site["lon"], site["lat"]]], "S14 " + code)
    phase = csv(data, "v4_exp3_restorative_phase_diagram_hk_london")
    quake = phase.query("city=='Hong Kong' and chain_kind=='quake_fire' and redundancy=='k=1'").sort_values("level")
    check(quake.level.tolist() == [1, 2, 3, 4, 5] and not quake.calibrated.any(), "S15 reference")
    compare(quake[["absorption_deficit_d0", "response_stalling_idx", "restoration_t95_days"]],
            [[.0004, .0002, 0], [.0416, .0206, 0], [.1165, .0584, .9],
             [.2186, .1117, 5.96], [.3585, .1877, 17.83]], "S15 trajectory")
    ward = csv(data, "v4_exp3_resilience_capacities_decomposition")
    check(ward.unit_code.nunique() == len(ward) == 51, "S15 ward coverage")
    delta = .22*1.01*np.clip(.5+.6*(1-ward.abs_infra_idx), .3, 1.4)
    for axis, factor in (("abs", 45), ("resp", 55)):
        base = ward["cap_"+axis+"_pre"]
        compare(ward["cap_"+axis+"_storm_L3"], np.clip(base+factor*delta, 0, 100).round(2),
                "S15 ward " + axis)
    return {"S14": {code: site["site_id"] for code, site in key.items()}, "S15": len(quake)}


def ledger(data):
    summary = csv(data, "v5_exp2_coupled_72h_summary").query("onset_hour==14 and thermal_surge_c==0")
    hourly = csv(data, "v5_exp2_coupled_72h_factorial_dispatch").query(
        "onset_hour==14 and thermal_surge_c==0 and city=='hongkong' and portfolio_index<3")
    annual = csv(data, "v5_exp5_techno_economics_pareto").query(
        "price_scenario=='base' and discount_rate==.05").set_index(["city", "portfolio_index"])
    ladder = [.001, .002, .01, .02, .1]
    integrals = []
    for pid in range(3):
        group = summary.query("city=='hongkong' and portfolio_index==@pid").sort_values("level")
        cases = hourly[hourly.portfolio_index == pid].groupby("level")
        compare(cases.hour.nunique(), [72]*5, "S16 72h coverage")
        compare(cases.unserved_mw.sum(), group.eens_72h_mwh, "S16 dispatch", tolerance=1e-8)
        weighted = group.initial_outage_fraction*group.eens_72h_mwh
        compare(weighted, group.city_weighted_eens_72h_mwh, "S16 outage weighting")
        integrals.append(float(np.trapezoid(weighted.to_numpy()[::-1], ladder)))
        r = annual.loc["hongkong", pid]
        near(integrals[0]-integrals[-1], r.expected_annual_avoided_eens_mwh, "S17 avoided")
        if pid:
            near(r.bcr_resilience_only_voll_12k, (integrals[0]-integrals[-1])*12000 /
                 (r.annualized_total_cost_usd_m*1e6), "S17 emergency BCR")
    compare(integrals, [.1379741774219182, .13429888715256952, .13396800172282805], "S17 integral")
    damage, shortfall = [], []
    for city in CITIES:
        for pid in (1, 2):
            sub = summary.query("city==@city and portfolio_index==@pid").sort_values("level", ascending=False)
            loss = float(np.trapezoid(1-sub.survivable_pv_mw/sub.installed_pv_mw, ladder))
            damage.append(loss)
            near(annual.loc[(city, pid), "annual_pv_availability"], 1-168*loss/8760, "S18 downtime")
        case = annual.loc[city, 6]
        gap = case.annualized_total_cost_usd_m - case.annual_bluesky_solar_value_usd_m
        near(case.net_annualized_cost_signed_usd_m, gap, "S19 shortfall")
        shortfall.append(gap)
    compare(damage, [.004018682657421193, 2.7342278672182366e-5, .019231369641996388,
                     8.49308578566787e-5], "S18 PV loss")
    compare(shortfall, [65.91588505247667, 50.40376481985098], "S19 P6")
    return {"S16": len(hourly), "S17": integrals, "S18": damage, "S19": shortfall}


def indirect(data):
    v4 = csv(data, "v4_exp2_tri_port_dynamic_response_hk_london").query(
        "hazard=='typhoon_compound'").sort_values(["city", "level"])
    check(list(v4.city) == ["Hong Kong"]*5+["London"]*5, "S20 cities")
    compare(v4.level, list(range(1, 6))*2, "S20 ladder")
    cols = [f"m{i}_indirect_usd_m" for i in range(3)]
    compare(v4[cols], [
        [295.83, 2915.84, 3163.72], [716.30, 3826.93, 4613.12],
        [1977.22, 5217.06, 6926.87], [3039.94, 6483.63, 8597.22],
        [4367.43, 7956.38, 10582.62], [1375.62, 2043.44, 2707.01],
        [2856.98, 4276.02, 5705.65], [4467.12, 6750.32, 9089.11],
        [6846.61, 10429.34, 14147.75], [8435.53, 12962.82, 17725.81]], "S20 losses")
    mc = csv(data, "v5_exp6_mc_draws")
    groups = mc.groupby(["city", "level"])
    check(list(groups.groups) == [(c, l) for c in CITIES for l in (3, 5)], "S20 cases")
    compare(groups.draw.nunique(), [500]*4, "S20 draw IDs")
    compare(groups.coupled_diim_usd_m.count(), [500]*4, "S20 finite draws")
    q = groups.coupled_diim_usd_m.quantile([.025, .5, .975]).to_numpy().reshape(4, 3)
    compare(q, [[409.5551043551885, 784.7179208843313, 1341.1605836505416],
                [706.9305046626154, 1368.8629686199597, 2319.738580517761],
                [1716.0775198709216, 3046.289335882997, 4916.379952294756],
                [2310.591810300195, 4060.80634470356, 6549.409740573991]], "S20 P7")
    return {"v4": v4[cols].values.tolist(), "P7": q.tolist()}


def microgrid(data, registry):
    from src.run_cuet_minimal_demo import forward_dispatch
    v4 = csv(data, "v4_exp6_hourly_72h_microgrid_bess_balance")
    rows = []
    for (city, group), g in v4[(v4.severity == "L5") & v4.city.isin(CITIES)].groupby(["city", "portfolio"]):
        check(city == CITIES[len(rows)//4] and group.startswith(f"G{len(rows)%4}_"), "S21 portfolio")
        compare(sorted(g.hour), np.arange(72), "S21 hours")
        count = int((1-g.unserved_mw/g.crit_load_mw >= .85).sum())
        energy = 100*(1-g.unserved_mw.sum()/g.crit_load_mw.sum())
        # V4 stores 2-decimal hourly MW and separately rounded scenario summaries.
        compare(g.lifeline_continuity_ge85pct_hours_pct, [round(100*count/72, 2)]*72, "S21 continuity")
        compare(g.critical_load_served_pct, [energy]*72, "S21 energy", .007)
        rows.append([count, float(g.critical_load_served_pct.iloc[0]), float(g.grid_mw.sum()),
                     float(g.diesel_mw.sum())])
    compare(rows, [[0, 27.48, 14211.25, 0], [12, 62.24, 14211.25, 10418.08],
                   [38, 85.19, 16279.71, 9471.61], [68, 96.97, 19899.52, 9544.75],
                   [0, 46.59, 18332.34, 0], [15, 71.55, 18332.34, 5271.10],
                   [63, 94.24, 19906.24, 5953.57], [72, 99.87, 22660.59, 4221.57]], "S21 L5")
    audit, _, _ = forward_dispatch(data, registry)
    return {"v4": rows, "v5": audit}


def verify_si(data, spatial, result):
    reference = read_json(data/"si_reference.json")
    registry = csv(data, "v5_parameter_registry").set_index("parameter_name", verify_integrity=True).value
    out = physical(data, registry)
    out.update(uncertainty(data, registry))
    out.update(sectors(registry, reference))
    out.update(benchmarks(data, reference, spatial, result))
    out.update(sites_and_phase(data, reference))
    out.update(ledger(data))
    out["S20"] = indirect(data)
    out["S21"] = microgrid(data, registry)
    from src.verify_economics import verify_replacement
    out["S22"] = verify_replacement(data)
    check(set(out) == {f"S{i}" for i in range(1, 23)}, "SI coverage")
    return out


if __name__ == "__main__":
    from src.run_capsule_validation import run_all
    result = run_all()
    print("SI S1–S22 PASS |", len(result["supplement"]), "tables | Table 8 storm-adjusted BCR PASS")
