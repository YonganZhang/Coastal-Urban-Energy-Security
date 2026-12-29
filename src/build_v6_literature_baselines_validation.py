"""Analytic comparators and UKPN aggregate builders. D1-D3 use frozen scores."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm, spearmanr
from shapely.geometry import Point, shape

if __package__:
    from .build_v6_external_validation import (
        FROZEN, HK, UK, TABLES, check, hotspot_scores, near, read_json, restoration_errors, t95,
    )
else:
    from build_v6_external_validation import (
        FROZEN, HK, UK, TABLES, check, hotspot_scores, near, read_json, restoration_errors, t95,
    )

TAIL_ROAD_SLOPE = 2.0
ROAD_CLEARANCE_TAU_H = 24.0
CREW_SURGE_MULTIPLIER = 4.0
FAST_TIER_WEIBULL_K = 0.7

MODELS = [
    "ours_coupled", "L1_hazus", "L2_panteli", "L3_ouyang",
    "L4_xu2025", "L5_nateghi_ml", "L6_ma_microgrid", "L7_reed_exp",
]

LEGCO_MAP = {
    "North District, NT": "NTH", "North District, NT (Islands)": "NTH",
    "Tai Po": "TP", "Yuen Long": "YL", "Tuen Mun": "TM", "Sai Kung": "SK", "Kowloon Peak": "ST",
}

def literature_duration_curve(hours, model_key, tau_struct, tail, road_block, fast_tau):
    h = np.asarray(hours, dtype=float)
    road_free_tail = float(expit(logit(tail) - TAIL_ROAD_SLOPE * road_block))
    if model_key == "ours_coupled":
        dt = 0.25
        u = np.arange(0.0, float(h[-1]) + dt, dt)
        a_road = 1.0 - road_block * np.exp(-u / ROAD_CLEARANCE_TAU_H)
        h_crew = np.where(
            u <= ROAD_CLEARANCE_TAU_H,
            (1.0 / tau_struct) * (u / ROAD_CLEARANCE_TAU_H),
            (1.0 / tau_struct) * (1.0 + (CREW_SURGE_MULTIPLIER - 1.0) * (1.0 - np.exp(-(u - ROAD_CLEARANCE_TAU_H) / ROAD_CLEARANCE_TAU_H))),
        )
        cum = np.cumsum(h_crew * a_road) * dt
        cum[0] = 0.0
        unrest = (1.0 - tail) * np.exp(-np.power(h / fast_tau, FAST_TIER_WEIBULL_K)) + tail * np.exp(-np.interp(h, u, cum))
        return np.clip(1.0 - unrest, 0.0, 1.0)
    if model_key == "L1_hazus":
        base = float(norm.cdf(-2.0))
        return np.clip((norm.cdf((h - 24.0) / 12.0) - base) / (1.0 - base), 0.0, 1.0)
    if model_key == "L2_panteli":
        tau_m = (1.0 - road_free_tail) * fast_tau + road_free_tail * tau_struct
        return np.where(h < 2.0, 0.0, -np.expm1(-np.maximum(h - 2.0, 0.0) / tau_m))
    if model_key == "L3_ouyang":
        tt = float(np.clip(road_free_tail * (1.0 + 0.5 * road_block), 0.0, 0.99))
        return np.clip(1.0 - ((1.0 - tt) * np.exp(-h / fast_tau) + tt * np.exp(-h / tau_struct)), 0.0, 1.0)
    if model_key == "L4_xu2025":
        return np.clip(1.0 - ((1.0 - road_free_tail) * np.exp(-h / fast_tau) + road_free_tail * np.exp(-h / tau_struct)), 0.0, 1.0)
    if model_key == "L5_nateghi_ml":
        tau_m = (1.0 - road_free_tail) * fast_tau + road_free_tail * tau_struct
        med = max(0.5 * tau_m, 1.0)
        return np.clip(np.where(h <= 0.0, 0.0, norm.cdf((np.log(np.maximum(h, 1e-9)) - np.log(med)) / 1.1)), 0.0, 1.0)
    if model_key == "L6_ma_microgrid":
        return np.clip(1.0 - (0.85 * (1.0 - road_free_tail) * np.exp(-h / fast_tau) + road_free_tail * np.exp(-h / tau_struct)), 0.0, 1.0)
    if model_key == "L7_reed_exp":
        tau_m = (1.0 - road_free_tail) * fast_tau + road_free_tail * tau_struct
        return np.clip(-np.expm1(-h / tau_m), 0.0, 1.0)
    raise ValueError(model_key)


def conditional_curve(hours, cdf, min_h):
    if min_h <= 0:
        return cdf
    r0 = float(np.interp(min_h, hours, cdf))
    return np.clip(np.where(hours < min_h, 0.0, (cdf - r0) / max(1.0 - r0, 1e-12)), 0.0, 1.0)


def spatial_scores(df):
    pop = np.maximum(df["night_pop"].to_numpy(dtype=float), 1.0)
    return {
        "ours_coupled": (df["abs_power_loss_d0"].to_numpy(float) / (1.0 + df["far_proxy"].to_numpy(float)))
        * (1.0 - 0.5 * df["k2_mesh_density_idx"].to_numpy(float))
        * (1.0 + 0.5 * df["road_blockage_d0_pct"].to_numpy(float) / 100.0),
        "L1_hazus": (df["mean_l3_gust_ms"].to_numpy(float) ** 2) * (1.0 + df["mean_l3_water_depth_m"].to_numpy(float)),
        "L2_panteli": df["abs_power_loss_d0"].to_numpy(float) * (1.0 - 0.15 * df["k2_mesh_density_idx"].to_numpy(float)),
        "L3_ouyang": (1.0 - df["k2_mesh_density_idx"].to_numpy(float)) * df["abs_power_loss_d0"].to_numpy(float)
        + 0.25 * (1.0 - df["primary_route_access_d0"].to_numpy(float)),
        "L4_xu2025": (df["l3_wind_eens_mwh_k2"].to_numpy(float) / pop) * (1.0 + df["l3_compound_pv_damage_fraction"].to_numpy(float)),
        "L5_nateghi_ml": ((df["mean_l3_gust_ms"].to_numpy(float) / 25.0) ** 3)
        * (1.0 + df["mean_l3_pluvial_flood_m"].to_numpy(float)) / (1.0 + df["pop_density_k_per_km2"].to_numpy(float) / 10.0),
        "L6_ma_microgrid": df["abs_power_loss_d0"].to_numpy(float)
        * (1.0 - 0.3 * df["survivable_mw_per_100mw_installed"].to_numpy(float) / 100.0),
        "L7_reed_exp": ((df["mean_l3_gust_ms"].to_numpy(float) / 30.0) ** 2) + df["mean_l3_water_depth_m"].to_numpy(float),
    }


def filter_greater_london_ukpn(
    iis_records: list[dict[str, Any]], london_admin_geojson,
) -> tuple[list[dict[str, Any]], Counter[str], Counter[str]]:
    """Spatially filter UKPN IIS (LPN+EPN+SPN) inside Greater London, excluding reinteruption_stage=='Y'."""
    geo = json.loads(london_admin_geojson.read_text())
    polys = [(feat["properties"]["code"], shape(feat["geometry"])) for feat in geo["features"]]

    gl_records: list[dict[str, Any]] = []
    borough_stages: Counter[str] = Counter()
    borough_customers: Counter[str] = Counter()

    for rec in iis_records:
        if str(rec.get("reinteruption_stage") or "").strip().upper() == "Y":
            continue
        coords = rec.get("spatial_coordinates")
        if not isinstance(coords, dict) or coords.get("lon") is None or coords.get("lat") is None:
            continue
        pt = Point(float(coords["lon"]), float(coords["lat"]))
        for code, poly in polys:
            if poly.contains(pt):
                gl_records.append(rec)
                borough_stages[code] += 1
                cust = rec.get("customers_restored")
                if cust is not None:
                    borough_customers[code] += int(cust)
                break
    return gl_records, borough_stages, borough_customers


def build_ukpn_hourly_cdf(
    records: list[dict[str, Any]],
    *,
    exclude_reinterruption: bool = True,
    min_duration_h: float = 0.0,
    max_hour: int = 168,
) -> dict[str, Any]:
    """Build 1-hour resolution customer-weighted empirical CDF and measured T95."""
    durations_h: list[float] = []
    weights: list[float] = []
    for rec in records:
        if exclude_reinterruption and str(rec.get("reinteruption_stage") or "").strip().upper() == "Y":
            continue
        start_s = rec.get("start_date_time")
        end_s = rec.get("end_date_time")
        cust = rec.get("customers_restored")
        if not start_s or not end_s or cust is None:
            continue
        try:
            t0 = datetime.fromisoformat(str(start_s).replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(str(end_s).replace("Z", "+00:00"))
            dt_h = (t1 - t0).total_seconds() / 3600.0
            w = float(cust)
        except (ValueError, TypeError):
            continue
        if dt_h < min_duration_h or w <= 0:
            continue
        durations_h.append(dt_h)
        weights.append(w)

    if not durations_h:
        return {"n_records": 0, "total_customers": 0.0, "hour_fraction_pairs": [], "measured_t95_h": None}

    d_arr = np.asarray(durations_h, dtype=float)
    w_arr = np.asarray(weights, dtype=float)
    total_w = float(w_arr.sum())
    order = np.argsort(d_arr)
    d_sorted = d_arr[order]
    cdf_sorted = np.cumsum(w_arr[order]) / total_w

    t95_idx = int(np.searchsorted(cdf_sorted, 0.95, side="left"))
    measured_t95 = float(d_sorted[min(t95_idx, len(d_sorted) - 1)])

    start_h = max(1, int(np.ceil(min_duration_h)))
    pairs = [[float(h), float(w_arr[d_arr <= h].sum() / total_w)] for h in range(start_h, max_hour + 1)]
    return {
        "n_records": len(durations_h),
        "total_customers": total_w,
        "hour_fraction_pairs": pairs,
        "measured_t95_h": measured_t95,
    }


ALL_MODELS = MODELS + ["D1_xgb", "D2_ft_transformer", "D3_gat_transformer"]


def verify_benchmarks(data, spatial):
    summary = read_json(data / "v6_literature_validation_summary.json")
    frozen = pd.read_csv(data / "v6_literature_validation_benchmark.csv",
                         float_precision="round_trip")
    rows = frozen.set_index(["event", "model", "metric"], verify_integrity=True)
    check(len(rows) == 132 and set(summary["models"]) == set(ALL_MODELS), "Table 3 coverage")
    history = pd.read_csv(data / FROZEN["historical"]).set_index("event_id")
    ukpn = read_json(data / "ukpn_aggregates.json")
    days = Counter()
    for village in read_json(data / "legco_mangkhut_village_durations.json"):
        days[LEGCO_MAP[village["district"]]] += int(village["reported_days"])
    hk = spatial.query("city_key == 'hongkong'")
    ld = spatial.query("city_key == 'london'")
    observed_days = hk.unit_code.map(days).to_numpy()
    rates = ld.unit_code.map(Counter(ukpn["customers"])).to_numpy() / np.maximum(ld.night_pop, 1)
    views = [
        ("benchmark_2a_hk_legco_villages", HK + "_LegCo", "legco_outage_",
         spatial_scores(hk), observed_days, observed_days > 0),
        ("benchmark_2b_london_ukpn_boroughs", "LDN_Eunice2022_UKPN_Spatial",
         "ukpn_borough_outage_", spatial_scores(ld), rates, rates >= np.percentile(rates, 75)),
    ]
    hours = np.arange(501.0)

    def curve(event, model):
        fit = history.loc[event]
        return literature_duration_curve(hours, model, fit.pred_tau_struct_h,
                                         fit.pred_tail_fraction, fit.pred_road_block,
                                         fit.pred_fast_tau_h)

    def compare(event, model, metric, value, n, obs=None, pred=None):
        key = (event, model, metric)
        row = rows.loc[key]
        check(row.n == n and row.status == "scored_literature_benchmark", key)
        near(row.value, value, key)
        if obs is not None:
            near(row.observed, obs, key)
            near(row.predicted, pred, key)

    counts, auc = {}, {}
    for m in ALL_MODELS:
        b = summary["benchmark_1_hk_mangkhut_gt24h"][m]
        obs, pred = b["observed_households"], b["predicted_households"]
        near(obs, 13500, HK)
        if m in MODELS:
            c = curve(HK, m)
            near(pred, history.loc[HK].loocv_pred_same_metric * (1 - c[24]), m)
            near(b["predicted_t95_h"], t95(hours, c), m)
        for metric, expected in (("absolute_error", abs(pred-obs)),
                                 ("relative_error", abs(pred-obs)/obs)):
            near(b[metric], expected, m)
            compare(HK, m, "off_gt_24h_count_" + metric, expected, 1, obs, pred)
        counts[m] = {"predicted": pred, "rel_err_pct": b["relative_error"] * 100}
        for name, event, prefix, scores, values, labels in views:
            stats = summary[name]["models"][m]
            keys = ("roc_auc", "recall_top_20pct", "spearman_rho")
            if m in MODELS:
                a, hit, _ = hotspot_scores(scores[m], labels)
                rho = spearmanr(scores[m], values).statistic
                for key, result in zip(keys, (a, hit, rho)):
                    near(stats[key], result, (event, m, key))
            for key in keys:
                compare(event, m, prefix + key, stats[key], len(values))
        auc[m] = summary[views[0][0]]["models"][m]["roc_auc"]
        for key, start, n in (("greater_london_full", 0, 72), ("long_tail_gt24h_all_ukpn", 24, 145)):
            event = "LDN_Eunice2022_" + key
            sub = summary["benchmark_3_london_ukpn_iis"][key]
            reference = ukpn[key]
            for field in ("measured_t95_h", "n_records", "total_customers"):
                near(sub[field], reference[field], (key, field))
            result = sub["models"][m]
            rmse, pred = result["restoration_curve_rmse_1h"], result["predicted_t95_h"]
            obs = sub["measured_t95_h"]
            if m in MODELS:
                c = conditional_curve(hours, curve(UK, m), start)
                error, _, modeled = restoration_errors(hours, c, reference)
                near(rmse, error, (key, m))
                near(pred, modeled, (key, m))
            near(result["t95_absolute_error_h"], abs(obs-pred), (key, m))
            compare(event, m, "restoration_curve_rmse_1h", rmse, n)
            compare(event, m, "t95_absolute_error", abs(obs-pred), sub["n_records"], obs, pred)
    return {"models": len(counts), "benchmark_rows": len(rows), "b1_hk_gt24h": counts,
            "b2a_hk_legco_auc": auc}


def build_benchmark():
    """Return validated rows and summary in the original two-object format."""
    import csv
    spatial = pd.read_csv(TABLES / FROZEN["spatial"], float_precision="round_trip")
    verify_benchmarks(TABLES, spatial)
    with (TABLES / "v6_literature_validation_benchmark.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return rows, json.loads((TABLES / "v6_literature_validation_summary.json").read_text())


if __name__ == "__main__":
    rows, summary = build_benchmark()
    print(f"Table 3 PASS | {len(summary['models'])} models | {len(rows)} rows")
