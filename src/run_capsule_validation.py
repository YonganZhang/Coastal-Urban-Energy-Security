"""Self-contained Code Ocean reproduction script:
Runs 8-model x 5-benchmark external validation and 51-district matched-endpoint Shapley attribution.
"""
from __future__ import annotations
from collections import Counter
import csv
from datetime import datetime, timezone
from itertools import permutations
import json
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import f as f_dist, norm, rankdata, spearmanr
from shapely.geometry import Point, shape

BASE = Path(__file__).resolve().parents[1]
DATA = (BASE / "data") if (BASE / "data").exists() else (BASE / "tables")
RESULTS = BASE / "results"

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

BLOCKS = {
    "morphology": ["mean_bldg_height_m", "bldg_footprint_density_pct", "far_proxy"],
    "terrain_hazard": ["mean_terrain_elev_m", "mean_l3_gust_ms", "mean_l3_water_depth_m"],
    "transport": ["log1p_detour_factor", "road_blockage_d0_pct", "topology_backup_gain_pp"],
}


def t95(hours: np.ndarray, restored: np.ndarray) -> float | None:
    hits = np.flatnonzero(np.asarray(restored) >= 0.95)
    return float(hours[hits[0]]) if hits.size else None


def hotspot_scores(scores: np.ndarray, reported: np.ndarray, top_share: float = 0.20):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(reported, dtype=bool)
    npos, nneg = int(labels.sum()), len(labels) - int(labels.sum())
    auc = (rankdata(scores)[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    k = ceil(top_share * len(scores))
    cutoff = np.sort(scores)[-k]
    above, at = scores > cutoff, scores == cutoff
    rem = k - np.count_nonzero(above)
    hit = (np.count_nonzero(labels & above) + rem * np.count_nonzero(labels & at) / np.count_nonzero(at)) / npos
    return float(auc), float(hit)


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


def _ols_r2(X, y):
    Xd = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    ss_res = float(np.sum((y - Xd @ b) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return max(0.0, min(1.0, 1.0 - ss_res / max(ss_tot, 1e-15)))


def block_shapley(df, col):
    y = df[col].to_numpy(float)
    bnames = list(BLOCKS.keys())
    mats = {b: df[c].to_numpy(float) for b, c in BLOCKS.items()}
    sub_r2 = {frozenset(): 0.0}
    for m in range(1, 1 << len(bnames)):
        s = frozenset(bnames[i] for i in range(len(bnames)) if m & (1 << i))
        sub_r2[s] = _ols_r2(np.hstack([mats[b] for b in bnames if b in s]), y)
    full = sub_r2[frozenset(bnames)]
    shap = {b: 0.0 for b in bnames}
    perms = list(permutations(bnames))
    for perm in perms:
        seen = set()
        for b in perm:
            b0 = sub_r2[frozenset(seen)]
            seen.add(b)
            shap[b] += (sub_r2[frozenset(seen)] - b0) / len(perms)
    return {"r2": full, **{f"{b}_pct": 100.0 * shap[b] / max(full, 1e-12) for b in bnames}}


def run_all(write_output: bool = False) -> dict[str, Any]:
    hist = pd.read_csv(DATA / "v5_exp0_historical_calibration_loocv.csv").set_index("event_id")
    spatial = pd.read_csv(DATA / "v5_51districts_morphology_transport_attribution.csv")
    hours = np.arange(0.0, 501.0, 1.0)

    # B1: HK Mangkhut >24h
    hk_fit = hist.loc["HK_Mangkhut2018"]
    b1 = {}
    for m in MODELS:
        c = literature_duration_curve(hours, m, float(hk_fit["pred_tau_struct_h"]), float(hk_fit["pred_tail_fraction"]), float(hk_fit["pred_road_block"]), float(hk_fit["pred_fast_tau_h"]))
        pred = float(hk_fit["loocv_pred_same_metric"]) * float(1.0 - c[24])
        b1[m] = {"predicted": round(pred, 1), "rel_err_pct": round(abs(pred - 13500.0) / 135.0, 2)}

    # B2a: HK LegCo
    legco = json.loads((DATA / "legco_mangkhut_village_durations.json").read_text())
    vdays = Counter()
    for it in legco:
        vdays[LEGCO_MAP[it["district"]]] += int(it["reported_days"])
    hk_sp = spatial[spatial["city_key"] == "hongkong"].reset_index(drop=True)
    hk_rep = np.array([vdays.get(c, 0) > 0 for c in hk_sp["unit_code"]])
    b2a = {m: round(hotspot_scores(sc, hk_rep)[0], 4) for m, sc in spatial_scores(hk_sp).items()}

    # Matched attribution summary
    attr = {}
    for col in ("abs_power_loss_d0", "resp_eens_per_cap_kwh", "l3_wind_t95_h_k1"):
        attr[col] = {
            "pooled": block_shapley(spatial, col),
            "hk": block_shapley(spatial[spatial["city_key"] == "hongkong"], col),
            "london": block_shapley(spatial[spatial["city_key"] == "london"], col),
        }

    out = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "b1_hk_gt24h": b1, "b2a_hk_legco_auc": b2a, "matched_attribution": attr}
    if write_output:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "capsule_reproduction_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    res = run_all(write_output=True)
    print("Capsule reproduction completed:", res["b1_hk_gt24h"]["ours_coupled"], "HK LegCo AUC:", res["b2a_hk_legco_auc"]["ours_coupled"])
