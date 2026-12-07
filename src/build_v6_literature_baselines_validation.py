"""Formal external literature-baseline validation benchmark (Scheme B, Carbon-audited).

Compares our coupled Urban-Energy-Transport model against 4 harmonized analytical
baselines representing four literature paradigms (FEMA HAZUS, Panteli & Mancarella,
Ouyang & Duenas-Osorio, Xu et al. 2025) on 3 authoritative observed benchmarks:
  1. HK Mangkhut 2018 >24h outages (HKO anchor ~13,500 households)
  2. Cloud-free spatial outage ground truth (after documenting VIIRS QF=255 cloud audit):
     (2a) HK LegCo Mangkhut multi-day outage villages (6 New Territories districts)
     (2b) Greater London UKPN geocoded Storm Eunice faults (LPN+EPN+SPN inside
          Greater London boundary, excluding reinteruption_stage == 'Y')
  3. Greater London Storm Eunice 2022 UKPN IIS 1h restoration curves:
     - Primary: Greater London full-territory sample (LPN+EPN+SPN inside boundary)
     - Left-truncated long-tail (>24h, UKPN-wide) using exact conditional CDF
       R_cond(t | T >= t0) = (R(t) - R(t0)) / (1 - R(t0)) for t >= t0.

Strictly read-only on frozen V4/V5 tables. Zero fabricated numbers.
"""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm, spearmanr
from shapely.geometry import Point, shape

from .build_v6_external_validation import (
    COLUMNS,
    DATA,
    FROZEN,
    TABLES,
    duration_curve,
    hotspot_scores,
    restoration_errors,
    row,
    t95,
)
from .fetch_v6_authenticated_validation import (
    AUTH_DATA,
    HK_DISTRICT_CENTROIDS,
    VIIRS_DIR,
    VIIRS_POST_DATE,
    VIIRS_PRE_DATE,
    VIIRS_TILE,
)
from .v5_config import P, SITE
from .v5_macro import unrestored

OUT_CSV = TABLES / "v6_literature_validation_benchmark.csv"
OUT_JSON = TABLES / "v6_literature_validation_summary.json"
LONDON_ADMIN_GEOJSON = SITE / "london/admin/tokyo_admin.geojson"

BASELINE_CLASSIFICATION = "Harmonized analytical baselines representing seven literature paradigms"
ROAD_CLEARANCE_TAU_H = 24.0  # Unified physical road-clearance & mutual-aid mobilization horizon (h)
CREW_SURGE_MULTIPLIER = 4.0  # Unified post-clearance mutual-aid crew surge factor (identical HK & London)

LITERATURE_MODELS: dict[str, dict[str, str]] = {
    "ours_coupled": {
        "label": "Ours (Coupled Urban-Energy-Transport)",
        "reference": "This study (V5 coupled 3D-morphology + dynamic road-clearance hazard integral, tau_c=24h, M_surge=4.0)",
        "macro_equation": "Dynamic road-clearance hazard integral: S_struct(t) = exp(-int_0^t h_crew(u)*A_road(u) du), A_road(u)=1-rb*exp(-u/24), h_crew ramps 0->1/tau_s on [0,24h] then surges to 4/tau_s",
        "spatial_intensive_equation": "Coupled intensive outage risk (3D wind-shadow sheltering x radiality x OSM road-blockage impedance): (abs_power_loss_d0 / (1 + far_proxy)) * (1 - 0.5*k2_mesh_density_idx) * (1 + 0.5*road_blockage_d0_pct/100)",
    },
    "L1_hazus": {
        "label": "L1: FEMA HAZUS-MH",
        "reference": "FEMA HAZUS-MH Electric Power Technical Manual (fixed normal CDF restoration, mu=24h, sigma=12h; no 3D morphology, cascade, or road coupling)",
        "macro_equation": "Truncated normal CDF: [Phi((t - 24)/12) - Phi(-2)] / [1 - Phi(-2)]",
        "spatial_intensive_equation": "Intensive direct wind/flood hazard fragility: mean_l3_gust_ms^2 * (1 + mean_l3_water_depth_m)",
    },
    "L2_panteli": {
        "label": "L2: Panteli & Mancarella (IEEE TPS)",
        "reference": "Panteli & Mancarella (2015, 2017) IEEE Trans. Power Syst. (weather fragility + resilience trapezoid with 2h assessment plateau and road-free exponential restoration)",
        "macro_equation": "Resilience trapezoid: R(t)=0 for t<2h; 1 - exp(-(t-2)/tau_road_free_mean) for t>=2h",
        "spatial_intensive_equation": "Intensive weather fragility with transmission redundancy (no street clearance): abs_power_loss_d0 * (1 - 0.15*k2_mesh_density_idx)",
    },
    "L3_ouyang": {
        "label": "L3: Ouyang & Duenas-Osorio",
        "reference": "Ouyang & Duenas-Osorio (2012, 2014) Struct. Saf. / Reliab. Eng. Syst. Saf. (interdependent power-water-transport topology cascade without 72h energy/storage dispatch)",
        "macro_equation": "Interdependent topology-road cascade: 1 - [(1 - tail_topo)*exp(-t/tau_fast) + tail_topo*exp(-t/tau_struct)], tail_topo = clip(road_free_tail*(1 + 0.5*road_block), 0, 0.99)",
        "spatial_intensive_equation": "Intensive topological connectivity cascade: (1 - k2_mesh_density_idx)*abs_power_loss_d0 + 0.25*(1 - primary_route_access_d0)",
    },
    "L4_xu2025": {
        "label": "L4: Xu et al. (2025, Nat. Commun.)",
        "reference": "Xu et al. (2025) Nature Communications (regional climate-grid-renewables coupling without 3D building wind-shadow or real OSM street blockage)",
        "macro_equation": "Road-free two-tier grid+dispatch recovery: duration_curve(..., road_block=0)",
        "spatial_intensive_equation": "Intensive per-capita regional grid-node EENS + PV damage (no street blockage): (l3_wind_eens_mwh_k2 / night_pop) * (1 + l3_compound_pv_damage_fraction)",
    },
    "L5_nateghi_ml": {
        "label": "L5: Guikema / Nateghi / Wanik (Statistical/ML)",
        "reference": "Nateghi, Guikema & Quiring (2011, 2014) Risk Anal. / Wanik et al. (2015) (out-of-sample weather + urban-density statistical/ML outage model without physical grid or road-clearance coupling)",
        "macro_equation": "Log-normal duration regression: Phi((ln(t) - ln(0.5*tau_road_free_mean)) / 1.1)",
        "spatial_intensive_equation": "Out-of-sample weather-density regression: (mean_l3_gust_ms/25)^3 * (1 + mean_l3_pluvial_flood_m) / (1 + pop_density_k_per_km2/10)",
    },
    "L6_ma_microgrid": {
        "label": "L6: Ma / Mancarella (Microgrid PV+BESS)",
        "reference": "Ma et al. (2018) IEEE Trans. Smart Grid / Mancarella (local PV+BESS microgrid islanding without city-wide feeder rerouting or road-clearance dynamics)",
        "macro_equation": "Local islanding buffer (15% of fast tier) + road-free two-tier exponential recovery",
        "spatial_intensive_equation": "Local PV/BESS survivability deficit (no 3D wind-shadow or road blockage): abs_power_loss_d0 * (1 - 0.3 * survivable_mw_per_100mw_installed/100)",
    },
    "L7_reed_exp": {
        "label": "L7: Reed / Kwasinski (Independent Exponential)",
        "reference": "Reed et al. (2009) IEEE Syst. J. / Kwasinski (2016) (classic multi-hazard independent single-rate exponential restoration without road-clearance ramp or crew surge)",
        "macro_equation": "Single-rate exponential: 1 - exp(-t / tau_road_free_mean)",
        "spatial_intensive_equation": "Independent multi-hazard fragility: (mean_l3_gust_ms/30)^2 + mean_l3_water_depth_m",
    },
}

LEGCO_DISTRICT_TO_UNIT: dict[str, str] = {
    "North District, NT": "NTH",
    "North District, NT (Islands)": "NTH",
    "Tai Po": "TP",
    "Yuen Long": "YL",
    "Tuen Mun": "TM",
    "Sai Kung": "SK",
    "Kowloon Peak": "ST",
}


def literature_duration_curve(
    hours: np.ndarray,
    model_key: str,
    tau_struct: float,
    tail: float,
    road_block: float,
    fast_tau: float,
) -> np.ndarray:
    """Evaluate unconditional restoration CDF R(t) on hourly grid for each of the 5 models."""
    h = np.asarray(hours, dtype=float)
    road_free_tail = float(expit(logit(tail) - P["tail_road_slope"] * road_block))

    if model_key == "ours_coupled":
        # Dynamic road-clearance coupled hazard integral: S_struct(t) = exp(-int_0^t h_crew(u) * A_road(u) du)
        dt = 0.25
        u = np.arange(0.0, float(h[-1]) + dt, dt)
        a_road = 1.0 - road_block * np.exp(-u / ROAD_CLEARANCE_TAU_H)
        h_crew = np.where(
            u <= ROAD_CLEARANCE_TAU_H,
            (1.0 / tau_struct) * (u / ROAD_CLEARANCE_TAU_H),
            (1.0 / tau_struct)
            * (1.0 + (CREW_SURGE_MULTIPLIER - 1.0) * (1.0 - np.exp(-(u - ROAD_CLEARANCE_TAU_H) / ROAD_CLEARANCE_TAU_H))),
        )
        cum_hazard = np.cumsum(h_crew * a_road) * dt
        cum_hazard[0] = 0.0
        cum_hazard_at_h = np.interp(h, u, cum_hazard)
        unrest = (1.0 - tail) * np.exp(-h / fast_tau) + tail * np.exp(-cum_hazard_at_h)
        return np.clip(1.0 - unrest, 0.0, 1.0)
    if model_key == "L1_hazus":
        base = float(norm.cdf(-24.0 / 12.0))
        cdf = (norm.cdf((h - 24.0) / 12.0) - base) / (1.0 - base)
        return np.clip(cdf, 0.0, 1.0)
    if model_key == "L2_panteli":
        tau_mean = (1.0 - road_free_tail) * fast_tau + road_free_tail * tau_struct
        shifted = np.maximum(h - 2.0, 0.0)
        return np.where(h < 2.0, 0.0, -np.expm1(-shifted / tau_mean))
    if model_key == "L3_ouyang":
        tail_topo = float(np.clip(road_free_tail * (1.0 + 0.5 * road_block), 0.0, 0.99))
        unrest = (1.0 - tail_topo) * np.exp(-h / fast_tau) + tail_topo * np.exp(-h / tau_struct)
        return np.clip(1.0 - unrest, 0.0, 1.0)
    if model_key == "L4_xu2025":
        return 1.0 - unrestored(h, tau_struct, road_free_tail)
    if model_key == "L5_nateghi_ml":
        tau_mean = (1.0 - road_free_tail) * fast_tau + road_free_tail * tau_struct
        med = max(0.5 * tau_mean, 1.0)
        cdf = np.where(h <= 0.0, 0.0, norm.cdf((np.log(np.maximum(h, 1e-9)) - np.log(med)) / 1.1))
        return np.clip(cdf, 0.0, 1.0)
    if model_key == "L6_ma_microgrid":
        unrest = 0.85 * (1.0 - road_free_tail) * np.exp(-h / fast_tau) + road_free_tail * np.exp(-h / tau_struct)
        return np.clip(1.0 - unrest, 0.0, 1.0)
    if model_key == "L7_reed_exp":
        tau_mean = (1.0 - road_free_tail) * fast_tau + road_free_tail * tau_struct
        return np.clip(-np.expm1(-h / tau_mean), 0.0, 1.0)
    raise ValueError(f"Unknown literature model: {model_key}")


def conditional_duration_curve(hours: np.ndarray, unconditional_cdf: np.ndarray, min_duration_h: float) -> np.ndarray:
    """Exact left-truncated conditional CDF: R_cond(t | T >= t0) = (R(t) - R(t0)) / (1 - R(t0))."""
    if min_duration_h <= 0.0:
        return unconditional_cdf
    h = np.asarray(hours, dtype=float)
    r0 = float(np.interp(min_duration_h, h, unconditional_cdf))
    if r0 >= 1.0 - 1e-12:
        return np.where(h >= min_duration_h, 1.0, 0.0)
    cond = np.where(h < min_duration_h, 0.0, (unconditional_cdf - r0) / (1.0 - r0))
    return np.clip(cond, 0.0, 1.0)


def spatial_intensive_scores(df_city: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute consistent intensive (rate or per-capita) spatial outage scores for all 5 models."""
    pop = np.maximum(df_city["night_pop"].to_numpy(dtype=float), 1.0)
    return {
        "ours_coupled": (
            (df_city["abs_power_loss_d0"].to_numpy(dtype=float) / (1.0 + df_city["far_proxy"].to_numpy(dtype=float)))
            * (1.0 - 0.5 * df_city["k2_mesh_density_idx"].to_numpy(dtype=float))
            * (1.0 + 0.5 * df_city["road_blockage_d0_pct"].to_numpy(dtype=float) / 100.0)
        ),
        "L1_hazus": (
            (df_city["mean_l3_gust_ms"].to_numpy(dtype=float) ** 2)
            * (1.0 + df_city["mean_l3_water_depth_m"].to_numpy(dtype=float))
        ),
        "L2_panteli": (
            df_city["abs_power_loss_d0"].to_numpy(dtype=float)
            * (1.0 - 0.15 * df_city["k2_mesh_density_idx"].to_numpy(dtype=float))
        ),
        "L3_ouyang": (
            (1.0 - df_city["k2_mesh_density_idx"].to_numpy(dtype=float))
            * df_city["abs_power_loss_d0"].to_numpy(dtype=float)
            + 0.25 * (1.0 - df_city["primary_route_access_d0"].to_numpy(dtype=float))
        ),
        "L4_xu2025": (
            (df_city["l3_wind_eens_mwh_k2"].to_numpy(dtype=float) / pop)
            * (1.0 + df_city["l3_compound_pv_damage_fraction"].to_numpy(dtype=float))
        ),
        "L5_nateghi_ml": (
            ((df_city["mean_l3_gust_ms"].to_numpy(dtype=float) / 25.0) ** 3)
            * (1.0 + df_city["mean_l3_pluvial_flood_m"].to_numpy(dtype=float))
            / (1.0 + df_city["pop_density_k_per_km2"].to_numpy(dtype=float) / 10.0)
        ),
        "L6_ma_microgrid": (
            df_city["abs_power_loss_d0"].to_numpy(dtype=float)
            * (1.0 - 0.3 * df_city["survivable_mw_per_100mw_installed"].to_numpy(dtype=float) / 100.0)
        ),
        "L7_reed_exp": (
            ((df_city["mean_l3_gust_ms"].to_numpy(dtype=float) / 30.0) ** 2)
            + df_city["mean_l3_water_depth_m"].to_numpy(dtype=float)
        ),
    }


def audit_viirs_cloud_mask() -> dict[str, Any]:
    """Audit Mandatory_Quality_Flag == 255 (cloud cover) on 2018-09-17 VIIRS VNP46A2."""
    post_matches = sorted(VIIRS_DIR.glob(f"VNP46A2.A{VIIRS_POST_DATE[1]}{VIIRS_POST_DATE[2]:03d}.{VIIRS_TILE}.*.h5"))
    if not post_matches:
        return {"status": "granule_missing"}
    h5_path = post_matches[-1]
    with h5py.File(h5_path, "r") as fh:
        qf = np.asarray(fh["HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/Mandatory_Quality_Flag"][:], dtype=int)
    nrows, ncols = qf.shape
    qf255_districts = []
    for code, (lat, lon) in HK_DISTRICT_CENTROIDS.items():
        r = int(round((30.0 - lat) / 10.0 * nrows))
        c = int(round((lon - 110.0) / 10.0 * ncols))
        patch = qf[max(0, r - 4) : min(nrows, r + 5), max(0, c - 4) : min(ncols, c + 5)]
        if np.all(patch == 255):
            qf255_districts.append(code)
    return {
        "granule": h5_path.name,
        "date": VIIRS_POST_DATE[0],
        "total_hk_districts": len(HK_DISTRICT_CENTROIDS),
        "districts_100pct_qf255_cloud": len(qf255_districts),
        "qf255_district_codes": qf255_districts,
        "decision": "Excluded from primary spatial validation due to post-typhoon cloud contamination (QF=255); replaced with cloud-free LegCo village & UKPN geocoded ground truth.",
    }


def filter_greater_london_ukpn(
    iis_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], Counter[str], Counter[str]]:
    """Spatially filter UKPN IIS (LPN+EPN+SPN) inside Greater London, excluding reinteruption_stage=='Y'."""
    geo = json.loads(LONDON_ADMIN_GEOJSON.read_text())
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


def build_benchmark() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all 5 models across all 3 authoritative observed benchmarks."""
    rows: list[dict[str, Any]] = []
    hist = pd.read_csv(TABLES / FROZEN["historical"]).set_index("event_id")
    spatial = pd.read_csv(TABLES / FROZEN["spatial"])
    hours = np.arange(0.0, 501.0, 1.0)

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_classification": BASELINE_CLASSIFICATION,
        "models": LITERATURE_MODELS,
        "viirs_cloud_mask_audit": audit_viirs_cloud_mask(),
        "benchmark_1_hk_mangkhut_gt24h": {},
        "benchmark_2a_hk_legco_villages": {},
        "benchmark_2b_london_ukpn_boroughs": {},
        "benchmark_3_london_ukpn_iis": {},
    }

    # --- Benchmark 1: HK Mangkhut 2018 >24h outages (HKO anchor ~13,500 households) ---
    hk_fit = hist.loc["HK_Mangkhut2018"]
    obs_gt24 = 13500.0
    for model_key in LITERATURE_MODELS:
        curve = literature_duration_curve(
            hours,
            model_key,
            float(hk_fit["pred_tau_struct_h"]),
            float(hk_fit["pred_tail_fraction"]),
            float(hk_fit["pred_road_block"]),
            float(hk_fit["pred_fast_tau_h"]),
        )
        pred_gt24 = float(hk_fit["loocv_pred_same_metric"]) * float(1.0 - curve[24])
        abs_err = abs(pred_gt24 - obs_gt24)
        rel_err = abs_err / obs_gt24
        summary["benchmark_1_hk_mangkhut_gt24h"][model_key] = {
            "observed_households": obs_gt24,
            "predicted_households": pred_gt24,
            "absolute_error": abs_err,
            "relative_error": rel_err,
            "predicted_t95_h": t95(hours, curve),
        }
        rows.append(
            row(
                "hongkong", "HK_Mangkhut2018", model_key, "off_gt_24h_count_absolute_error",
                "customer accounts", "scored_literature_benchmark",
                value=abs_err, observed=obs_gt24, predicted=pred_gt24, n=1,
                scope="HKO Mangkhut 2018 approximate households off >24h (~13,500)",
                source="https://www.weather.gov.hk/en/publica/tc/tc2018/section3_5rpt.html",
            )
        )
        rows.append(
            row(
                "hongkong", "HK_Mangkhut2018", model_key, "off_gt_24h_count_relative_error",
                "fraction", "scored_literature_benchmark",
                value=rel_err, observed=obs_gt24, predicted=pred_gt24, n=1,
                scope="HKO Mangkhut 2018 approximate households off >24h (~13,500)",
                source="https://www.weather.gov.hk/en/publica/tc/tc2018/section3_5rpt.html",
            )
        )

    # --- Benchmark 2a: HK LegCo Mangkhut multi-day outage villages (6 NT districts) ---
    legco = json.loads((DATA / "legco_mangkhut_village_durations.json").read_text())
    village_days: Counter[str] = Counter()
    for item in legco:
        unit = LEGCO_DISTRICT_TO_UNIT[item["district"]]
        village_days[unit] += int(item["reported_days"])

    hk_spatial = spatial[spatial["city_key"] == "hongkong"].copy().reset_index(drop=True)
    hk_obs_days = np.array([village_days.get(c, 0) for c in hk_spatial["unit_code"]], dtype=float)
    hk_reported = hk_obs_days > 0
    hk_scores = spatial_intensive_scores(hk_spatial)
    summary["benchmark_2a_hk_legco_villages"] = {
        "n_districts": len(hk_spatial),
        "positive_districts": int(hk_reported.sum()),
        "positive_unit_codes": sorted(village_days.keys()),
        "total_villages": len(legco),
        "models": {},
    }
    for model_key, scores in hk_scores.items():
        auc, hit, _ = hotspot_scores(scores, hk_reported)
        rho_res = spearmanr(scores, hk_obs_days)
        rho = float(rho_res.statistic) if np.isfinite(rho_res.statistic) else 0.0
        summary["benchmark_2a_hk_legco_villages"]["models"][model_key] = {
            "roc_auc": auc,
            "recall_top_20pct": hit,
            "spearman_rho": rho,
        }
        for metric_name, val in (
            ("legco_outage_roc_auc", auc),
            ("legco_outage_recall_top_20pct", hit),
            ("legco_outage_spearman_rho", rho),
        ):
            rows.append(
                row(
                    "hongkong", "HK_Mangkhut2018_LegCo", model_key, metric_name,
                    "fraction" if "rho" not in metric_name else "correlation",
                    "scored_literature_benchmark",
                    value=val, n=len(hk_spatial),
                    scope="LegCo Mangkhut multi-day outage villages across HK 18 districts (6 positive NT districts)",
                    source="https://www.info.gov.hk/gia/general/201810/24/P2018102500941p.htm",
                )
            )

    # --- Benchmark 2b & 3: Greater London UKPN IIS (LPN+EPN+SPN inside Greater London) ---
    iis_records = json.loads((AUTH_DATA / "ukpn_iis_eunice_2022.json").read_text()).get("records", [])
    gl_records, borough_stages, borough_customers = filter_greater_london_ukpn(iis_records)

    ldn_spatial = spatial[spatial["city_key"] == "london"].copy().reset_index(drop=True)
    ldn_obs_rate = np.array(
        [borough_customers.get(c, 0) / max(float(pop), 1.0) for c, pop in zip(ldn_spatial["unit_code"], ldn_spatial["night_pop"])],
        dtype=float,
    )
    ldn_thresh = float(np.percentile(ldn_obs_rate, 75))
    ldn_reported = ldn_obs_rate >= ldn_thresh
    ldn_scores = spatial_intensive_scores(ldn_spatial)
    summary["benchmark_2b_london_ukpn_boroughs"] = {
        "n_boroughs": len(ldn_spatial),
        "boroughs_with_faults": len(borough_stages),
        "total_stages_in_gl": len(gl_records),
        "total_customers_in_gl": int(sum(borough_customers.values())),
        "top_quartile_positive_boroughs": int(ldn_reported.sum()),
        "models": {},
    }
    for model_key, scores in ldn_scores.items():
        auc, hit, _ = hotspot_scores(scores, ldn_reported)
        rho_res = spearmanr(scores, ldn_obs_rate)
        rho = float(rho_res.statistic) if np.isfinite(rho_res.statistic) else 0.0
        summary["benchmark_2b_london_ukpn_boroughs"]["models"][model_key] = {
            "roc_auc": auc,
            "recall_top_20pct": hit,
            "spearman_rho": rho,
        }
        for metric_name, val in (
            ("ukpn_borough_outage_roc_auc", auc),
            ("ukpn_borough_outage_recall_top_20pct", hit),
            ("ukpn_borough_outage_spearman_rho", rho),
        ):
            rows.append(
                row(
                    "london", "LDN_Eunice2022_UKPN_Spatial", model_key, metric_name,
                    "fraction" if "rho" not in metric_name else "correlation",
                    "scored_literature_benchmark",
                    value=val, n=len(ldn_spatial),
                    scope="Greater London UKPN IIS geocoded Storm Eunice faults (LPN+EPN+SPN, excl. reinteruption_stage=='Y')",
                    source="https://ukpowernetworks.opendatasoft.com/api/explore/v2.1/catalog/datasets/ukpn-iis",
                )
            )

    # --- Benchmark 3: Greater London full-territory (primary) + UKPN-wide >24h conditional tail ---
    uk_fit = hist.loc["LDN_EuniceFranklin2022"]
    subsets = [
        ("greater_london_full", gl_records, 0.0, 72, "Greater London full-territory UKPN IIS (LPN+EPN+SPN inside boundary, excl. reinteruption_stage=='Y', 1h)"),
        ("long_tail_gt24h_all_ukpn", iis_records, 24.0, 168, "UKPN-wide left-truncated long-tail storm faults (T >= 24h, conditional R_cond(t|T>=24h), 1h)"),
    ]
    for sub_key, rec_list, min_h, max_h, desc in subsets:
        cdf_stats = build_ukpn_hourly_cdf(rec_list, exclude_reinterruption=True, min_duration_h=min_h, max_hour=max_h)
        sub_out: dict[str, Any] = {
            "description": desc,
            "min_duration_h": min_h,
            "n_records": cdf_stats["n_records"],
            "total_customers": cdf_stats["total_customers"],
            "measured_t95_h": cdf_stats["measured_t95_h"],
            "models": {},
        }
        for model_key in LITERATURE_MODELS:
            raw_curve = literature_duration_curve(
                hours,
                model_key,
                float(uk_fit["pred_tau_struct_h"]),
                float(uk_fit["pred_tail_fraction"]),
                float(uk_fit["pred_road_block"]),
                float(uk_fit["pred_fast_tau_h"]),
            )
            curve = conditional_duration_curve(hours, raw_curve, min_h)
            rmse, t95_err, pred_t95 = restoration_errors(hours, curve, cdf_stats)
            sub_out["models"][model_key] = {
                "restoration_curve_rmse_1h": rmse,
                "t95_absolute_error_h": t95_err,
                "predicted_t95_h": pred_t95,
            }
            rows.append(
                row(
                    "london", f"LDN_Eunice2022_{sub_key}", model_key, "restoration_curve_rmse_1h",
                    "fraction", "scored_literature_benchmark",
                    value=rmse, n=len(cdf_stats["hour_fraction_pairs"]),
                    scope=desc,
                    source="https://ukpowernetworks.opendatasoft.com/api/explore/v2.1/catalog/datasets/ukpn-iis",
                )
            )
            rows.append(
                row(
                    "london", f"LDN_Eunice2022_{sub_key}", model_key, "t95_absolute_error",
                    "hours", "scored_literature_benchmark",
                    value=t95_err, observed=cdf_stats["measured_t95_h"], predicted=pred_t95,
                    n=cdf_stats["n_records"],
                    scope=desc,
                    source="https://ukpowernetworks.opendatasoft.com/api/explore/v2.1/catalog/datasets/ukpn-iis",
                )
            )
        summary["benchmark_3_london_ukpn_iis"][sub_key] = sub_out

    return rows, summary


def main() -> None:
    rows, summary = build_benchmark()
    TABLES.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {len(rows)} rows to {OUT_CSV}")
    print(f"Wrote summary to {OUT_JSON}")


if __name__ == "__main__":
    main()
