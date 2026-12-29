"""Matched-endpoint Shapley (LMG) variance attribution with 2,000-draw Bootstrap CIs
and pooled N=51 city x driver interaction F-tests.

Strictly read-only on frozen tables/v5_51districts_morphology_transport_attribution.csv.
"""
from __future__ import annotations

import csv
from itertools import permutations
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

if __package__:
    from .build_v6_external_validation import FROZEN, TABLES, RESULTS
else:
    from build_v6_external_validation import FROZEN, TABLES, RESULTS

OUT_JSON = RESULTS / "v6_matched_attribution_summary.json"
OUT_CSV = RESULTS / "v6_matched_attribution.csv"

BLOCKS: dict[str, list[str]] = {
    "morphology": ["mean_bldg_height_m", "bldg_footprint_density_pct", "far_proxy"],
    "terrain_hazard": ["mean_terrain_elev_m", "mean_l3_gust_ms", "mean_l3_water_depth_m"],
    "transport": ["log1p_detour_factor", "road_blockage_d0_pct", "topology_backup_gain_pp"],
}

MATCHED_ENDPOINTS: list[tuple[str, str, str]] = [
    ("Absorptive", "abs_power_loss_d0", "Day-0 absorption power loss"),
    ("Responsive", "resp_eens_per_cap_kwh", "Per-capita response EENS"),
    ("Restorative", "l3_wind_t95_h_k1", "Single-feeder T95 recovery"),
]


def _ols_r2(X: np.ndarray, y: np.ndarray) -> float:
    n = len(y)
    if X.shape[1] == 0:
        return 0.0
    Xd = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    yhat = Xd @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 1e-15:
        return 0.0
    return max(0.0, min(1.0, 1.0 - ss_res / ss_tot))


def block_shapley(df: pd.DataFrame, target_col: str) -> dict[str, float]:
    """Compute exact 3-block Shapley (LMG) R^2 shares and adjusted R^2."""
    y = df[target_col].to_numpy(dtype=float)
    n = len(y)
    block_names = list(BLOCKS.keys())
    block_mats = {b: df[cols].to_numpy(dtype=float) for b, cols in BLOCKS.items()}

    # Precompute R^2 for all 2^3 subsets
    subset_r2: dict[frozenset[str], float] = {frozenset(): 0.0}
    for mask in range(1, 1 << len(block_names)):
        sub = frozenset(block_names[i] for i in range(len(block_names)) if mask & (1 << i))
        X = np.hstack([block_mats[b] for b in block_names if b in sub])
        subset_r2[sub] = _ols_r2(X, y)

    full_r2 = subset_r2[frozenset(block_names)]
    p = sum(len(cols) for cols in BLOCKS.values())
    adj_r2 = 1.0 - (1.0 - full_r2) * (n - 1) / max(n - p - 1, 1)

    shap = {b: 0.0 for b in block_names}
    perms = list(permutations(block_names))
    for perm in perms:
        seen: set[str] = set()
        for b in perm:
            before = subset_r2[frozenset(seen)]
            seen.add(b)
            after = subset_r2[frozenset(seen)]
            shap[b] += (after - before) / len(perms)

    denom = full_r2 if full_r2 > 1e-12 else 1.0
    return {
        "n": n,
        "p": p,
        "r2": full_r2,
        "adj_r2": adj_r2,
        "morphology_pct": 100.0 * shap["morphology"] / denom,
        "terrain_hazard_pct": 100.0 * shap["terrain_hazard"] / denom,
        "transport_pct": 100.0 * shap["transport"] / denom,
    }


def bootstrap_shapley(df: pd.DataFrame, target_col: str, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Point estimate + 2,000-draw percentile 95% Bootstrap CIs."""
    point = block_shapley(df, target_col)
    rng = np.random.default_rng(seed)
    n = len(df)
    keys = ("r2", "morphology_pct", "terrain_hazard_pct", "transport_pct")
    draws: dict[str, list[float]] = {k: [] for k in keys}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        res = block_shapley(df.iloc[idx], target_col)
        for k in keys:
            draws[k].append(res[k])

    out: dict[str, Any] = dict(point)
    for k in keys:
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        out[f"{k}_ci95"] = [round(float(lo), 4), round(float(hi), 4)]
    return out


def pooled_city_interaction_test(df: pd.DataFrame, target_col: str) -> dict[str, Any]:
    """F-test comparing additive (y ~ city + X) vs interaction (y ~ city * X) on N=51."""
    y = df[target_col].to_numpy(dtype=float)
    n = len(y)
    city_ind = (df["city_key"] == "london").to_numpy(dtype=float).reshape(-1, 1)
    all_cols = [c for cols in BLOCKS.values() for c in cols]
    X = df[all_cols].to_numpy(dtype=float)
    # Standardize X for numerical stability
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)

    X_add = np.hstack([np.ones((n, 1)), city_ind, X])
    X_int = np.hstack([X_add, X * city_ind])

    b_add, *_ = np.linalg.lstsq(X_add, y, rcond=None)
    b_int, *_ = np.linalg.lstsq(X_int, y, rcond=None)
    rss_add = float(np.sum((y - X_add @ b_add) ** 2))
    rss_int = float(np.sum((y - X_int @ b_int) ** 2))

    df1 = X_int.shape[1] - X_add.shape[1]  # 9 interaction terms
    df2 = n - X_int.shape[1]  # 51 - 20 = 31
    f_stat = ((rss_add - rss_int) / df1) / max(rss_int / df2, 1e-15)
    p_val = float(1.0 - f_dist.cdf(f_stat, df1, df2))
    return {
        "n": n,
        "df1": df1,
        "df2": df2,
        "f_stat": round(float(f_stat), 4),
        "p_value": p_val,
    }


def main() -> None:
    df = pd.read_csv(TABLES / FROZEN["spatial"])
    scopes = [
        ("pooled_51", "Pooled (N=51)", df),
        ("hongkong_18", "Hong Kong (N=18)", df[df["city_key"] == "hongkong"].reset_index(drop=True)),
        ("london_33", "London (N=33)", df[df["city_key"] == "london"].reset_index(drop=True)),
    ]

    summary: dict[str, Any] = {
        "n_boot": 2000,
        "predictor_blocks": BLOCKS,
        "n_predictors": sum(len(v) for v in BLOCKS.values()),
        "matched_endpoints": [],
        "city_interaction_tests": {},
    }
    csv_rows: list[dict[str, Any]] = []

    for stage, col, label in MATCHED_ENDPOINTS:
        summary["city_interaction_tests"][col] = pooled_city_interaction_test(df, col)
        for scope_key, scope_label, sub in scopes:
            res = bootstrap_shapley(sub, col, n_boot=2000, seed=42)
            rec = {
                "stage": stage,
                "endpoint": col,
                "endpoint_label": label,
                "scope": scope_key,
                "scope_label": scope_label,
                **res,
            }
            summary["matched_endpoints"].append(rec)
            csv_rows.append(
                {
                    "stage": stage,
                    "endpoint": col,
                    "scope": scope_label,
                    "n": res["n"],
                    "p": res["p"],
                    "r2": round(res["r2"], 4),
                    "adj_r2": round(res["adj_r2"], 4),
                    "r2_ci95": f"{res['r2_ci95'][0]:.3f}-{res['r2_ci95'][1]:.3f}",
                    "morphology_pct": round(res["morphology_pct"], 1),
                    "morphology_ci95": f"{res['morphology_pct_ci95'][0]:.1f}-{res['morphology_pct_ci95'][1]:.1f}",
                    "terrain_hazard_pct": round(res["terrain_hazard_pct"], 1),
                    "terrain_hazard_ci95": f"{res['terrain_hazard_pct_ci95'][0]:.1f}-{res['terrain_hazard_pct_ci95'][1]:.1f}",
                    "transport_pct": round(res["transport_pct"], 1),
                    "transport_ci95": f"{res['transport_pct_ci95'][0]:.1f}-{res['transport_pct_ci95'][1]:.1f}",
                }
            )

    RESULTS.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote {len(csv_rows)} matched-endpoint rows to {OUT_CSV}")
    for r in csv_rows:
        print(
            f"{r['stage']:11s} | {r['scope']:16s} | R2={r['r2']:.3f} (adj={r['adj_r2']:.3f}) | "
            f"Morph={r['morphology_pct']:4.1f}% [{r['morphology_ci95']}] | "
            f"Terr={r['terrain_hazard_pct']:4.1f}% [{r['terrain_hazard_ci95']}] | "
            f"Trans={r['transport_pct']:4.1f}% [{r['transport_ci95']}]"
        )
    print("Pooled N=51 city x driver interaction F-tests:")
    for col, res in summary["city_interaction_tests"].items():
        print(f"  {col:24s}: F({res['df1']},{res['df2']}) = {res['f_stat']:.3f}, p = {res['p_value']:.4e}")


if __name__ == "__main__":
    main()
