"""Offline validation of frozen Tables 3, 7 and 8. No upstream model runs."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.build_v6_external_validation import (
    FROZEN, TABLES, RESULTS, check, near, read_json, t95,
)
from src.build_v6_literature_baselines_validation import (
    ALL_MODELS, MODELS, conditional_curve, literature_duration_curve, verify_benchmarks,
)
from src.build_v6_matched_attribution import (
    MATCHED_ENDPOINTS, block_shapley, pooled_city_interaction_test,
)
from src.verify_economics import verify_economics
from src.verify_si import verify_core, verify_si

# Independently evaluated reference ranges from the frozen district matrix.
LODO = {
    "abs_power_loss_d0": (0.027280509460437474, 0.14552200175639085, 0.5724388868245038),
    "resp_eens_per_cap_kwh": (1.618442394846209e-05, 0.011957998294679806, 0.07065349004301269),
    "l3_wind_t95_h_k1": (0.0017802601329126588, 0.011007003044144037, 0.03883394322140876),
}


def verify_attribution(data, spatial):
    check(spatial.unit_code.nunique() == len(spatial) == 51, "unique units")
    ref = read_json(data / "v6_matched_attribution_summary.json")
    rounded = pd.read_csv(data / "v6_matched_attribution.csv").set_index(
        ["endpoint", "scope"], verify_integrity=True)
    records = ref["matched_endpoints"]
    exact = {(r["endpoint"], r["scope"]): r for r in records}
    check(len(rounded) == len(records) == len(exact) == 9, "Table 7 coverage")
    out = {}
    for _, col, _ in MATCHED_ENDPOINTS:
        out[col] = {}
        for label, scope, group in [
            ("pooled", "pooled_51", spatial),
            ("hk", "hongkong_18", spatial.query("city_key == 'hongkong'")),
            ("london", "london_33", spatial.query("city_key == 'london'")),
        ]:
            expected = exact[col, scope]
            row = rounded.loc[col, expected["scope_label"]]
            result = block_shapley(group, col)
            for key, value in result.items():
                near(value, expected[key], (col, scope, key))
                near(round(value, 1 if key.endswith("_pct") else 4), row[key], (col, scope, key))
            out[col][label] = result
        full = pooled_city_interaction_test(spatial, col)
        for key, value in full.items():
            near(value, ref["city_interaction_tests"][col][key], (col, key))
        out[col]["interaction"] = full
        p = {}
        for u in spatial.unit_code:
            fit = pooled_city_interaction_test(spatial[spatial.unit_code != u], col)
            check((fit["n"], fit["df1"], fit["df2"]) == (50, 9, 30), col)
            p[u] = fit["p_value"]
        stats = np.quantile(list(p.values()), [0, .5, 1]).tolist()
        for value, expected in zip(stats, LODO[col]):
            near(value, expected, col)
        near(p["LDN07"], stats[2], col)
        out[col]["lodo"] = dict(n=len(p), minimum=stats[0], median=stats[1],
                                maximum=stats[2], LDN07=p["LDN07"], by_unit=p)
    return out


def run_all(write_output=False, data=TABLES):
    spatial = pd.read_csv(data / FROZEN["spatial"], float_precision="round_trip")
    out = verify_benchmarks(data, spatial)
    out["matched_attribution"] = verify_attribution(data, spatial)
    out["economics"] = verify_economics(data)
    out["core_modules"] = verify_core()
    out["supplement"] = verify_si(data, spatial, out)
    if write_output:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "capsule_reproduction_summary.json").write_text(
            json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out


if __name__ == "__main__":
    result = run_all(write_output=True)
    print(f"Table 3 PASS | {result['models']} models | {result['benchmark_rows']} benchmark rows")
    print("Table 7 PASS | 51 units | 9 Shapley estimates | 3 pooled tests | 153 LODO fits")
    for endpoint, stats in result["matched_attribution"].items():
        print(endpoint, {k: v for k, v in stats["lodo"].items() if k != "by_unit"})
    print("Table 8 PASS | 20 years | storm-adjusted BCR |", result["economics"])
    print("SI S1–S22 PASS |", len(result["supplement"]), "tables")
    print("CUET core PASS |", result["core_modules"], "Python files compiled")
