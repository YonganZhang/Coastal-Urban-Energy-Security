"""Portable subset of the upstream validation helpers for released data."""
import json
from math import ceil, isclose, isfinite
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
RESULTS = ROOT / "results"
HK = "HK_Mangkhut2018"
UK = "LDN_EuniceFranklin2022"
COLUMNS = (
    "city", "event", "model", "metric", "value", "unit", "observed", "predicted",
    "n", "status", "observation_scope", "source", "notes",
)
FROZEN = {
    "historical": "v5_exp0_historical_calibration_loocv.csv",
    "direct": "v4_historical_events_hk_london_benchmark.csv",
    "spatial": "v5_51districts_morphology_transport_attribution.csv",
    "grid": "v5_exp3_hourly_recovery_trajectories.csv",
    "dispatch": "v5_exp2_coupled_72h_factorial_dispatch.csv",
    "economic": "v5_exp3_coupled_clearance_topology_restoration.csv",
}


def read_json(path):
    return json.loads(path.read_text())


def row(city, event, model, metric, unit, status, *, value=None, observed=None, predicted=None,
        n=0, scope="", source="", notes=""):
    return dict(zip(COLUMNS, (city, event, model, metric, value, unit, observed, predicted,
                              n, status, scope, source, notes), strict=True))


def t95(hours, restored):
    """First T95 on an hourly grid. None denotes right censoring."""
    hits = np.flatnonzero(np.asarray(restored) >= 0.95)
    return float(hours[hits[0]]) if hits.size else None


def restoration_errors(hours, predicted, observations):
    """Use observed duration timestamps and a separately measured T95, if available."""
    samples = np.asarray(observations.get("hour_fraction_pairs", []), dtype=float)
    rmse = None
    if samples.size:
        observed_hours, observed = samples.T
        if (not np.isfinite(samples).all() or np.any(np.diff(observed_hours) <= 0)
                or np.any(np.diff(observed) < 0) or not np.all((0 <= observed) & (observed <= 1))):
            raise ValueError("Invalid restoration observations")
        if len(observed) >= 2 and observed_hours[0] >= hours[0] and observed_hours[-1] <= hours[-1]:
            fitted = np.interp(observed_hours, hours, predicted)
            rmse = float(np.sqrt(np.mean((observed - fitted) ** 2)))
    model_t95 = t95(hours, predicted)
    observed_t95 = observations.get("measured_t95_h")
    if observed_t95 is not None and (not np.isfinite(observed_t95) or observed_t95 < 0):
        raise ValueError("Invalid observed T95")
    t95_error = abs(model_t95 - observed_t95) if model_t95 is not None and observed_t95 is not None else None
    return rmse, t95_error, model_t95


def hotspot_scores(scores, reported, top_share=0.20):
    """Rank reported positives against unlabelled background, with half-credit for ties."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(reported, dtype=bool)
    if not (scores.ndim == labels.ndim == 1 and scores.size == labels.size and np.isfinite(scores).all()):
        raise ValueError("Spatial scores must be finite and matched to the labels")
    npos = int(labels.sum())
    nneg = len(labels) - npos
    if not npos or not nneg:
        return None, None, 0
    auc = (rankdata(scores)[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    k = ceil(top_share * len(scores))
    cutoff = np.sort(scores)[-k]
    above, at = scores > cutoff, scores == cutoff
    remaining = k - np.count_nonzero(above)
    hit = (np.count_nonzero(labels & above)
           + remaining * np.count_nonzero(labels & at) / np.count_nonzero(at)) / npos
    return float(auc), float(hit), k


def check(condition, label):
    if not condition:
        raise ValueError(f"Validation failed for {label}")


def near(actual, expected, label):
    if not (isfinite(actual) and isfinite(expected)
            and isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)):
        raise ValueError(f"{label} got {actual}, expected {expected}")
