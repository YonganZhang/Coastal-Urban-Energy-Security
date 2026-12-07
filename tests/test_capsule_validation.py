"""Capsule smoke & integrity tests."""
import numpy as np
from run_capsule_validation import MODELS, conditional_curve, literature_duration_curve, run_all, t95


def test_cdfs_valid_and_conditional_t95():
    h = np.arange(0.0, 501.0, 1.0)
    for m in MODELS:
        c = literature_duration_curve(h, m, 92.6, 0.02, 0.06, 3.5)
        assert np.all((c >= 0.0) & (c <= 1.0)) and np.all(np.diff(c) >= -1e-12)
        cond = conditional_curve(h, c, 24.0)
        assert t95(h, cond) >= 24.0


def test_capsule_reproduction_outputs():
    res = run_all()
    assert abs(res["b1_hk_gt24h"]["ours_coupled"]["rel_err_pct"] - 15.7) < 0.2
    assert abs(res["b2a_hk_legco_auc"]["ours_coupled"] - 0.8472) < 1e-3


def test_matched_attribution_r2():
    res = run_all()
    assert res["matched_attribution"]["abs_power_loss_d0"]["pooled"]["r2"] > 0.70
