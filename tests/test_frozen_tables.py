"""Coverage and failure paths. Mutations affect only in-memory copies."""
import importlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.run_capsule_validation import ALL_MODELS, TABLES, run_all


@pytest.fixture(scope="module")
def verified():
    return run_all()


def test_model_and_event_coverage(verified):
    assert verified["benchmark_rows"] == 132
    assert set(verified["b1_hk_gt24h"]) == set(ALL_MODELS)
    assert len(verified["b2a_hk_legco_auc"]) == 11
    assert verified["b1_hk_gt24h"]["D3_gat_transformer"]["predicted"] == pytest.approx(10.062366630881481)


def test_shapley_and_lodo(verified):
    attrs = verified["matched_attribution"]
    assert len(attrs) == 3
    for record in attrs.values():
        assert record["interaction"]["df2"] == 31
        assert len(record["lodo"]["by_unit"]) == 51
        for key, n in (("pooled", 51), ("hk", 18), ("london", 33)):
            values = record[key]
            assert values["n"] == n
            assert sum(v for k, v in values.items() if k.endswith("_pct")) == pytest.approx(100)
    assert attrs["resp_eens_per_cap_kwh"]["lodo"]["LDN07"] == pytest.approx(.07065349004301269)
    assert attrs["l3_wind_t95_h_k1"]["lodo"]["LDN07"] == pytest.approx(.03883394322140876)


def test_economics_coverage(verified):
    assert verified["economics"] == {"annual_rows": 144, "conditional_rows": 220, "dispatch_rows": 80}


@pytest.mark.parametrize("filename,field", [
    ("v6_literature_validation_benchmark.csv", "value"),
    ("v6_matched_attribution.csv", "transport_pct"),
    ("v5_exp5_techno_economics_pareto.csv", "bcr_resilience_only_voll_12k"),
    ("v5_exp5_conditional_incremental_bcr.csv", "matched_cohort_dual_use_bcr_one_event_per_year"),
    ("v5_exp2_coupled_72h_summary.csv", "city_weighted_eens_72h_mwh"),
])
def test_discrepancy_fails(monkeypatch, filename, field):
    original = pd.read_csv

    def tampered(path, *args, **kwargs):
        df = original(path, *args, **kwargs)
        if Path(path).name == filename:
            if field == "value":
                df.loc[df.model == "D2_ft_transformer", field] += .01
            else:
                df[field] *= 1000
        return df

    monkeypatch.setattr(pd, "read_csv", tampered)
    with pytest.raises(ValueError, match="expected"):
        run_all()


def test_imports_and_offline_ukpn_reference():
    for path in (TABLES.parent / "src").glob("*.py"):
        importlib.import_module("src." + path.stem)
    with (TABLES / "ukpn_aggregates.json").open() as stream:
        stats = json.load(stream)
    assert sum(stats["customers"].values()) == 9856
    for scope, n in (("greater_london_full", 333), ("long_tail_gt24h_all_ukpn", 2333)):
        assert stats[scope]["n_records"] == n
