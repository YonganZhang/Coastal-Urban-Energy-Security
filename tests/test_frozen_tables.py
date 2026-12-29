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


def test_all_supplementary_tables(verified):
    si = verified["supplement"]
    assert list(si) == [f"S{i}" for i in range(1, 20)]
    assert si["S1"]["gauge"][0] == pytest.approx(.9974806647583166)
    assert si["S1"]["wind"][3] == pytest.approx(.6756590477177563)
    assert si["S2"] == 12 and len(si["S3"]) == 2
    assert si["S4"] == 15
    assert [v["strict"] for v in si["S5"].values()] == [500]*4
    assert len(si["S6"]) == 4 and si["S7"] == 54
    for tab in ("S8", "S9"):
        assert list(map(len, si[tab])) == [9]*9
    assert (si["S10"], si["S11"], si["S12"]) == (9, 11, [61, 57, 63, 61])
    assert list(si["S13"].values()) == [2, 50, 51]
    assert len(si["S14"]) == 10 and si["S14"]["HK-HI"] == "HK_FPV_HighIsland"
    assert si["S15"] == 5 and si["S16"] == 1080
    assert si["S17"][0]-si["S17"][1] == pytest.approx(.00367529026934868)
    assert len(si["S18"]) == 4
    assert si["S19"] == pytest.approx([65.91588505247667, 50.40376481985098])


def test_core_compilation_and_local_dependencies(verified):
    import ast
    from src.verify_si import CORE, REQUIRED

    modules = {path.stem for path in CORE.glob("*.py")}
    assert REQUIRED <= modules and len(modules) == verified["core_modules"]
    for path in CORE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom) and node.level:
                assert node.module in modules, (path, node.module)


@pytest.mark.parametrize("section,filename,column", [
    ("S1", "validation_station_replay", "digitized_mcd"),
    ("S2", "historical_energy_rank_diagnostics", "pvalue"),
    ("S4", "v5_exp6_mc_draws", "wind_fragility_median"),
    ("S5", "v5_exp6_mc_draws", "p7_eens_mwh"),
    ("S6", "v5_exp3_operator_topology_k2", "null_permutations"),
    ("S7", "v5_parameter_registry", "value"),
    ("S14", "v4_exp1_pv_hazard_screening_hk_london", "lat"),
    ("S19", "v5_exp5_techno_economics_pareto", "net_annualized_cost_signed_usd_m"),
])
def test_si_detects_mutation(monkeypatch, section, filename, column):
    from src import verify_si as si

    original = si.csv

    def tamper(data, name):
        frame = original(data, name)
        if name == filename:
            if section == "S7":
                frame.loc[frame.parameter_name == "hongkong_FIN_output_share", column] += .01
            else:
                frame[column] += 1e5
        return frame

    monkeypatch.setattr(si, "csv", tamper)
    registry = si.csv(TABLES, "v5_parameter_registry").set_index("parameter_name").value
    reference = si.read_json(TABLES/"si_reference.json")
    with pytest.raises(ValueError, match=section):
        if section in ("S1", "S2"):
            si.physical(TABLES, registry)
        elif section in ("S4", "S5", "S6"):
            si.uncertainty(TABLES, registry)
        elif section == "S7":
            si.sectors(registry, reference)
        elif section == "S14":
            si.sites_and_phase(TABLES, reference)
        else:
            si.ledger(TABLES)
