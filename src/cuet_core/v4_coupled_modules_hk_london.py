"""Run the modular zs.city_nexus_engine across Hong Kong, London, and Tokyo to generate V4 Exp 5-7 tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
import os
P3 = Path(os.environ.get("CUET_DATA_ROOT", Path(__file__).resolve().parents[2] / "upstream")) / "paper3_hongkong_zeus"
REPO = P3.parent
SVC = REPO / "_sandbox" / "2026-10-31-sim-service"
TABLES = P3 / "tables"
if str(SVC) not in sys.path:
    sys.path.insert(0, str(SVC))

from zs import city_nexus_engine as CNE  # noqa: E402


def _resolve_city_scenarios() -> dict[str, dict[str, str]]:
    """Resolve representative L3 and L5 scenario IDs dynamically from disk."""
    out: dict[str, dict[str, str]] = {}
    for cid, fallback_l3, fallback_l5 in [
        ("hongkong", "c20261117hk-tccompound-L3", "c20261117hk-tccompound-L5"),
        ("london", "c20261118ldn-tccompound-L3", "c20261118ldn-tccompound-L5"),
    ]:
        out[cid] = {"L3": fallback_l3, "L5": fallback_l5}
    # For Tokyo, pick both L3 flood with active road blockage (0fb6ea284b81) and L3 compound chain
    out["tokyo"] = {
        "L3": "0fb6ea284b81",
        "L5": "25adfd17075f",
    }
    return out


def run_exp5_diurnal_pop_load(scens: dict[str, dict[str, str]]) -> pd.DataFrame:
    rows = []
    for cid, smap in scens.items():
        for sev_label, sid in smap.items():
            for dt_c in (0.0, 4.0):
                res = CNE.evaluate_diurnal_pop_load(
                    cid, scenario_id=sid, day_type="weekday", attack_hour=14, thermal_surge_c=dt_c, root=REPO
                )
                for reg in res["regimes"]:
                    if reg["regime"].startswith("custom_"):
                        continue
                    rows.append({
                        "city": cid,
                        "ucdb_id": res["ucdb_id"],
                        "severity": sev_label,
                        "scenario_id": res["scenario_id"],
                        "thermal_surge_c": dt_c,
                        "regime": reg["regime"],
                        "hour": reg["hour"],
                        "total_bldg_occupants": reg["total_bldg_occupants"],
                        "in_transit_commuters": reg["in_transit_commuters"],
                        "trapped_commuters_est": reg["trapped_commuters_est"],
                        "affected_residential_pop": reg["affected_residential_pop"],
                        "affected_workplace_cbd_pop": reg["affected_workplace_cbd_pop"],
                        "total_load_mw": reg["total_load_mw"],
                        "shed_load_mw": reg["shed_load_mw"],
                        "shed_share_pct": reg["shed_share_pct"],
                        "road_blocked_share_d0": res["road_blocked_share_d0"],
                        "calibrated": False,
                        "independent_historical_validation": False,
                    })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "v4_exp5_diurnal_pop_load_attack_time.csv", index=False)
    return df


def run_exp6_hourly_microgrid_72h(scens: dict[str, dict[str, str]]) -> pd.DataFrame:
    rows = []
    for cid, smap in scens.items():
        for sev_label, sid in smap.items():
            res = CNE.evaluate_hourly_microgrid_72h(cid, scenario_id=sid, k=2, root=REPO)
            summary_by_pid = {p["portfolio"]: p for p in res["portfolios"]}
            for pid, traj in res["trajectories"].items():
                kp = summary_by_pid[pid]
                for pt in traj:
                    rows.append({
                        "city": cid,
                        "ucdb_id": res["ucdb_id"],
                        "severity": sev_label,
                        "scenario_id": res["scenario_id"],
                        "portfolio": pid,
                        "hour": pt["hour"],
                        "crit_load_mw": pt["crit_load_mw"],
                        "grid_mw": pt["grid_mw"],
                        "pv_mw": pt["pv_mw"],
                        "bess_mw": pt["bess_mw"],
                        "diesel_mw": pt["diesel_mw"],
                        "unserved_mw": pt["unserved_mw"],
                        "bess_soc": pt["bess_soc"],
                        "critical_load_served_pct": kp["critical_load_served_pct"],
                        "lifeline_continuity_ge85pct_hours_pct": kp["lifeline_continuity_ge85pct_hours_pct"],
                        "eens_72h_mwh": kp["eens_72h_mwh"],
                        "survivable_pv_mw_dc": kp["survivable_pv_mw_dc"],
                        "calibrated": False,
                        "independent_historical_validation": False,
                    })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "v4_exp6_hourly_72h_microgrid_bess_balance.csv", index=False)
    return df


def run_exp7_synthetic_feeder_dynamic_leontief(scens: dict[str, dict[str, str]]) -> pd.DataFrame:
    rows = []
    for cid, smap in scens.items():
        for sev_label, sid in smap.items():
            for k_val in (1, 2):
                res = CNE.evaluate_synthetic_feeder_and_dynamic_cascade(cid, scenario_id=sid, k=k_val, root=REPO)
                ft = res["feeder_topology"]
                dc = res["dynamic_clearance_dijkstra"]
                lg = res["matrix_leontief_ghosh"]
                rows.append({
                    "city": cid,
                    "ucdb_id": res["ucdb_id"],
                    "severity": sev_label,
                    "scenario_id": res["scenario_id"],
                    "k": k_val,
                    "feeder_basis": ft["basis"],
                    "n_power_substations": ft["n_power_substations"],
                    "euclidean_median_km": ft["euclidean_median_km"],
                    "road_feeder_k1_median_km": ft["road_feeder_k1_median_km"],
                    "road_feeder_k2_backup_km": ft["road_feeder_k2_backup_km"],
                    "road_detour_tortuosity": ft["road_detour_tortuosity"],
                    "day0_road_accessibility": dc["day0_road_accessibility"],
                    "t95_static_peak_days": dc["t95_static_peak_days"],
                    "t95_dynamic_clearance_days": dc["t95_dynamic_clearance_days"],
                    "t95_bias_reduction_days": dc["t95_bias_reduction_days"],
                    "t95_bias_reduction_pct": dc["t95_bias_reduction_pct"],
                    "spectral_radius_A": lg["spectral_radius_A"],
                    "m0_indirect_usd_m": lg["m0_indirect_usd_m"],
                    "m1_indirect_usd_m": lg["m1_indirect_usd_m"],
                    "m2_indirect_usd_m": lg["m2_indirect_usd_m"],
                    "ghosh_supply_m2_usd_m": lg["ghosh_supply_m2_usd_m"],
                    "cascade_amp_m2_vs_m0": lg["cascade_amp_m2_vs_m0"],
                    "top_bottleneck_sector": lg["top_bottleneck_sector"],
                    "calibrated": False,
                    "independent_historical_validation": False,
                })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "v4_exp7_synthetic_feeder_dynamic_leontief.csv", index=False)
    return df


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    scens = _resolve_city_scenarios()
    d5 = run_exp5_diurnal_pop_load(scens)
    d6 = run_exp6_hourly_microgrid_72h(scens)
    d7 = run_exp7_synthetic_feeder_dynamic_leontief(scens)
    print(f"Generated V4 Exp 5-7 tables: exp5={len(d5)} rows, exp6={len(d6)} rows, exp7={len(d7)} rows")
    print("\n--- EXP5 summary (+0C) ---")
    print(d5[d5["thermal_surge_c"] == 0.0][["city", "severity", "regime", "trapped_commuters_est", "affected_workplace_cbd_pop", "shed_load_mw", "shed_share_pct"]].to_string(index=False))
    print("\n--- EXP6 summary (L3 & L5) ---")
    print(d6[d6["hour"] == 0][["city", "severity", "portfolio", "survivable_pv_mw_dc", "critical_load_served_pct", "lifeline_continuity_ge85pct_hours_pct", "eens_72h_mwh"]].to_string(index=False))
    print("\n--- EXP7 summary ---")
    print(d7[["city", "severity", "k", "euclidean_median_km", "road_feeder_k1_median_km", "t95_static_peak_days", "t95_dynamic_clearance_days", "t95_bias_reduction_pct", "m0_indirect_usd_m", "m2_indirect_usd_m", "cascade_amp_m2_vs_m0"]].to_string(index=False))


if __name__ == "__main__":
    main()
