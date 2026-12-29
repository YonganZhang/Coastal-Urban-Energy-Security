"""V4 Core Research Study (Worker #3 / team-1187 Exclusive):
Urban Tri-Foundation x Energy Tri-Port x Resilience Tri-Capacity
Twin-City Cross-Benchmark: Hong Kong (u11185, 18 districts) vs London (u5816, 33 boroughs).

Strictly honors Paper 3 HK empirical & provenance contracts:
- Does NOT fabricate calibrated claims; every cross-city conditional simulation carries calibrated=False
  and independent_historical_validation=False.
- Consumes frozen HK outputs (site/data/hongkong/ + paper3_hongkong_zeus/tables/) and London dashboard outputs
  (site/data/london/) to produce v4_exp1..4 CSV tables under paper3_hongkong_zeus/tables/.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
from shapely.prepared import prep

HERE = Path(__file__).resolve().parent
import os
P3 = Path(os.environ.get("CUET_DATA_ROOT", Path(__file__).resolve().parents[2] / "upstream")) / "paper3_hongkong_zeus"
REPO = P3.parent
SITE_DATA = REPO / "_sandbox" / "2026-10-28-earth-dashboard" / "site" / "data"
HK_DATA = SITE_DATA / "hongkong"
LDN_DATA = SITE_DATA / "london"
TABLES = P3 / "tables"

# Verified annual electricity demand controls:
# - Hong Kong: EMSD Energy End-use Data 2025 Tables 03-06 (2023 sum = 163,898 TJ = 45,527.22 GWh/yr)
# - London: GLA LEGGI 2022 Greater London total electricity consumption = 34,642.0 GWh/yr
ANNUAL_ELEC_GWH = {
    "Hong Kong": 163898.0 / 3.6,
    "London": 34642.0,
}

# Verified Operator / DNO License Territory Maps:
# - HK Island 4 districts -> HKEI (underground mesh); Kowloon & New Territories 14 districts -> CLP
HK_OPERATOR_MAP = {
    "CW": ("HKEI", "Hong Kong Island interconnected 275/132/22/11 kV underground cable mesh"),
    "WC": ("HKEI", "Hong Kong Island interconnected 275/132/22/11 kV underground cable mesh"),
    "EST": ("HKEI", "Hong Kong Island interconnected 275/132/22/11 kV underground cable mesh"),
    "STH": ("HKEI", "Hong Kong Island interconnected 275/132/22/11 kV underground cable mesh (incl. Ap Lei Chau link to Lamma)"),
    "YTM": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "SSP": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "KLC": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "WTS": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "KT": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "KC": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "TW": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "TM": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "YL": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "NTH": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "TP": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "ST": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "SK": ("CLP", "Kowloon & New Territories 400/132/11 kV transmission + radial/mesh distribution"),
    "ILD": ("CLP", "CLP primary supply on Lantau/outlying islands (Lamma Island fed by HKEI; boundary island caveat)"),
}

# - London 33 boroughs -> GLA/Ofgem primary DNO territories (UKPN-LPN, UKPN-EPN, UKPN-SPN, SSEN-SEPD).
#   Outer-borough postcode fringes share secondary overlaps per GLA infrastructure mapping.
LDN_OPERATOR_MAP = {
    "LDN06": ("UKPN-LPN", "Inner & Central London interconnected 132/33/11 kV underground mesh"),
    "LDN07": ("UKPN-LPN", "Inner & Central London interconnected 132/33/11 kV underground mesh"),
    "LDN08": ("UKPN-LPN", "Inner & Central London interconnected 132/33/11 kV underground mesh"),
    "LDN12": ("UKPN-LPN", "Inner & Central London interconnected mesh (SE border overlaps UKPN-SPN)"),
    "LDN13": ("UKPN-LPN", "Inner & Central London interconnected 132/33/11 kV underground mesh"),
    "LDN14": ("UKPN-LPN", "Inner & Central London interconnected mesh (W border overlaps SSEN-SEPD)"),
    "LDN20": ("UKPN-LPN", "Inner & Central London interconnected 132/33/11 kV underground mesh"),
    "LDN21": ("UKPN-LPN", "Inner & Central London interconnected 132/33/11 kV underground mesh"),
    "LDN23": ("UKPN-LPN", "Inner & Central London interconnected 132/33/11 kV underground mesh"),
    "LDN24": ("UKPN-LPN", "Inner & Central London interconnected mesh (S border overlaps UKPN-SPN)"),
    "LDN25": ("UKPN-LPN", "Inner & Central London interconnected mesh (SW border overlaps UKPN-SPN)"),
    "LDN26": ("UKPN-LPN", "Inner & Central London interconnected mesh (E border overlaps UKPN-EPN)"),
    "LDN29": ("UKPN-LPN", "Inner & Central London interconnected 132/33/11 kV underground mesh"),
    "LDN31": ("UKPN-LPN", "Inner & Central London interconnected 132/33/11 kV underground mesh"),
    "LDN33": ("UKPN-LPN", "Inner & Central London interconnected 132/33/11 kV underground mesh"),
    "LDN01": ("UKPN-EPN", "North & Outer East London overhead/underground mixed feeders (W overlaps UKPN-LPN)"),
    "LDN02": ("UKPN-EPN", "North & Outer East London overhead/underground mixed feeders"),
    "LDN04": ("UKPN-EPN", "North-West London mixed feeders (overlaps UKPN-LPN and SSEN-SEPD)"),
    "LDN11": ("UKPN-EPN", "North & Outer East London overhead/underground mixed feeders"),
    "LDN15": ("UKPN-EPN", "North London mixed feeders (S overlaps UKPN-LPN)"),
    "LDN16": ("UKPN-EPN", "Outer North-West London mixed feeders (W overlaps SSEN-SEPD)"),
    "LDN17": ("UKPN-EPN", "Outer East London / Essex corridor overhead & underground feeders"),
    "LDN27": ("UKPN-EPN", "Outer North-East London mixed feeders (SW overlaps UKPN-LPN)"),
    "LDN32": ("UKPN-EPN", "North-East London mixed feeders (S overlaps UKPN-LPN)"),
    "LDN03": ("UKPN-SPN", "South-East London / Kent corridor mixed feeders (NW overlaps UKPN-LPN)"),
    "LDN05": ("UKPN-SPN", "Outer South-East London suburban/semi-rural feeders"),
    "LDN09": ("UKPN-SPN", "South London suburban/radial feeders"),
    "LDN22": ("UKPN-SPN", "South-West London feeders (W overlaps UKPN-SEPD/SPN)"),
    "LDN28": ("UKPN-SPN", "South-West London feeders (N/W overlaps SSEN-SEPD)"),
    "LDN30": ("UKPN-SPN", "Outer South London feeders"),
    "LDN10": ("SSEN-SEPD", "Outer West London M4 / Park Royal corridor (capacity-constrained data-centre hub)"),
    "LDN18": ("SSEN-SEPD", "Outer West London Heathrow / Hillingdon DNO territory"),
    "LDN19": ("SSEN-SEPD", "Outer West London Hounslow DNO territory (E overlaps UKPN-LPN/SPN)"),
}

# Published macro & ONS / C&SD IO service-sector dependency context
ONS_LONDON_IO_CONTEXT = {
    "FIN": {"gva_share": 0.112, "power_dep": 0.85, "transport_dep": 0.15},
    "PRO": {"gva_share": 0.138, "power_dep": 0.65, "transport_dep": 0.30},
    "ICT": {"gva_share": 0.105, "power_dep": 0.90, "transport_dep": 0.10},
    "TRD": {"gva_share": 0.125, "power_dep": 0.55, "transport_dep": 0.85},
    "PUB": {"gva_share": 0.165, "power_dep": 0.50, "transport_dep": 0.75},
    "TRA": {"gva_share": 0.085, "power_dep": 0.70, "transport_dep": 0.95},
    "CON": {"gva_share": 0.062, "power_dep": 0.35, "transport_dep": 0.70},
    "UTL": {"gva_share": 0.048, "power_dep": 0.45, "transport_dep": 0.35},
    "OTHER": {"gva_share": 0.160, "power_dep": 0.40, "transport_dep": 0.45},
}


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _resolve_svc_dir(city_dir: Path, short_or_id: str, is_chain: bool = False) -> Path:
    if is_chain:
        return city_dir / "svc" / "chains" / short_or_id
    svc = city_dir / "svc"
    exact = svc / short_or_id
    if exact.exists():
        return exact
    matches = [d for d in svc.iterdir() if d.is_dir() and d.name != "chains" and d.name.startswith(short_or_id)]
    if not matches:
        raise FileNotFoundError(f"Missing svc dir for {short_or_id} under {svc}")
    return matches[0]


def _unpack_bld_centroids_and_loss(city_dir: Path, scenario_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read building lon/lat, use code, and scenario loss_ratio from binary tiles + derived loss_ratio_u8."""
    # Faster lookup from ladder or derived/loss_ratio_u8.bin.gz + bld tiles
    meta = _load_json(city_dir / "buildings.json")
    n = int(meta["count"])
    lon0, lat0 = meta.get("origin", [0, 0]) if isinstance(meta.get("origin"), list) else (0, 0)
    tm = _load_json(city_dir / "terrain.json")
    ol, oa = tm["origin"]["lon"], tm["origin"]["lat"]
    kx, ky = tm["origin"].get("kx", math.cos(math.radians(oa)) * 111320.0), tm["origin"].get("ky", 110574.0)

    import struct
    use_arr = np.zeros(n, dtype=np.uint8)
    h_arr = np.zeros(n, dtype=np.float32)
    lon_arr = np.zeros(n, dtype=np.float64)
    lat_arr = np.zeros(n, dtype=np.float64)
    fp_arr = np.zeros(n, dtype=np.float32)

    for tf in sorted((city_dir / "bld").glob("*.bin.gz")):
        raw = gzip.decompress(tf.read_bytes())
        nb, _, _, _ = struct.unpack_from("<4I", raw, 0)
        if nb == 0:
            continue
        off = 16

        def take(dt, cnt):
            nonlocal off
            arr = np.frombuffer(raw, dtype=dt, count=cnt, offset=off)
            off = ((off + cnt * np.dtype(dt).itemsize) + 3) & ~3
            return arr

        rows = take(np.uint32, nb)
        _ = take(np.uint16, nb)
        _ = take(np.uint16, nb)
        _ = take(np.float32, nb)
        h_ = take(np.float32, nb)
        cx_ = take(np.float32, nb)
        cz_ = take(np.float32, nb)
        _ = take(np.float32, nb)
        _ = take(np.float32, nb)
        attr_ = take(np.uint8, nb * 24).reshape(nb, 24)
        lon_arr[rows] = ol + cx_ / kx
        lat_arr[rows] = oa - cz_ / ky
        h_arr[rows] = h_
        use_arr[rows] = attr_[:, 0]
        fp16 = attr_[:, 18].astype(np.uint16) | (attr_[:, 19].astype(np.uint16) << 8)
        fp_arr[rows] = np.maximum(fp16.astype(np.float32), 20.0)

    lr_path = scenario_dir / "derived" / "loss_ratio_u8.bin.gz"
    if not lr_path.exists():
        lr_path = scenario_dir / "composite_u8.bin.gz"
    u8 = np.frombuffer(gzip.decompress(lr_path.read_bytes()), dtype=np.uint8)
    lr = (u8.astype(np.float64) / 255.0) ** 2
    return lon_arr, lat_arr, np.stack([h_arr, fp_arr, use_arr.astype(np.float32), lr], axis=1)


def exp1_pv_hazard_screening(hk_geom, ldn_geom) -> pd.DataFrame:
    """Exp 1: Upstream Solar PV (Rooftop + Reservoir Floating PV) x Multi-Hazard Screening Matrix."""
    rows = []
    # Curated + data-derived reservoir/PV anchor sites for HK & London
    specs = [
        ("Hong Kong", "u11185-hk", HK_DATA, hk_geom, [
            ("HK_FPV_PloverCove", "reservoir_fpv", 114.253, 22.463, 12.16, 4.5, "Plover Cove Reservoir (WSD FPV candidate)"),
            ("HK_FPV_HighIsland", "reservoir_fpv", 114.349, 22.369, 6.86, 4.0, "High Island Reservoir (WSD FPV candidate)"),
            ("HK_FPV_TaiLamChung", "reservoir_fpv", 114.027, 22.384, 2.02, 2.5, "Tai Lam Chung Reservoir (WSD FPV candidate)"),
            ("HK_RTPV_KowloonUrban", "urban_rooftop_pv", 114.170, 22.315, 1.85, 8.2, "Kowloon High-Density Rooftop PV Cluster"),
            ("HK_RTPV_NewTerritoriesInd", "industrial_rooftop_pv", 114.015, 22.445, 2.40, 12.5, "Yuen Long / Tuen Mun Industrial Rooftop PV"),
        ]),
        ("London", "u5816-london", LDN_DATA, ldn_geom, [
            ("LDN_FPV_QueenMary", "reservoir_fpv", -0.4645, 51.4148, 2.86, 14.0, "Queen Mary Reservoir (Thames Water FPV candidate)"),
            ("LDN_FPV_KingGeorgeV", "reservoir_fpv", -0.0155, 51.6488, 1.71, 18.0, "King George V Reservoir (Lea Valley FPV candidate)"),
            ("LDN_FPV_WilliamGirling", "reservoir_fpv", -0.0205, 51.6305, 1.36, 17.5, "William Girling Reservoir (Lea Valley FPV candidate)"),
            ("LDN_RTPV_CityCanary", "urban_rooftop_pv", -0.0550, 51.5100, 2.10, 11.0, "City & Canary Wharf Commercial Rooftop PV"),
            ("LDN_RTPV_OuterResidential", "industrial_rooftop_pv", -0.2800, 51.5350, 3.20, 22.0, "West London Park Royal / Residential Rooftop PV"),
        ]),
    ]

    for city_name, wm_id, cdir, (blon, blat, bdat), sites in specs:
        pins = _load_json(cdir / "level-pins.json")
        # Evaluate across L3 (RP100) and L5 (RP1000) wind, pluvial, storm_surge
        for hz in ("typhoon_wind", "pluvial_flood", "storm_surge"):
            for lv_idx, lv_lab in [(2, "L3_RP100"), (4, "L5_RP1000")]:
                sid = pins["hazards"][hz][lv_idx]
                sdir = _resolve_svc_dir(cdir, sid)
                lr_u8 = np.frombuffer(gzip.decompress((sdir / "derived/loss_ratio_u8.bin.gz").read_bytes()), dtype=np.uint8)
                lr = (lr_u8.astype(np.float64) / 255.0) ** 2
                solar_meta = _load_json(cdir / "solar/meta.json")
                ghi_proxy = 1720.0 if city_name == "Hong Kong" else 1080.0  # kWh/m2/yr clear/climatology proxy

                for site_id, pv_type, slo, sla, area_km2, elev_m, desc in sites:
                    d_deg = np.hypot(blon - slo, blat - sla)
                    near = np.argsort(d_deg)[:250]
                    loc_lr = float(np.mean(lr[near]))
                    # Rooftop fraction (~12% rooftop, ~8% FPV surface ratio)
                    cov_share = 0.08 if "fpv" in pv_type else 0.14
                    dc_mw = round(area_km2 * cov_share * 145.0, 2)
                    # Hazard exposure penalty coefficient on PV array structural/inverter availability
                    if hz == "typhoon_wind":
                        derate = min(0.75, loc_lr * (2.6 if "fpv" in pv_type else 3.2))
                    elif hz == "storm_surge":
                        # High-elevation HK reservoirs immune to storm surge; low-elevation rooftops/estuary vulnerable
                        derate = 0.0 if ("fpv" in pv_type and elev_m >= 20.0) else min(0.82, loc_lr * 3.4 * math.exp(-max(0.0, elev_m - 6.0) / 12.0))
                    else:
                        derate = min(0.60, loc_lr * (1.2 if "fpv" in pv_type else 2.2))

                    # Screening verdict per user's V4 intuition: reject/flag highest hazard-exposed assets for siting
                    pv_hazard_suitability = round(max(0.0, 1.0 - derate) * (ghi_proxy / 1720.0), 4)
                    flag = "REJECT_HIGH_HAZARD" if derate >= 0.35 else ("CONDITIONAL_HARDEN" if derate >= 0.15 else "SUITABLE")
                    rows.append({
                        "city": city_name,
                        "world_model": wm_id,
                        "site_id": site_id,
                        "pv_type": pv_type,
                        "description": desc,
                        "lon": slo,
                        "lat": sla,
                        "elevation_m": elev_m,
                        "candidate_area_km2": area_km2,
                        "est_capacity_mw_dc": dc_mw,
                        "est_annual_yield_gwh": round(dc_mw * (ghi_proxy / 1000.0) * 0.80, 2),
                        "hazard": hz,
                        "severity": lv_lab,
                        "local_bldg_loss_ratio": round(loc_lr, 5),
                        "pv_derating_fraction": round(derate, 4),
                        "survivable_mw_dc": round(dc_mw * (1.0 - derate), 2),
                        "pv_hazard_suitability_idx": pv_hazard_suitability,
                        "screening_verdict": flag,
                        "calibrated": False,
                        "independent_historical_validation": False,
                    })
    return pd.DataFrame(rows)


def _eens_mwh(avail_5pts: list[float] | np.ndarray, daily_gwh: float) -> float:
    """Trapezoidal EENS proxy (MWh) across [0, 1, 7, 30, 90] days."""
    days = np.array([0.0, 1.0, 7.0, 30.0, 90.0], dtype=np.float64)
    deficit = np.clip(1.0 - np.asarray(avail_5pts, dtype=np.float64), 0.0, 1.0)
    def_days = float(np.sum(0.5 * (deficit[:-1] + deficit[1:]) * np.diff(days)))
    return round(def_days * daily_gwh * 1000.0, 2)


def _t95_hours(avail_5pts: list[float] | np.ndarray) -> float:
    """Linear-interpolated restoration time to >=95% functionality in hours."""
    days = np.array([0.0, 1.0, 7.0, 30.0, 90.0], dtype=np.float64)
    vals = np.asarray(avail_5pts, dtype=np.float64)
    if vals[0] >= 0.95:
        return 0.0
    if (vals >= 0.95).any():
        return round(float(np.interp(0.95, vals, days) * 24.0), 2)
    return 2160.0


def _assign_points_to_wards(pts_lon: np.ndarray, pts_lat: np.ndarray, admin_geojson: Path) -> list[str]:
    """Assign each point to an admin ward code via shapely polygon containment with nearest fallback."""
    gj = _load_json(admin_geojson)
    polys = [(feat["properties"]["code"], shape(feat["geometry"])) for feat in gj["features"]]
    preps = [(code, prep(geom), geom.centroid) for code, geom in polys]
    out: list[str] = []
    for lo, la in zip(pts_lon, pts_lat):
        pt = Point(float(lo), float(la))
        hit = None
        for code, pg, _ in preps:
            if pg.covers(pt):
                hit = code
                break
        if hit is None:
            best_d = 1e18
            for code, _, ctr in preps:
                d = (lo - ctr.x) ** 2 + (la - ctr.y) ** 2
                if d < best_d:
                    best_d = d
                    hit = code
        out.append(hit)
    return out


def exp2_tri_port_dynamic_response() -> pd.DataFrame:
    """Exp 2: Upstream x Midstream x Downstream M0/M1/M2 amplification across L1-L5 & compound chains."""
    rows = []
    for city_name, cdir in [("Hong Kong", HK_DATA), ("London", LDN_DATA)]:
        pins = _load_json(cdir / "level-pins.json")
        daily_gwh = ANNUAL_ELEC_GWH[city_name] / 365.0
        scenarios = [(hz, lv_i + 1, pins["hazards"][hz][lv_i], False)
                     for hz in ("typhoon_wind", "pluvial_flood", "storm_surge", "earthquake")
                     for lv_i in range(5)]
        scenarios += [(ck, lv_i + 1, pins["compound"][ck][lv_i], True)
                      for ck in ("typhoon_compound", "quake_tsunami_fire")
                      for lv_i in range(5)]

        for hz, lv, sid, is_c in scenarios:
            sdir = _resolve_svc_dir(cdir, sid, is_chain=is_c)
            cq = _load_json(sdir / "post" / "consequences" / "consequences.json")
            cp = _load_json(sdir / "post" / "coupling.json")
            m0 = cp["models"]["M0"]
            m1 = cp["models"]["M1"]
            m2 = cp["models"]["M2"]
            p0 = m0["sector_functionality"]["power"]
            p2 = m2["sector_functionality"]["power"]
            wa2 = m2["sector_functionality"]["water"]
            tc2 = m2["sector_functionality"]["telecom"]

            m0_ind = float(m0["indirect_usd"])
            m1_ind = float(m1["indirect_usd"])
            m2_ind = float(m2["indirect_usd"])
            amp_m2_m0 = round(m2_ind / max(m0_ind, 1.0), 4)
            k2_p = cp["by_k"]["2"]["models"]["M2"]["sector_functionality"]["power"]
            io_d0 = float(m2.get("io", {}).get("output_loss_share", [0.0])[0])
            rows.append({
                "city": city_name,
                "hazard": hz,
                "level": lv,
                "is_compound": is_c,
                "direct_loss_usd_m": round(cq["headline"]["direct_usd"] / 1e6, 2),
                "m0_indirect_usd_m": round(m0_ind / 1e6, 2),
                "m1_indirect_usd_m": round(m1_ind / 1e6, 2),
                "m2_indirect_usd_m": round(m2_ind / 1e6, 2),
                "cascade_amplification_m2_vs_m0": amp_m2_m0,
                "io_output_loss_share_d0": round(io_d0, 5),
                "eens_mwh_m2_k1": _eens_mwh(p2, daily_gwh),
                "eens_mwh_m2_k2": _eens_mwh(k2_p, daily_gwh),
                "t95_power_h_m2_k1": _t95_hours(p2),
                "t95_power_h_m2_k2": _t95_hours(k2_p),
                "upstream_power_d0_m0": round(p0[0], 4),
                "upstream_power_d0_m2_k1": round(p2[0], 4),
                "upstream_power_d0_m2_k2": round(float(k2_p[0]), 4),
                "midstream_water_d0_m2": round(wa2[0], 4),
                "midstream_telecom_d0_m2": round(tc2[0], 4),
                "midstream_road_open_pct_d0": round(cq["transport"]["roads"]["open_pct"][0], 2),
                "hospital_mean_delay_min": round(cq["transport"]["access"]["hospital"]["mean_increase_min_both"], 2),
                "displaced_pop_d0": round(cq["headline"]["displaced_day0"], 1),
                "io_basis": "London ONS/GLA regional GVA top-affected IO" if city_name == "London" else "HK C&SD / EMSD DIIM IO proxy",
                "calibrated": False,
                "independent_historical_validation": False,
            })
    return pd.DataFrame(rows)


def exp3_capacities_and_phase_diagram() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exp 3: Three Resilience Capacities (Absorption / Response / Restoration) & Cascade Stalling Phase Diagram."""
    phase_rows = []
    cap_rows = []

    for city_name, cdir in [("Hong Kong", HK_DATA), ("London", LDN_DATA)]:
        pins = _load_json(cdir / "level-pins.json")
        # Phase diagram across compound + single hazards L1..L5 comparing k=1 vs k=2 redundancy
        for ck in ("typhoon_compound", "quake_fire", "quake_tsunami_fire"):
            for lv_i in range(5):
                lv = lv_i + 1
                sid = pins["compound"][ck][lv_i]
                sdir = _resolve_svc_dir(cdir, sid, is_chain=True)
                cp = _load_json(sdir / "post" / "coupling.json")
                cq = _load_json(sdir / "post" / "consequences" / "consequences.json")

                for k_str, k_node in [("k=1", cp), ("k=2", cp["by_k"]["2"])]:
                    m0_p = np.array(k_node["models"]["M0"]["sector_functionality"]["power"], dtype=float)
                    m2_p = np.array(k_node["models"]["M2"]["sector_functionality"]["power"], dtype=float)
                    # Days = [0, 1, 7, 30, 90] -> Absorption depth, Response plateau deficit, Restoration time to 95%
                    e_abs_depth = round(1.0 - float(m2_p[0]), 4)
                    resp_stall_d1_d7 = round(float(max(0.0, (1.0 - m2_p[1]) - (1.0 - m0_p[1])) + (1.0 - m2_p[2])), 4)
                    # Interpolate T95 days along [0, 1, 7, 30, 90]
                    days = np.array([0.0, 1.0, 7.0, 30.0, 90.0])
                    if m2_p[0] >= 0.95:
                        t95_d = 0.0
                    elif (m2_p >= 0.95).any():
                        t95_d = float(np.interp(0.95, m2_p, days))
                    else:
                        t95_d = 90.0
                    # Regime label for phase diagram
                    road_block_pct = 100.0 - float(cq["transport"]["roads"]["open_pct"][0])
                    mode_ii_share = float(k_node["models"]["M2"]["mode_attribution"]["II"]["snapshot"][0])
                    regime = "STALLED_CASCADE_REGIME" if (e_abs_depth >= 0.12 or resp_stall_d1_d7 >= 0.05) else ("DELAYED_COUPLING" if e_abs_depth >= 0.04 else "ELASTIC_ABSORPTION")
                    phase_rows.append({
                        "city": city_name,
                        "chain_kind": ck,
                        "level": lv,
                        "redundancy": k_str,
                        "absorption_deficit_d0": e_abs_depth,
                        "response_stalling_idx": resp_stall_d1_d7,
                        "restoration_t95_days": round(t95_d, 2),
                        "road_blockage_pct_d0": round(road_block_pct, 2),
                        "mode_ii_cascade_gap": round(mode_ii_share, 4),
                        "m2_indirect_usd_m": round(k_node["models"]["M2"]["indirect_usd"] / 1e6, 2),
                        "phase_regime": regime,
                        "calibrated": False,
                    })

        # Borough / District Tri-Capacity Decomposition + Spatial Operator / Facility Assignment
        base_r = _load_json(cdir / "resilience/base.json")
        tl_r = _load_json(cdir / "resilience/timeline_typhoon-compound-L3.json")
        ward_b = base_r["levels"]["ward"]
        ward_t = tl_r["levels"]["ward"]
        summ = _load_json(cdir / "assets/summary.json")
        w_meta_map = {w["code"]: w for w in summ["wards"]}

        wind3_sid = pins["hazards"]["typhoon_wind"][2]
        wind3_cp = _load_json(_resolve_svc_dir(cdir, wind3_sid) / "post" / "coupling.json")
        fac_k1 = wind3_cp["models"]["M2"]["facilities"]
        fac_k2 = wind3_cp["by_k"]["2"]["models"]["M2"]["facilities"]
        admin_path = cdir / "admin" / ("hongkong_admin.geojson" if city_name == "Hong Kong" else "london_admin.geojson")
        gj = _load_json(admin_path)
        ward_geoms = {ft["properties"]["code"]: shape(ft["geometry"]) for ft in gj["features"]}

        fac_lons = np.array([float(f["lon"]) for f in fac_k1])
        fac_lats = np.array([float(f["lat"]) for f in fac_k1])
        fac_wards = _assign_points_to_wards(fac_lons, fac_lats, admin_path)

        pwr_indices = [idx for idx, f in enumerate(fac_k1) if f["sector"] == "power"]
        pwr_lons = np.array([float(fac_k1[idx]["lon"]) for idx in pwr_indices])
        pwr_lats = np.array([float(fac_k1[idx]["lat"]) for idx in pwr_indices])
        total_city_stock = max(float(summ["overview"]["value"]), 1.0)
        daily_city_gwh = ANNUAL_ELEC_GWH[city_name] / 365.0
        op_map = HK_OPERATOR_MAP if city_name == "Hong Kong" else LDN_OPERATOR_MAP

        # Find frame 0 (pre), peak drop frame (frame 6 = storm peak), and post Day 7 (frame 9)
        for i_w, wcode in enumerate(ward_b["id"]):
            wm = w_meta_map.get(wcode, {})
            abs_pre = float(ward_b["cap_abs"][i_w])
            resp_pre = float(ward_b["cap_resp"][i_w])
            rest_pre = float(ward_b["cap_rest"][i_w])
            abs_pk = float(ward_t["cap_abs"][6][i_w])
            resp_pk = float(ward_t["cap_resp"][6][i_w])
            rest_d7 = float(ward_t["cap_rest"][9][i_w])

            op_name, op_desc = op_map.get(wcode, ("UNKNOWN", ""))
            # Exact power facilities inside ward boundary vs nearest-3 fallback
            in_ward_all = [idx for idx, wc in enumerate(fac_wards) if wc == wcode]
            in_ward_pwr = [idx for idx in pwr_indices if fac_wards[idx] == wcode]
            ctr = ward_geoms[wcode].centroid
            cos_lat = math.cos(math.radians(ctr.y))
            d_km = np.hypot((pwr_lons - ctr.x) * 111.32 * cos_lat, (pwr_lats - ctr.y) * 110.574)
            n_pwr_within_3p5km = int(np.sum(d_km <= 3.5))
            k2_mesh_cov_idx = min(1.0, n_pwr_within_3p5km / 3.0)

            sel_pwr = in_ward_pwr if in_ward_pwr else [pwr_indices[int(j)] for j in np.argsort(d_km)[:2]]
            traj_k1 = np.mean([fac_k1[idx]["f"] for idx in sel_pwr], axis=0)
            traj_k2 = np.mean([fac_k2[idx]["f"] for idx in sel_pwr], axis=0)
            stock_val = float(wm.get("value", 0.0))
            ward_daily_gwh = daily_city_gwh * (stock_val / total_city_stock)

            cap_rows.append({
                "city": city_name,
                "unit_code": wcode,
                "unit_name": ward_b["name"][i_w],
                "operator": op_name,
                "operator_topology_note": op_desc,
                "area_km2": wm.get("area_km2"),
                "night_pop": wm.get("night"),
                "day_pop": wm.get("day"),
                "building_stock_usd_b": round(stock_val / 1e9, 2),
                "n_lifelines_in_unit": len(in_ward_all),
                "n_power_nodes_in_unit": len(in_ward_pwr),
                "power_nodes_within_3p5km": n_pwr_within_3p5km,
                "k2_mesh_density_idx": round(k2_mesh_cov_idx, 3),
                "l3_wind_power_d0_k1": round(float(traj_k1[0]), 4),
                "l3_wind_power_d0_k2": round(float(traj_k2[0]), 4),
                "l3_wind_eens_mwh_k1": _eens_mwh(traj_k1, ward_daily_gwh),
                "l3_wind_eens_mwh_k2": _eens_mwh(traj_k2, ward_daily_gwh),
                "l3_wind_t95_h_k1": _t95_hours(traj_k1),
                "abs_infra_idx": ward_b["abs_infra"][i_w],
                "resp_network_idx": ward_b["resp_network"][i_w],
                "resp_logistics_idx": ward_b["resp_logistics"][i_w],
                "rest_gov_idx": ward_b["rest_gov"][i_w],
                "cap_abs_pre": abs_pre,
                "cap_abs_storm_L3": abs_pk,
                "cap_abs_delta": round(abs_pk - abs_pre, 2),
                "cap_resp_pre": resp_pre,
                "cap_resp_storm_L3": resp_pk,
                "cap_resp_delta": round(resp_pk - resp_pre, 2),
                "cap_rest_pre": rest_pre,
                "cap_rest_day7": rest_d7,
                "calibrated": False,
            })
    return pd.DataFrame(phase_rows), pd.DataFrame(cap_rows)


def exp_operator_asymmetry(cap_df: pd.DataFrame) -> pd.DataFrame:
    """Operator & DNO Asymmetry Table across HK (HKEI vs CLP) and London (UKPN-LPN/EPN/SPN + SSEN-SEPD)."""
    op_meta = {
        ("Hong Kong", "HKEI"): ("Hong Kong Electric (HK Electric)", "99.9999% urban underground mesh; 0.5-1.1 unplanned CML/yr (2016-2024 published)"),
        ("Hong Kong", "CLP"): ("CLP Power Hong Kong", "Overhead 400kV/132kV + hybrid distribution; 1.48-10.29 3yr rolling CML/yr (Mangkhut/voltage dip exposed)"),
        ("London", "UKPN-LPN"): ("UK Power Networks — London Power Networks", "Central/Inner London 132/33/11kV underground cable mesh; Ofgem LPN reliability benchmark"),
        ("London", "UKPN-EPN"): ("UK Power Networks — Eastern Power Networks", "North/East London & East Anglia mixed underground/overhead feeders (Storm Eunice wind-tree exposed)"),
        ("London", "UKPN-SPN"): ("UK Power Networks — South Eastern Power Networks", "South/SE London & Kent/Surrey corridor radial/mixed feeders (Eunice / 1987 gale-exposed)"),
        ("London", "SSEN-SEPD"): ("SSEN — Southern Electric Power Distribution", "Outer West London M4/Heathrow corridor; severe capacity bottleneck from West London data centres"),
    }
    rows = []
    for (city_name, op), sub in cap_df.groupby(["city", "operator"], sort=False):
        full_name, ctxt = op_meta[(city_name, op)]
        k1_sum = float(sub["l3_wind_eens_mwh_k1"].sum())
        k2_sum = float(sub["l3_wind_eens_mwh_k2"].sum())
        rows.append({
            "city": city_name,
            "operator_code": op,
            "operator_full_name": full_name,
            "n_admin_units": int(len(sub)),
            "night_pop_m": round(float(sub["night_pop"].sum()) / 1e6, 2),
            "building_stock_usd_b": round(float(sub["building_stock_usd_b"].sum()), 2),
            "n_power_nodes_in_units": int(sub["n_power_nodes_in_unit"].sum()),
            "mean_power_nodes_within_3p5km": round(float(sub["power_nodes_within_3p5km"].mean()), 2),
            "mean_k2_mesh_density_idx": round(float(sub["k2_mesh_density_idx"].mean()), 3),
            "cap_abs_pre_mean": round(float(sub["cap_abs_pre"].mean()), 2),
            "cap_resp_pre_mean": round(float(sub["cap_resp_pre"].mean()), 2),
            "cap_rest_pre_mean": round(float(sub["cap_rest_pre"].mean()), 2),
            "l3_wind_power_d0_k1_mean": round(float(sub["l3_wind_power_d0_k1"].mean()), 4),
            "l3_wind_power_d0_k2_mean": round(float(sub["l3_wind_power_d0_k2"].mean()), 4),
            "l3_wind_eens_mwh_k1": round(k1_sum, 2),
            "l3_wind_eens_mwh_k2": round(k2_sum, 2),
            "eens_reduction_pct_k2_vs_k1": round(100.0 * (k1_sum - k2_sum) / max(k1_sum, 1e-6), 2),
            "l3_wind_t95_h_k1_mean": round(float(sub["l3_wind_t95_h_k1"].mean()), 2),
            "official_context": ctxt,
            "calibrated": False,
            "epistemic_note": "Primary DNO territory mapped at district/borough centroids; UKPN/SSEN outer postcode borders overlap per GLA infrastructure map",
        })
    order = ["HKEI", "CLP", "UKPN-LPN", "UKPN-EPN", "UKPN-SPN", "SSEN-SEPD"]
    df = pd.DataFrame(rows)
    df["_ord"] = df["operator_code"].map({k: i for i, k in enumerate(order)})
    return df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)


def exp_historical_events_benchmark(exp2_df: pd.DataFrame) -> pd.DataFrame:
    """12-Event HK + London Historical & Reference Benchmark Ledger with honest macro vs conditional simulation separation."""
    def lookup(city: str, hazard: str, level: int) -> pd.Series:
        m = exp2_df[(exp2_df["city"] == city) & (exp2_df["hazard"] == hazard) & (exp2_df["level"] == level)]
        if m.empty:
            raise KeyError(f"Missing scenario {city} {hazard} L{level}")
        return m.iloc[0]

    specs = [
        ("HK_EV01", "Hong Kong", "Super Typhoon Mangkhut", "2018-09-16", "typhoon_compound", 5,
         "HKO / CLP / HKEI / LegCo (2019)", "Tai Po Kau 4.71 mCD surge; >40,000 CLP outages; ~HKD 4.6B direct loss est. (Gov/Ins survey)",
         "Direct typhoon wind+surge compound tail stress proxy"),
        ("HK_EV02", "Hong Kong", "Super Typhoon Hato", "2017-08-23", "typhoon_compound", 4,
         "HKO / CLP / HK Gov", "Tsim Bei Tsui 4.56 mCD surge; regional coastal flooding & feeder trips",
         "Severe compound wind+surge stress proxy"),
        ("HK_EV03", "Hong Kong", "Super Typhoon Saola", "2023-09-01", "typhoon_wind", 4,
         "HKO / CLP / HKEI", "Tsim Bei Tsui 3.41 mCD; Signal No. 10; 1,500+ fallen trees blocking carriageways",
         "Extreme wind & road-tree blockage stress proxy"),
        ("HK_EV04", "Hong Kong", "Black Rainstorm (Ex-Haikui Trough)", "2023-09-07", "pluvial_flood", 5,
         "HKO / DSD / LegCo", "158.1 mm/h record hourly rainfall at HKO HQ; 628.8 mm 24h; MTR Wong Tai Sin flooded",
         "Extreme cloudburst pluvial+landslide flood proxy"),
        ("HK_EV05", "Hong Kong", "Yuen Long CLP Cable Bridge Fire", "2022-06-21", "typhoon_wind", 1,
         "EMSD / CLP Investigation Report", "~160,000 households in Yuen Long/Tin Shui Wai/Tuen Mun off supply up to 14h (2 hospitals/Telecom impacted)",
         "Baseline N-1 service-cascade stress context (NOT physical cable-bridge fire kernel)"),
        ("HK_EV06", "Hong Kong", "Typhoon Wanda (Historical Surge Benchmark)", "1962-09-01", "storm_surge", 5,
         "HKO Historical Surge DB", "5.40 mCD Tolo Harbour surge; historical coastal inundation benchmark before modern seawalls",
         "Worst-case coastal storm-surge benchmark"),
        ("LDN_EV07", "London", "Storm Eunice", "2022-02-18", "typhoon_wind", 4,
         "Met Office / Ofgem / E3C / UKPN", "1.7M GB homes >3min disruption; ~156,000 UKPN customers off supply at peak (1,800+ OHL faults); outer EPN/SPN exposed vs LPN mesh",
         "Mapped to London L4 regional windstorm field (ERA5 Storm Eunice anchored in env/)"),
        ("LDN_EV08", "London", "Storm Ciaran", "2023-11-02", "typhoon_wind", 3,
         "Met Office / ENA / UKPN", "Nearly 150,000 GB homes & businesses off supply at peak; Southern & SE England wind-tree faults",
         "Mapped to London L3 windstorm field (ERA5 Storm Ciaran anchored in env/)"),
        ("LDN_EV09", "London", "July 2021 London Cloudburst Flash Floods", "2021-07-12", "pluvial_flood", 4,
         "Thames Water / LFB / GLA (2021)", ">2,000 properties flooded; >1,700 LFB 999 calls; Whipps Cross Hospital basement power failure (~100 evacuated); Pudding Mill Lane DLR flooded",
         "Extreme short-duration urban pluvial flood proxy (L4)"),
        ("LDN_EV10", "London", "UK National Grid LFDD Blackout", "2019-08-09", "typhoon_wind", 1,
         "Ofgem / E3C / National Grid ESO (2020)", ">1 million customers disconnected (~45 min LFDD at 48.8 Hz); UKPN EPN & SPN premature reconnection £1.5M Ofgem redress; rail & hospital trips",
         "Baseline N-1 grid-service cascade context (NOT frequency-relay trip simulator)"),
        ("LDN_EV11", "London", "The Great Storm of 1987", "1987-10-16", "typhoon_wind", 5,
         "Met Office / ENA Historical Archive", "~1.4M premises (~4M people) lost power across London & SE England; 3,000 poles & 700 mi OHL snapped; up to 15d rural tail",
         "Extreme 100-to-1000yr extratropical windstorm tail stress (L5)"),
        ("LDN_EV12", "London", "Thames Valley & Tidal Surge Winter Floods", "2014-02-01", "storm_surge", 3,
         "Environment Agency / Thames Barrier Logs", "50 Thames Barrier closures in 2013/14 winter season protecting Greater London estuary assets",
         "Estuarine surge-defense & fluvial compound stress context (L3)"),
    ]

    rows = []
    for ev_id, city, name, dt, hz, lv, agency, pub_metric, proxy_note in specs:
        r = lookup(city, hz, lv)
        rows.append({
            "event_id": ev_id,
            "city": city,
            "event_name": name,
            "event_date": dt,
            "mapped_zeus_hazard": hz,
            "mapped_zeus_level": lv,
            "official_source_agency": agency,
            "published_macro_metric": pub_metric,
            "model_direct_loss_usd_m": r["direct_loss_usd_m"],
            "model_m0_indirect_usd_m": r["m0_indirect_usd_m"],
            "model_m1_indirect_usd_m": r["m1_indirect_usd_m"],
            "model_m2_indirect_usd_m": r["m2_indirect_usd_m"],
            "model_cascade_amp_m2_vs_m0": r["cascade_amplification_m2_vs_m0"],
            "model_eens_mwh_m2_k1": r["eens_mwh_m2_k1"],
            "model_eens_mwh_m2_k2": r["eens_mwh_m2_k2"],
            "model_t95_power_h_k1": r["t95_power_h_m2_k1"],
            "calibration_tier": "Tier-1 Official Macro Anchor + Conditional ZEUS Downscaled Proxy",
            "independent_historical_validation": False,
            "epistemic_note": proxy_note + "; conditional physics/IO output, NOT certified insurer or DNO claim replay",
        })
    return pd.DataFrame(rows)


def exp4_cross_city_comparison(exp1_df, exp2_df, cap_df) -> pd.DataFrame:
    """Exp 4: Hong Kong vs London Structural & Conditional Resilience Benchmark."""
    rows = []
    # Also read HK Paper 3 summary metrics for faithful empirical anchor alongside London
    p3_exp2 = pd.read_csv(TABLES / "exp2_indirect_cascade_energy_security.csv")
    p3_hk_c4 = p3_exp2[(p3_exp2["case_id"] == "compound_L4_E1") & (p3_exp2["scale"] == "city")]

    p3_m2_c4 = p3_hk_c4[p3_hk_c4["model"] == "M2_ClosedLoop_FourMode_Nexus"]
    p3_m2_val = round(float(p3_m2_c4["outage_mperson_h"].iloc[0]), 2) if len(p3_m2_c4) else None

    for city_name, cdir, ucdb_id, n_units, grid_typ, clim_ctx in [
        ("Hong Kong", HK_DATA, 11185, 18, "高密山地-海港双垄断电网 (CLP 九龙新界 vs HKEI 港岛)", "亚热带台风+短历时黑雨+高密度塔楼"),
        ("London", LDN_DATA, 5816, 33, "DNO 分区配网 (UKPN-LPN/EPN/SPN + SSEN-SEPD / Thames Water)", "中纬度温带风暴+英伦低洼内涝+泰晤士潮汛"),
    ]:
        bm = _load_json(cdir / "buildings.json")
        sm = _load_json(cdir / "assets/summary.json")
        sol = _load_json(cdir / "solar/meta.json")
        res = _load_json(cdir / "resilience/base.json")
        rn = _load_json(cdir / "roadnet/road_edges.json")
        e2_c = exp2_df[(exp2_df["city"] == city_name) & (exp2_df["hazard"] == "typhoon_compound") & (exp2_df["level"] == 3)].iloc[0]
        e2_c5 = exp2_df[(exp2_df["city"] == city_name) & (exp2_df["hazard"] == "typhoon_compound") & (exp2_df["level"] == 5)].iloc[0]
        e2_w3 = exp2_df[(exp2_df["city"] == city_name) & (exp2_df["hazard"] == "typhoon_wind") & (exp2_df["level"] == 3)].iloc[0]
        pv_ok = exp1_df[(exp1_df["city"] == city_name) & (exp1_df["hazard"] == "typhoon_wind") & (exp1_df["severity"] == "L3_RP100")]
        cap_sub = cap_df[cap_df["city"] == city_name]

        rows.append({
            "city": city_name,
            "ucdb_id": ucdb_id,
            "admin_units": n_units,
            "grid_topology_context": grid_typ,
            "climate_hazard_profile": clim_ctx,
            "annual_electricity_gwh": round(ANNUAL_ELEC_GWH[city_name], 2),
            "webgl_buildings_count": int(bm["count"]),
            "tall_buildings_ge25m": int(bm["tall"]),
            "tall_building_share_pct": round(100.0 * bm["tall"] / max(bm["count"], 1), 2),
            "night_population_m": round(sm["overview"]["night"] / 1e6, 2),
            "day_population_m": round(sm["overview"]["day"] / 1e6, 2),
            "total_building_stock_usd_t": round(sm["overview"]["value"] / 1e12, 3),
            "scc_road_edges": int(rn["n_edges"]),
            "latitude_deg": sol["lat"],
            "clear_sky_giri_rph": res["city"]["R_Ph"],
            "pv_l3_wind_mean_derate": round(float(pv_ok["pv_derating_fraction"].mean()), 4),
            "pv_l3_survivable_mw_sum": round(float(pv_ok["survivable_mw_dc"].sum()), 2),
            "tc_compound_l3_direct_usd_m": e2_c["direct_loss_usd_m"],
            "tc_compound_l3_m0_ind_usd_m": e2_c["m0_indirect_usd_m"],
            "tc_compound_l3_m2_ind_usd_m": e2_c["m2_indirect_usd_m"],
            "tc_compound_l3_amp_m2_vs_m0": e2_c["cascade_amplification_m2_vs_m0"],
            "tc_compound_l5_amp_m2_vs_m0": e2_c5["cascade_amplification_m2_vs_m0"],
            "tc_compound_l3_eens_mwh_k1": e2_c["eens_mwh_m2_k1"],
            "tc_compound_l3_eens_mwh_k2": e2_c["eens_mwh_m2_k2"],
            "l3_wind_t95_power_h_k1": e2_w3["t95_power_h_m2_k1"],
            "cap_abs_mean": round(float(cap_sub["cap_abs_pre"].mean()), 2),
            "cap_resp_mean": round(float(cap_sub["cap_resp_pre"].mean()), 2),
            "cap_rest_mean": round(float(cap_sub["cap_rest_pre"].mean()), 2),
            "p3_hk_v3_c4_m2_outage_mperson_h": p3_m2_val if city_name == "Hong Kong" else None,
            "calibrated": False,
            "independent_historical_validation": False,
            "comparability_note": "Conceptual Tri-Port/Tri-Capacity twin comparison with explicit hazard/morphology regimes; conditional DIIM/Hazus endpoints are NOT independently calibrated insurance predictions",
        })
    return pd.DataFrame(rows)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    # Load centroid coordinates once for fast Exp1 screening
    hk_pins = _load_json(HK_DATA / "level-pins.json")
    ldn_pins = _load_json(LDN_DATA / "level-pins.json")
    hk_sid0 = _resolve_svc_dir(HK_DATA, hk_pins["hazards"]["typhoon_wind"][2])
    ldn_sid0 = _resolve_svc_dir(LDN_DATA, ldn_pins["hazards"]["typhoon_wind"][2])
    hk_geom = _unpack_bld_centroids_and_loss(HK_DATA, hk_sid0)
    ldn_geom = _unpack_bld_centroids_and_loss(LDN_DATA, ldn_sid0)

    e1 = exp1_pv_hazard_screening(hk_geom, ldn_geom)
    e1.to_csv(TABLES / "v4_exp1_pv_hazard_screening_hk_london.csv", index=False)

    e2 = exp2_tri_port_dynamic_response()
    e2.to_csv(TABLES / "v4_exp2_tri_port_dynamic_response_hk_london.csv", index=False)

    e3_phase, e3_caps = exp3_capacities_and_phase_diagram()
    e3_phase.to_csv(TABLES / "v4_exp3_restorative_phase_diagram_hk_london.csv", index=False)
    e3_caps.to_csv(TABLES / "v4_exp3_resilience_capacities_decomposition.csv", index=False)

    op_asym = exp_operator_asymmetry(e3_caps)
    op_asym.to_csv(TABLES / "v4_ukpn_clp_operator_asymmetry_hk_london.csv", index=False)

    hist_bm = exp_historical_events_benchmark(e2)
    hist_bm.to_csv(TABLES / "v4_historical_events_hk_london_benchmark.csv", index=False)

    e4 = exp4_cross_city_comparison(e1, e2, e3_caps)
    e4.to_csv(TABLES / "v4_exp4_cross_city_hk_london_comparison.csv", index=False)

    print("V4 tables generated:")
    for f in [
        "v4_exp1_pv_hazard_screening_hk_london.csv",
        "v4_exp2_tri_port_dynamic_response_hk_london.csv",
        "v4_exp3_restorative_phase_diagram_hk_london.csv",
        "v4_exp3_resilience_capacities_decomposition.csv",
        "v4_ukpn_clp_operator_asymmetry_hk_london.csv",
        "v4_historical_events_hk_london_benchmark.csv",
        "v4_exp4_cross_city_hk_london_comparison.csv",
    ]:
        p = TABLES / f
        print(f"  {f}: {len(pd.read_csv(p))} rows")
    print(op_asym[["city", "operator_code", "n_admin_units", "mean_k2_mesh_density_idx", "l3_wind_power_d0_k1_mean", "l3_wind_power_d0_k2_mean", "eens_reduction_pct_k2_vs_k1"]].to_string(index=False))
    print(e4[["city", "webgl_buildings_count", "tall_building_share_pct", "total_building_stock_usd_t", "tc_compound_l3_amp_m2_vs_m0", "cap_abs_mean", "cap_resp_mean", "cap_rest_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
