<p align="center">
  <b>English</b> &nbsp;|&nbsp; <a href="README_CN.md">简体中文</a>
</p>

<h1 align="center">Urban spatial structure governs coastal metropolitan energy security under natural hazards: Evidence from Hong Kong and Greater London</h1>

<p align="center">
  <b>Physics-Conserving Coupled Urban–Energy–Transport Resilience Framework Across Hong Kong and Greater London</b>
</p>

<p align="center">
  <b>Yongan&nbsp;Zhang</b><sup>1,2,3</sup> &nbsp;·&nbsp;
  <b>Yujie&nbsp;Jiang</b><sup>1,2</sup> &nbsp;·&nbsp;
  <b>Zhiling&nbsp;Guo</b><sup>1,2,*</sup> &nbsp;·&nbsp;
  <b>Yuntian&nbsp;Chen</b><sup>3,4,*</sup> &nbsp;·&nbsp;
  <b>Jinyue&nbsp;Yan</b><sup>1,2,*</sup>
</p>

<p align="center">
  <sup>1</sup>State Key Laboratory of Climate Resilience for Coastal Cities &amp; Dept. of Building Environment and Energy Engineering, The Hong Kong Polytechnic University<br/>
  <sup>2</sup>International Centre of Urban Energy Nexus, The Hong Kong Polytechnic University &nbsp;·&nbsp;
  <sup>3</sup>Zhejiang Key Laboratory of Industrial Intelligence and Digital Twin, Eastern Institute of Technology, Ningbo<br/>
  <sup>4</sup>Ningbo Institute of Digital Twin, Eastern Institute of Technology, Ningbo &nbsp;·&nbsp;
  <sup>*</sup>Corresponding authors
</p>

<p align="center">
  <a href="https://yonganzhang.github.io/Coastal-Urban-Energy-Security/"><img src="https://img.shields.io/badge/Interactive_Website-EN_%2F_%E4%B8%AD%E6%96%87-0F766E?style=flat-square&logo=googlechrome&logoColor=white" alt="Interactive Showcase"/></a>
  <a href="https://yonganzhang.github.io/"><img src="https://img.shields.io/badge/Author_Homepage-yonganzhang.github.io-1D1D1F?style=flat-square&logo=homepage&logoColor=white" alt="Author Homepage"/></a>
  <img src="https://img.shields.io/badge/Journal-Applied_Energy-1D4ED8?style=flat-square" alt="Applied Energy"/>

  <img src="https://img.shields.io/badge/Python-3.10+-2563EB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-B91C1C?style=flat-square" alt="MIT License"/></a>
</p>

<p align="center">
  <b>341,625 3D Buildings</b> &nbsp;·&nbsp; <b>85,427 OSM Road Edges</b> &nbsp;·&nbsp; <b>51 Districts</b> &nbsp;·&nbsp; <b>11 Models × 5 Observed Benchmarks</b> &nbsp;·&nbsp; <b>2× 1080p Research Films</b>
</p>

<p align="center">
  <img src="assets/hero_banner.svg" alt="Twin-City Coupled Urban-Energy-Transport Architecture Banner" width="100%"/>
</p>

---

## Quick start

Run from a checkout with Python 3.10. After installation, the checks are offline.

```bash
python3 -m pip install -r requirements.txt
sha256sum -c SHA256SUMS.txt
python3 src/run_capsule_validation.py
python3 src/run_cuet_minimal_demo.py
python3 -m pytest -q
```

The [reproduction guide](REPRODUCE.md) covers the Docker image, numerical checks and external inputs. The [data card](DATA_CARD.md) records units, provenance and reuse terms. The [CUET core](src/cuet_core/) contains the simulation source. The default command verifies frozen Tables 3, 7, 8 and S1–S22, then writes [the local output](#verification-output).

The [forward demo](src/run_cuet_minimal_demo.py) runs the ten-site screen, 72-hour battery dispatch, nine-sector economic model and Storm Eunice restoration locally. It needs only NumPy, pandas and SciPy. Weather, road access, grid trajectories and calibrated parameters come from the released tables. Rebuilding raw GIS inputs requires the upstream ZEUS environment.

## 11 Models × 5 Observed Benchmarks

Table 3 uses five views of storm observations. The count error is absolute relative error for Hong Kong interruptions lasting over 24 h. Spatial scores are ROC AUC. The last two columns are customer-weighted restoration curve RMSE on hourly grids. **CUET (0.0512)** has the lowest Greater London RMSE. Italics mark the two views led by L5.

| Model | HK count error ↓ | HK AUC ↑ | London AUC ↑ | Greater London RMSE ↓ | UKPN ≥24 h RMSE ↓ |
|---|---:|---:|---:|---:|---:|
| **CUET** | 12.90% | **0.8472** | 0.8148 | **0.0512** | **0.0256** |
| L1 HAZUS | 18.98% | 0.3194 | 0.7685 | 0.3562 | 0.1357 |
| L2 Panteli | 36.70% | 0.7639 | 0.8102 | 0.1088 | 0.1841 |
| L3 Ouyang | 30.92% | 0.8194 | 0.7269 | 0.0750 | 0.3259 |
| L4 Xu | 34.64% | 0.3472 | 0.6759 | 0.0753 | 0.3249 |
| *L5 Nateghi* | *3.85%* | 0.7500 | *0.9722* | 0.0651 | 0.0805 |
| L6 Ma | 34.66% | 0.5000 | 0.7778 | 0.0797 | 0.3298 |
| L7 Reed | 30.25% | 0.2778 | 0.7130 | 0.0678 | 0.1841 |
| D1 HistGradientBoosting | 98.47% | 0.7778 | 0.6759 | 0.0723 | 0.1923 |
| D2 FT-Transformer | 98.67% | 0.5972 | 0.3750 | 0.0831 | 0.2050 |
| D3 GAT / temporal Transformer | 99.93% | 0.7361 | 0.5069 | 0.1604 | 0.2733 |

The [benchmark file](tables/v6_literature_validation_benchmark.csv) contains 132 rows. The check recomputes the coupled model and seven analytical baselines and verifies the stored D1–D3 metrics against the [summary](tables/v6_literature_validation_summary.json). The five views share underlying observations.

## Verification output

`results/capsule_reproduction_summary.json` contains the numerical results. Table 7 covers 18 Hong Kong districts and 33 London units, nine block-Shapley estimates, three interaction tests and 153 leave-one-unit-out fits. Table 8 covers 80 dispatch cases, 144 annual pricing cases and 220 conditional records. [Source data](tables/) and [tests](tests/) are included.

## SI verification map

Every row runs through [run_capsule_validation.py](src/run_capsule_validation.py). The last column links to the numerical check. Additional reference values for S7–S11 and S14 are in [si_reference.json](tables/si_reference.json).

| SI table | Inputs in this repository | Verification script and check |
|---|---|---|
| S1 | [validation_station_replay.csv](tables/validation_station_replay.csv)<br>[validation_scored.csv](tables/validation_scored.csv)<br>[grid_exposure.csv](tables/grid_exposure.csv)<br>[2018_Mangkhut.npz](tables/2018_Mangkhut.npz)<br>[cell-centroids.npz](tables/cell-centroids.npz) | [verify_si.py](src/verify_si.py) · `physical` · Quarry Bay and H08 errors, correlations and centroid order |
| S2 | [historical_events_10_validation.csv](tables/historical_events_10_validation.csv)<br>[exp1_direct_10events_energy_security.csv](tables/exp1_direct_10events_energy_security.csv)<br>[historical_energy_rank_diagnostics.csv](tables/historical_energy_rank_diagnostics.csv) | [verify_si.py](src/verify_si.py) · `physical` · Spearman and Kendall statistics for both subsets |
| S3 | [v5_exp2_coupled_72h_factorial_dispatch.csv](tables/v5_exp2_coupled_72h_factorial_dispatch.csv)<br>[v5_parameter_registry.csv](tables/v5_parameter_registry.csv) | [verify_si.py](src/verify_si.py) · `physical` · Annual control and daily critical load |
| S4 | [v5_exp6_mc_draws.csv](tables/v5_exp6_mc_draws.csv)<br>[v5_parameter_registry.csv](tables/v5_parameter_registry.csv) | [verify_si.py](src/verify_si.py) · `uncertainty` · Regenerate 15 Latin hypercube columns |
| S5 | [v5_exp6_mc_draws.csv](tables/v5_exp6_mc_draws.csv) | [verify_si.py](src/verify_si.py) · `uncertainty` · Four groups of 500 paired draws and savings quantiles |
| S6 | [v5_exp3_operator_topology_k2.csv](tables/v5_exp3_operator_topology_k2.csv) | [verify_si.py](src/verify_si.py) · `uncertainty` · District weighting and frozen 1,000-permutation summaries |
| S7 | [v5_parameter_registry.csv](tables/v5_parameter_registry.csv) | [verify_si.py](src/verify_si.py) · `sectors` · 54 sector inputs and two GDP proxies |
| S8 | [v5_parameter_registry.csv](tables/v5_parameter_registry.csv) | [verify_si.py](src/verify_si.py) · `sectors` · Hong Kong 9 × 9 coefficients |
| S9 | [v5_parameter_registry.csv](tables/v5_parameter_registry.csv) | [verify_si.py](src/verify_si.py) · `sectors` · Greater London 9 × 9 coefficients |
| S10 | [v5_exp0_historical_calibration_loocv.csv](tables/v5_exp0_historical_calibration_loocv.csv) | [verify_si.py](src/verify_si.py) · `benchmarks` · Nine archive records and holdout IDs |
| S11 | [v6_literature_validation_benchmark.csv](tables/v6_literature_validation_benchmark.csv)<br>[v6_literature_validation_summary.json](tables/v6_literature_validation_summary.json) | [verify_si.py](src/verify_si.py) · `benchmarks` · 11 count estimates and restoration times |
| S12 | [v5_51districts_morphology_transport_attribution.csv](tables/v5_51districts_morphology_transport_attribution.csv)<br>[legco_mangkhut_village_durations.json](tables/legco_mangkhut_village_durations.json) | [verify_si.py](src/verify_si.py) · `benchmarks` · Four component variants over 72 pairs |
| S13 | [v5_51districts_morphology_transport_attribution.csv](tables/v5_51districts_morphology_transport_attribution.csv)<br>[v6_matched_attribution_summary.json](tables/v6_matched_attribution_summary.json)<br>[v6_matched_attribution.csv](tables/v6_matched_attribution.csv) | [verify_si.py](src/verify_si.py) · `benchmarks` · 153 omissions and significance counts |
| S14 | [v4_exp1_pv_hazard_screening_hk_london.csv](tables/v4_exp1_pv_hazard_screening_hk_london.csv)<br>[v5_exp1_coastal_pv_physics_siting.csv](tables/v5_exp1_coastal_pv_physics_siting.csv) | [verify_si.py](src/verify_si.py) · `sites_and_phase` · Ten names, types and coordinates |
| S15 | [v4_exp3_restorative_phase_diagram_hk_london.csv](tables/v4_exp3_restorative_phase_diagram_hk_london.csv)<br>[v4_exp3_resilience_capacities_decomposition.csv](tables/v4_exp3_resilience_capacities_decomposition.csv) | [verify_si.py](src/verify_si.py) · `sites_and_phase` · Seismic trajectory and ward indices |
| S16 | [v5_exp2_coupled_72h_summary.csv](tables/v5_exp2_coupled_72h_summary.csv)<br>[v5_exp2_coupled_72h_factorial_dispatch.csv](tables/v5_exp2_coupled_72h_factorial_dispatch.csv) | [verify_si.py](src/verify_si.py) · `ledger` · P0–P2 conditional and weighted EENS |
| S17 | [v5_exp2_coupled_72h_summary.csv](tables/v5_exp2_coupled_72h_summary.csv)<br>[v5_exp5_techno_economics_pareto.csv](tables/v5_exp5_techno_economics_pareto.csv) | [verify_si.py](src/verify_si.py) · `ledger` · Integrated annual index and 20-year BCR |
| S18 | [v5_exp2_coupled_72h_summary.csv](tables/v5_exp2_coupled_72h_summary.csv)<br>[v5_exp5_techno_economics_pareto.csv](tables/v5_exp5_techno_economics_pareto.csv)<br>[v5_exp5_conditional_incremental_bcr.csv](tables/v5_exp5_conditional_incremental_bcr.csv) | [verify_si.py](src/verify_si.py) · `ledger` · PV damage and availability, with Table 8 valuation checks |
| S19 | [v5_exp5_techno_economics_pareto.csv](tables/v5_exp5_techno_economics_pareto.csv) | [verify_si.py](src/verify_si.py) · `ledger` · P6 cost less solar revenue |
| S20 | [V4 losses](tables/v4_exp2_tri_port_dynamic_response_hk_london.csv) · [P7 draws](tables/v5_exp6_mc_draws.csv) | [indirect](src/verify_si.py) checks ten M0/M1/M2 triples and four sets of 500-draw quantiles |
| S21 | [V4 hourly](tables/v4_exp6_hourly_72h_microgrid_bess_balance.csv) · [V5 dispatch](tables/v5_exp2_coupled_72h_factorial_dispatch.csv) · [summary](tables/v5_exp2_coupled_72h_summary.csv) · [parameters](tables/v5_parameter_registry.csv) | [microgrid](src/verify_si.py) checks G0–G3 and [replays each reconnection path](src/run_cuet_minimal_demo.py) |
| S22 | [damage inputs](tables/v5_exp2_coupled_72h_summary.csv) · [annual costs](tables/v5_exp5_techno_economics_pareto.csv) · [climate](tables/v5_exp5_conditional_incremental_bcr.csv) · [reference](tables/replacement_reference.json) | [verify_replacement](src/verify_economics.py) checks three PV replacement cases and Table 8 base/observed BCRs before and after one L5 storm |

For the linked checks see [Table 3](src/build_v6_literature_baselines_validation.py), [Table 7](src/build_v6_matched_attribution.py), and [Table 8](src/verify_economics.py). The six [figure files](figures/) are mirrored in [the website gallery](docs/figures/).

## 1080p Research Explanatory Films

<p align="center">
  <a href="https://github.com/YonganZhang/Coastal-Urban-Energy-Security/releases/download/v1.0.0/coastal-energy-ep1.mp4">
    <img src="assets/video_preview.gif" alt="1080p Research Explanatory Film Preview" width="100%"/>
  </a>
  <br/>
  <sub>
    ▶ <a href="https://github.com/YonganZhang/Coastal-Urban-Energy-Security/releases/download/v1.0.0/coastal-energy-ep1.mp4"><b>Episode 1 · Twin-City Physics &amp; Coupled Framework (1080p MP4, 9 min 27 s)</b></a>
    &nbsp;·&nbsp;
    ▶ <a href="https://github.com/YonganZhang/Coastal-Urban-Energy-Security/releases/download/v1.0.0/coastal-energy-ep2.mp4"><b>Episode 2 · 11-Model Validation &amp; 51-District Attribution (1080p MP4, 22 min 18 s)</b></a>
    &nbsp;·&nbsp;
    🌐 <a href="https://yonganzhang.github.io/Coastal-Urban-Energy-Security/"><b>Interactive Showcase</b></a>
  </sub>
</p>

## BibTeX

```bibtex
@article{zhang2026coastal,
  title   = {Urban spatial structure governs coastal metropolitan energy security under natural hazards: Evidence from Hong Kong and Greater London},
  author  = {Zhang, Yongan and Jiang, Yujie and Guo, Zhiling and Chen, Yuntian and Yan, Jinyue},
  journal = {Applied Energy},
  year    = {2026}
}
```
