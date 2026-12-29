# Verify the released tables

Use Python 3.10 from the repository root. The commands below use the files in this checkout. Package installation needs PyPI or a local wheel cache. Validation and tests run offline.

```bash
sha256sum -c SHA256SUMS.txt
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 src/run_capsule_validation.py
pytest -q tests
```

A successful run prints three PASS lines and writes `results/capsule_reproduction_summary.json`. A mismatch exits with a nonzero status. The SHA-256 manifest covers all tracked files except itself. Check it before running to detect changes to any frozen input, including fields outside the numerical tests.

## What is checked

- **Table 3** checks 132 event, model and metric combinations against both frozen formats for the coupled model, L1–L7 and D1–D3. It also recalculates the eight analytical models' Hong Kong counts, spatial scores in both cities and London restoration errors. The D1–D3 comparisons use stored predictions and scores. There is no neural training. The D1 label in the frozen data is `D1_xgb`. The upstream estimator is sklearn HistGradientBoostingRegressor.
- **Table 7** recomputes the exact three-block Shapley point estimates for three endpoints in the pooled sample and each city. It compares the nine results with the JSON and rounded CSV, repeats three pooled interaction tests with F(9,31), and fits F(9,30) after each of 51 omissions per endpoint. The report includes all 153 omission p-values and summary statistics. The default check does not resample the bootstrap intervals. To regenerate those separately, run `python3 -m src.build_v6_matched_attribution` for 2,000 draws per estimate, seed 42. Outputs go to `results/`.
- **Table 8** uses 80 dispatch summaries at onset hour 14 with zero thermal surge, 144 annual pricing rows and 220 conditional rows. It integrates outage-weighted EENS over the truncated marginal exceedance ladder and checks 20-year capital recovery, fixed O&M, fuel, PV availability, generation, revenue, emergency and dual-use ratios. The grid-only denominator is zero and its BCR remains undefined. Annual values are scenario indices. The 108 single-event and 108 matched-cohort rows use separate cost boundaries. Four P2 rows check solar and tariff thresholds.

## Data boundary

This release verifies frozen outputs. Full recomputation from raw OSM networks, building inventories, meteorology and utility records requires the upstream data, simulator and training environment. Capital expenditure and the underlying simulated dispatch are inputs here. The external-validation module contains the portable helpers used in this checkout. The literature module provides the analytical formulas and a standalone Table 3 check.

`tables/ukpn_aggregates.json` contains borough customer counts and two customer-weighted empirical duration curves derived from 6,969 frozen UKPN IIS records for Storm Eunice. The release includes no raw UKPN locations. The aggregation functions are in `src/build_v6_literature_baselines_validation.py`. Excluding reinterruption stages and using polygon containment gives 360 Greater London stages. The timed positive-customer subset has 333 records and 9,856 customers. The UKPN-wide tail uses 2,333 records of at least 24 hours. The curves cover hours 1–72 and 24–168, respectively. Empirical T95 uses original durations. Modeled T95 uses first passage on the hourly grid.

## Docker

```bash
docker build -t zeus-frozen .
docker run --rm --network none -v "$PWD/results:/app/results" zeus-frozen
docker run --rm --network none zeus-frozen pytest -q tests
```
