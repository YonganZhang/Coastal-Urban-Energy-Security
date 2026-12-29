# Data card

## Coverage and units

The snapshot covers Hong Kong and Greater London. The city inventories contain 150,227 and 191,398 building records. Strict centroid tests in the 18 Hong Kong polygons produce 149,881 memberships. Of 150,227 rows, 353 fall outside every polygon and seven have two memberships. The 33 London units have 191,398 memberships. Building data are represented by aggregates in this release.

| Data | Source and coverage | Files and interpretation |
|---|---|---|
| Inventory controls | EMSD Energy End-use Data 2025, inventory year 2023, and GLA LEGGI 2022 | Annual GWh in the parameter registry and hourly critical MW in the dispatch files. City controls determine normalization. |
| Quarry Bay | HKO chart and HKO/IOC gauge, September 2018 | 150 coincident sea-level samples in metres. |
| Mangkhut wind | Two H08 model outputs over 2,861 common grid centroids | The two NPZ files preserve the original centroid order and modeled one-minute sea wind in m/s. This comparison has no anemometer observations. |
| Historical signals | HKO, LegCo, UK Power Networks IIS | Approximate interruption counts, 21 village records, aggregate borough customers and weighted empirical restoration curves. The nine-event comparator archive and ten-case forcing diagnostics have distinct samples. |
| Geography | GlobalBuildingAtlas, OpenStreetMap and administrative boundaries | Aggregated footprint and street-route characteristics. Modeled backup routes do not identify utility feeder circuits. |
| Solar | Candidate PV sites, HKO 1991–2020 normal, London 2022 ERA5 sample | Annual generation in MWh. The baseline uses a 0.65 climate factor. Observed-resource cases retain the modeled damage and financing assumptions. |
| Simulation | CUET conditional scenarios and paired prior draws | EENS is in MWh. Costs ending in `usd_m` are million USD. Annual benefits use a truncated marginal exceedance index. The 500 paired draws and 1,000 permutation summaries have distinct uncertainty interpretations. |

## Provenance and reuse

The repository [MIT license](LICENSE) covers the CUET source and the authors' original contributions to the released derived tables. Retain the copyright and permission notice when redistributing those contributions. This scope does not relicense third-party observations, maps, media or datasets. Preserve source attribution and comply with applicable upstream terms, including ODbL for OpenStreetMap and the provider terms for GlobalBuildingAtlas, HKO, LegCo and UKPN. No raw building tiles, full OSM graph, individual UKPN coordinates or proprietary feeder records are distributed.

The CSVs retain their original numerical fields. In four released copies, provenance prefixes were made portable in `validation_station_replay.csv`, `validation_scored.csv`, `historical_events_10_validation.csv` and `v5_exp3_operator_topology_k2.csv`. The labels `upstream/` and `city-data/` refer to external source trees. No lookup in either tree is required for offline checks.

`si_reference.json` records the two SI matrices at four-decimal precision and frozen registry vectors, archive fields, site descriptors and predicted T95 values. `ukpn_aggregates.json` stores the spatial counts and empirical curves described in [REPRODUCE.md](REPRODUCE.md). The [SI index](README.md#si-verification-map) maps each numerical check to its inputs.

`replacement_reference.json` contains independent Table 8 and S22 reference calculations from the original USD ledger. Each array gives additional annual cost in million USD, baseline BCR and observed-irradiance BCR. Keys `none`, `annual`, `L3` and `L5` select no replacement, expected annual damage and one storm at each specified level. The two storage bundles use only the screened PV replacement component.
