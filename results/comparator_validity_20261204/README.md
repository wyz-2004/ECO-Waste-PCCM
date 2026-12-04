# Current reference-comparator supplement (2026-12-04)

The selected `semantic_joint_router` source and its canonical unit metadata are unchanged. These summaries supplement the historical `../publication/` archive rather than replacing or deleting its outcomes.

The headline primary comparison is the **prespecified 11-configuration** set: Median, four new reference configurations, bounded-context TabImpute, four matched Pcat controls, and Ours. Ours has the smallest displayed mean for both continuous metrics in each primary protocol **within this set**. This is not a claim of four minima over all 540 outcomes or all 27 configurations; historical constructions can be lower on particular metrics. Cross results report four losses across six prespecified configurations; their leaders differ by metric. No historical mixed-set mean-rank claim is promoted.

| Files | Coverage |
|---|---|
| `primary_all_by_seed.csv` | 540 outcomes, including all 380 historical primary outcomes and 160 new reference/processing outcomes |
| `primary_reference_by_seed.csv`, aggregate | 220 outcomes / 22 groups; 11 configurations × 20 masks |
| `cross_all_by_seed.csv` | 420 outcomes, preserving all 300 historical outcomes plus 120 reference outcomes |
| `cross_reference_by_seed.csv`, aggregate, overall | 180 outcomes / 36 groups / 6 overall configurations |
| `pcat_by_seed.csv`, aggregate | 80 zero-fit matched processing outcomes / 8 groups |
| `paired_continuous_20000.csv` | 12 comparator/metric rows; six paired comparators, 20,000 resamples, reset seed 20261202 |
| `additional_unchanged_*` | 30 unchanged original additional-mask outcomes, explicitly distinct from new reference fits |
| `diffputer/` | All 20 final-seed and 200 EM diagnostics; 7 final and 8 any-EM excursions; no run is excluded |

All scientific numeric CSV strings are copied from audited author summaries without rounding or selecting seeds. Local filesystem/prediction-path columns are removed; source hashes may remain for provenance. No per-cell prediction, input response array, city workbook, trained weight or manuscript PDF is included.

MissForest is the `missingpy 0.2.0` **Python** library implementation, not the original R runtime. SoftImpute is `fancyimpute 0.7.0`, ranks 18 and 30 fixed in advance, official default threshold σmax / 50. Iterative ExtraTrees is the declared mixed-type chained wrapper with ExtraTrees learners. Historical raw IDs such as `MissForest`, `SoftImpute`, `GAIN-style` and `MIWAE-style` retain their original numbers and identify separate local constructions; use `method_identity_map.json` rather than conflating them with `Reference-*`.

The shared numeric targets and canonical coordinates do not imply identical predictor information. The four new references append three released context fields as fully observed, unscored one-hot auxiliaries. TabImpute uses a bounded numeric-only 50 × 50 context. Public weights and third-party source retain their publisher licences; this update does not redistribute them.

The code snapshots are unchanged evaluated sources. They require the full frozen author experiment archive, parent authorities/masks and separately acquired source data for the original execution protocol; this compact repository has not newly validated a portable full-benchmark run. `tools/comparator_validity_20261204/fetch_official_packages.py` documents verified upstream package acquisition. It is not executed during packaging.

DiffPuter's extreme paired errors are a numerical-stability/adaptation diagnosis, not a calibrated scientific capability gap. Visible-only scalers and 200 internal inverses were reproduced. Large values originate in E-step coordinates before source inversion; their stochastic trigger remains unisolated. The 13 final-unflagged runs are not a replacement fair performance set.
