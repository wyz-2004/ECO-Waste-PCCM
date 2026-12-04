# ECO-Waste-PCCM — final manuscript sources

The final model, **semantic_joint_router**, combines training-held-out expert banks, learned field routing and a conditional encoded branch, followed by retained-category and native source-preserving delivery. Each point fit uses one full bank and two training-only meta banks.

Source units follow the frozen Excel-format/Codebook metadata map. Values enter fit-only preprocessing in canonical coordinates and return to source units during evaluator-owned export. Source unit factors and hidden responses are not predictor inputs.

## Method and verified results

![Final workflow](assets/figures/workflow.png)

The released model uses the final production configuration recorded in [final_model.json](config/final_model.json). Source integrity and the completed numerical evidence are bound by [RELEASE_VERIFICATION.json](RELEASE_VERIFICATION.json).

In the prespecified reference-and-matched-processing comparison (11 configurations), Ours has the lowest mean for both continuous-field metrics under each of the two primary protocols. This is not a best-over-all-540-outcomes claim: historical construction controls remain in the archive and can be lower for individual metrics. Across the six cross-mechanism settings, the four error measures have different leading configurations; no mean-rank headline is used. At a review budget of sixty cells, the unchanged formal queue captures **34.8** initially high-error cells on average versus **9.8** for random review.

The [current reference-comparison supplement](results/comparator_validity_20261204/README.md) contains every prespecified seed summary, the matched categorical-processing controls and the comparator-validity diagnostics. The unchanged [earlier publication snapshot](results/publication/) preserves all construction-control outcomes under their original raw IDs; [the implementation-name map](results/comparator_validity_20261204/method_identity_map.json) distinguishes them from the new `Reference-*` configurations. Neither archive is selected by seed performance. Workflow graphics remain available in [PNG](assets/figures/workflow.png) and [PDF](assets/figures/workflow.pdf). This repository contains no manuscript PDF, raw city workbook or per-cell prediction arrays.

## Production API

The implementation is `code/model_revision_20261203_round2/model.py::predict`, with `candidate='semantic_joint_router'`. `config/final_model.json` records the exact API configuration and unit identity.

The City pipeline uses `projection=None` and three callbacks: `canonical_split`, `canonical_sanitize` and `view_signature`. The first two must come from one shared instance of `code/model_revision_20261203_units/protocol.py`; the signature function comes from `code/model_revision_20261203/protocol_guard.py`. The predictor receives a strictly sanitized Bundle. The source-unit view remains with the evaluator.

## Environment and preflight

Install `requirements.txt` in an E-drive Python environment. `environment.json` records the author environment; optional external-domain and figure dependencies are listed separately.

```powershell
Set-Location E:\path\to\this\repository
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TMP="$PWD\tmp"
$env:TEMP=$env:TMP
New-Item -ItemType Directory -Force $env:TMP | Out-Null
python -B prepare_metadata.py
python -B run_final.py --preflight
python -B run_final.py --show-entrypoint
```

`prepare_metadata.py` restores the five frozen unit metadata files from the checked archive without changing their bytes.

Preflight verifies source integrity, the canonical metadata document, dependencies and selected-model/callback imports. It does not run completion or reproduce experiment tables. `run.py` provides the same preflight interface.

## Reference-comparator source supplement

`code/comparator_validity_20261204/` preserves the evaluated adapter/runner sources. MissForest is the **missingpy 0.2.0 Python implementation**, with API compatibility shims; it is not a claim of running the original R package. SoftImpute uses **fancyimpute 0.7.0**, with fixed ranks 18 and 30 and its default singular-value threshold. Iterative ExtraTrees is an **explicit mixed-type iterative learner wrapper**, not a separately published original imputation implementation. The three released context fields are appended as fully observed, unscored auxiliaries; TabImpute retains its bounded numeric-only context. See the [protocol](results/comparator_validity_20261204/reference_protocol.json) and [third-party source hashes](results/comparator_validity_20261204/third_party_reference_sources.json). These source snapshots do not constitute a newly validated portable end-to-end benchmark launcher; full execution still needs the frozen author archive and separately obtained source data.

## Formal experiment sources

`research_archive/` preserves the formal point, review and serialization sources without edits. Complete experimental reproduction requires the full author-side frozen archive: publisher inputs, masks, pinned authorities, dependency records and the relevant fitted records. Requirements are described in `research_archive/REQUIREMENTS.md`. This compact source package does not provide a validated standalone full-experiment runner.

The formal review sources retain the four-cue acquisition policy, budgets of 0/20/40/60 cells, five-seed roles, reveal/refit steps and remaining-pool/reference accounting.

## Integrity and licensing

`SOURCE_MANIFEST.json` records each unchanged source and its original path. `RELEASE_MANIFEST.json` binds this source package. `metadata/units/canonical_codec_document.json` matches the formal unit identity.

Project code uses the MIT licence. Publisher data and third-party materials retain their own terms; see `data/README.md` and `THIRD_PARTY_NOTICES.md`.
