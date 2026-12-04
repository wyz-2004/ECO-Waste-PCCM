# Final manuscript source and results manifest

| Material | Location | Integrity record |
|---|---|---|
| Final production model and canonical callbacks | `code/`, `config/final_model.json` | `SOURCE_MANIFEST.json` |
| Compatibility entry points and final defaults | `run.py`, `run_consensus.py`, `config/` | `RELEASE_MANIFEST.json` |
| Frozen unit metadata | `metadata/units/frozen_metadata.zip` | `prepare_metadata.py` verifies five expanded file SHAs |
| Historical publication snapshot | `results/publication/` | Original 86b1 manifest and preserved legacy release proof |
| Current reference-comparator supplement | `results/comparator_validity_20261204/` | `SUMMARY_MANIFEST.json` and compact independent audits |
| Final workflow | `assets/figures/workflow.pdf`, `workflow.png` | `RELEASE_VERIFICATION.json` |
| Formal research implementations | `research_archive/` | Original-byte source manifest; full author archive required for experiment execution |
| Expanded source/results tree | this repository after metadata preparation | `RELEASE_MANIFEST.json` |
| Compressed Git transport tree | this repository before metadata preparation | `GIT_PAYLOAD_MANIFEST.json` |

First run `python -B prepare_metadata.py`, then `python -B run_final.py --preflight`. This checks source/metadata integrity and imports; it does not fit the model or regenerate the experiment tables. Publisher inputs, fitted expert banks and optional comparison environments are separate from this compact release. Dataset and third-party terms remain separate from the project MIT licence.
