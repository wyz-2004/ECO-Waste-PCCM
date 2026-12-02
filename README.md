# ECO-Waste-PCCM: final Consensus implementation

This repository provides the final **Ours / Consensus** operator used in the manuscript: separately fit reconstruction and shallow-forest branches, correct each branch with fixed observations, average continuous predictions with weights 1/2 and 1/2, and apply the final accounting correction. Encoded columns retain the reconstruction branch before final bounds. `code/consensus_suite_20261202/suite_core.py` is the algorithm entry point; its scientific dependencies are included unchanged.

Both **`run.py`** and **`run_consensus.py`** launch this same final manuscript algorithm. `run.py` is a compatibility shim that calls `run_consensus.main`; it no longer selects the earlier model. The earlier `src/ecowaste_pccm/` toolkit remains as historical source.

## Install and execute

Python 3.12 was used for the archived experiments. The dependency versions below were checked in the local release verification environment. Keep the environment, temporary files and outputs on the drive where this repository is located.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:TMP = "$PWD\tmp"
$env:TEMP = $env:TMP
New-Item -ItemType Directory -Force $env:TMP | Out-Null
python -m pip install --no-cache-dir -r requirements.txt
python run_consensus.py --input "X:\datasets\What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx" --preflight
```

Acquire the original city workbook through its publisher under the applicable data terms; see `data/README.md`. An existing local copy can be passed using `--input` and is not copied into the repository.

The repository's pre-existing city workbook matches the archived paper input byte-for-byte: Git blob SHA-1 `9b59d64e7f8726b1495f17f7605977dc6d32f505`, 1,170,573 bytes. Its SHA-256 is recorded in `data/README.md`. This update does not add or relicense that workbook; the publisher's data terms continue to apply.

```powershell
# Smoke execution: first 32 rows, frozen 231-column schema, final operator.
python run_consensus.py --input "X:\datasets\What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx" --task single-mask --seed 11 --max-rows 32

# Fresh individual-cell mask over the complete city workbook.
python run_consensus.py --input "X:\datasets\What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx" --task single-mask --seed 11

# Complete naturally missing entries while retaining all supplied observations.
python run_consensus.py --input "X:\datasets\What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx" --task complete --seed 11
```

The wrapper uses one CPU thread and writes under `outputs/consensus_entry/`; `--output` must stay inside the repository. Temporary files also stay inside the repository. The program saves source-unit CSV output, read-back metrics and accounting checks, preprocessing, predictions, a branch trace and a source-hash run summary. Fixed source values are checked after CSV read-back. `complete` has no artificial holdout accuracy score because naturally missing values have no supplied ground truth.

`--max-rows` explicitly marks the run as smoke-only. A single fresh mask does not reproduce the manuscript's aggregate means. `config/consensus.json` records the wrapper seed/mask settings and documents the fixed operator; the unchanged scientific source files define the estimator settings.

## Reproduction scope

| Task | Included executable source | Additional inputs | Scope |
|---|---|---|---|
| Final Consensus, one city mask or complete workbook | `run_consensus.py`, core and complete local import closure | Original city XLSX; core requirements | Fresh fitting; no archived predictions required |
| Review/reveal/refit experiment | `code/consensus_suite_20261202/audit_runner.py` and helpers | Original city XLSX; core requirements | Can create new frozen protocol, probe and five-seed review runs; computationally more substantial than the smoke |
| City component experiment | `city_runner.py` | Original city XLSX plus the indexed prior masks used by the historical protocol | Exact archival protocol depends on external frozen records |
| Cross-mechanism ranking | `city_runner.py` | Prior masks and independent-comparator records/workbooks, including the separately executed TabImpute results | Exact full comparison depends on external frozen records and upstream method environments |
| Defra external validation and component test | `external_runner.py`, `code/rerun_20261202/defra.py`, original Defra adapter | Publisher CSVs, sealed construction/schema, prior masks and independent-comparator outputs | Exact archival comparison depends on external data and frozen records |
| CEADs external validation | `external_ceads_domain.py`, `external_runner.py`, original CEADs adapter | Publisher carbon/energy XLSX, prior masks and independent-comparator outputs; `clarabel` | Exact archival comparison depends on external data and frozen records |
| Verification and paper figures | Included verification/plot scripts | Their indexed full fitted arrays, source-unit exports, masks and supporting records | The source-only update is not a standalone frozen-result archive |

The original experiment runners preserve their path layout and safety checks. Commands for a new city review run, after placing the city workbook at `data/raw/What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx`, are:

```powershell
python code/consensus_suite_20261202/audit_runner.py --prepare
python code/consensus_suite_20261202/audit_runner.py --probe
python code/consensus_suite_20261202/audit_runner.py --seeds 11 23 37 53 71
python code/consensus_suite_20261202/audit_runner.py --merge
python code/consensus_suite_20261202/audit_verify.py
```

For exact historical comparisons, restore the corresponding data and `outputs/` trees from the authors' full frozen records. The scripts reject changed source hashes and masks instead of silently substituting new controls. The compact manuscript companion contains scripts and summaries; it is **not** a standalone training-data or fitted-record release. Third-party recent-model checkpoints and training environments are not redistributed here.

`requirements-optional.txt` covers the CEADs solver and figure utilities. Archived comparison adapters also contain lazy imports for optional upstream packages (`xgboost`, `lightgbm`, `ngboost`, `catboost`); these are not required by the minimal final-Consensus runner. Recreating those methods requires their recorded environments, rather than adding arbitrary current package versions.

## Verification and licensing

`RELEASE_MANIFEST.json` records SHA-256 for the final-source update; `RELEASE_VERIFICATION.json` records local checks and clearly labels smoke runs. Their scope is this code update, not replacement of the full experimental archive. No raw workbook, checkpoint, fitted array or giant result folder was copied into this source update.

Project code is licensed under the [MIT License](LICENSE). Third-party datasets, libraries and checkpoints retain their own terms. The MIT grant does not relicense third-party data.
