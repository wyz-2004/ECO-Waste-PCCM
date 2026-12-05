# ECO-Waste-PCCM

Version: `paper-main-v1-20261206`. Main-experiment code and results only.
Frozen model source SHA-256:
`8d36224ce5e995c43a05c5ea57febb9a7f2a58a173df5ca999ed706cc4f91002`.

## Setup

Use Python 3.12.16 with `requirements.txt`. Keep the environment and caches in
the project directory:

```powershell
Set-Location E:\path\to\ECO-Waste-PCCM
New-Item -ItemType Directory -Force .\tmp | Out-Null
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP="$PWD\tmp"
$env:TMP=$env:TEMP
$env:PIP_CACHE_DIR="$PWD\tmp\pip"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B run.py preflight
```

## Official input

Download the City workbook from the [World Bank data catalog](https://datacatalog.worldbank.org/search/dataset/0039597/what-a-waste-global-database)
or its [official City workbook download](https://datacatalogfiles.worldbank.org/ddh-published/0039597/DR0095900/What_a_Waste_3.0_CITY_Dataset_%26_Codebook.xlsx).
Place it at `data/raw/What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx`.
The required SHA-256 is
`e714edabb34808985539a368b30638216326a08ae211898a63f16614374e6fc9`.
A different publisher version is refused explicitly.

This repository contains no dataset, observations, predictions, unit-grid dump,
mask arrays or manuscript. Source-unit metadata is reconstructed locally from
the exact workbook's formats and Codebook, and checked against its registered
signature. Masks are regenerated locally from the fixed seed configuration.

## Run

```powershell
.\.venv\Scripts\python.exe -B run.py
.\.venv\Scripts\python.exe -B run.py list
.\.venv\Scripts\python.exe -B run.py --protocol source-field --seed 1043204465
```

The default runs Ours on individual-cell seed `1043204465`. `run.py list`
lists the twenty registered tasks. The two protocols are `individual-cell`
and `source-field`; model seeds equal mask seeds plus 17. All use one CPU
thread. Outputs and caches remain local under `outputs`.
Existing output directories are refused; choose a new `--run-id` for a repeat.

CPU references use `--method Median`, `MissForest`, `SoftImpute-r18`,
`SoftImpute-r30` or `ExtraTrees`. The stored seven-configuration comparison
includes TabImpute. This minimal entry does not execute its separate neural
checkpoint environment or bundle its checkpoint. The original adapter sources
and pinned upstream commit, installation, weight URL/path and configuration
are retained in `metadata/tabimpute.json`. `--method TabImpute` provides this
explicit optional-environment notice.

## Files

- `metadata/main_protocol.json`: registered seed/configuration and integrity hashes.
- `results/main/per_seed.csv`: all 140 primary outcomes, with seven metrics.
- `results/main/summary.csv`: original fourteen mean/sample-SD rows, unchanged.
- `results/main/resources.csv`: seven wall-time and sampled process-tree RSS measurements.
- `results/main/provenance.json`: result-source hashes and measurement scope.
- `RELEASE_MANIFEST.json`: exact distribution file hashes.

The 21 frozen scientific modules and original selection guard retain their
bytes. Additional files with domain/review names are integrity dependencies;
`run.py` exposes only the primary experiment.
Project-authored code uses MIT. Bundled upstream sources retain their original
licenses; see `THIRD_PARTY_NOTICES.md`.
