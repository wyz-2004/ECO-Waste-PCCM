"""Fresh canonical TabImpute inference using the fixed public checkpoint."""
from pathlib import Path
import importlib.util,sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('_unit_tab_runtime',HERE/'neural_runtime.py');rt=importlib.util.module_from_spec(spec);sys.modules[spec.name]=rt;spec.loader.exec_module(rt)
METHOD='TabImpute (2025)';WORKER=HERE/'tabimpute_worker.py'
OLD=ROOT/'code/recent_models_20261202/run_tabimpute_official.py';OLD_SHA='c38e3078ab19d625f5233ac0139c4dad1153d8de22d605ea0d77691448a6287e'
REPO=rt.TOOLS/'tabimpute_official';METADATA=rt.TOOLS/'tabimpute_weights/official_metadata.json'
def frozen_budget():return rt.budget(METHOD)
def source_hashes():return rt.pinned_sources(__file__,WORKER,REPO,OLD,OLD_SHA,[METADATA])
def predict(bundle,seed,*,workdir,device='auto',authority=None):
    return rt.invoke(bundle,seed,workdir=workdir,device=device,authority=authority,method=METHOD,worker=WORKER,source_pins=source_hashes())
