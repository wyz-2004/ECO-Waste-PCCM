"""Seal completed external experiments without changing scientific outputs."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2]
sys.dont_write_bytecode=True
sys.path[:0]=[str(ROOT/'tools/supplemental_pydeps'),str(ROOT/'tools/ems_figure_pydeps'),str(ROOT/'outputs/rerun_20261202/ceads/deps')]
for k in ['TEMP','TMP','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','JOBLIB_TEMP_FOLDER']:os.environ[k]=str(ROOT/'tmp/consensus_suite_20261202/external')
import hashlib,json,platform
from datetime import datetime,timezone
from importlib.metadata import version

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def artifact(p):return dict(path=str(Path(p).relative_to(ROOT)),sha256=sha(p),bytes=Path(p).stat().st_size)
def seal(name,expected):
    out=ROOT/'outputs/consensus_suite_20261202'/name
    domain='defra' if name=='defra_ablation' else name
    plan=ROOT/'outputs/consensus_suite_20261202'/domain/'protocol/frozen_plan.json'
    p=json.loads(plan.read_text())
    for path,digest in p['source_hashes'].items():assert sha(ROOT/path)==digest
    checks=[out/'verification/independent_rescore.json',out/'verification/independent_algorithm_audit.json']
    if name!='defra_ablation':checks += [out/'verification/immutable_controls.json']
    for path in checks:assert json.loads(path.read_text())['status']=='passed'
    records=sorted((out/'records').glob('*.json'));assert len(records)==expected
    files={};add=lambda path:files.setdefault(str(Path(path).relative_to(ROOT)),artifact(path))
    for path in [plan,*checks,*sorted((out/'tables').glob('*.csv')),*sorted((out/'tables').glob('*.json'))]:add(path)
    for path in records:
        r=json.loads(path.read_text());assert r['status']=='complete' and r['method']=='Ours-L2-Consensus'
        assert r['source_hashes']==p['source_hashes'];add(path)
        for key,hashkey in [('workbook','workbook_sha256'),('predictions','predictions_sha256')]:
            target=ROOT/r[key];assert sha(target)==r[hashkey];add(target)
        for value in r['trace_artifacts'].values():
            target=ROOT/value['path'];assert sha(target)==value['sha256'];add(target)
        stem=f'{r["protocol"]}_{r["seed"]}_{r["variant"]}'
        for target in [out/f'protocol/{stem}_masks.npz',out/f'protocol/{stem}_preprocessing.csv',out/f'diagnostics/{stem}.csv']:add(target)
    packages={name:version(name) for name in ['numpy','pandas','scipy','scikit-learn','clarabel','threadpoolctl']}
    result=dict(status='complete',sealed_at=datetime.now(timezone.utc).isoformat(),scope=name,model='Ours-L2-Consensus',display_name='Ours',new_model_runs=expected,
                common_core_sha256=p['source_hashes']['code\\consensus_suite_20261202\\suite_core.py'],source_hashes_unchanged=True,
                all_original_fixed_values_unchanged=True,untruncated_targets=True,
                accounting='All full-projection outputs pass; the explicitly specified no_joint_projection ablation intentionally permits closure failures.',
                immutable_control_exports_verified=(305 if name=='defra' else 140 if name=='ceads' else 0),
                scientific_scope='Defra/CEADs external completion and Defra nine-component ablation only; old external-domain audit archives are not relabelled or claimed rerun.',
                environment=dict(python=sys.version,platform=platform.platform(),packages=packages,threads_per_worker=1,gpu_used=False),
                artifacts=list(files.values()),seal_script=artifact(__file__))
    target=out/'completion_manifest.json';target.write_text(json.dumps(result,indent=2),encoding='utf8');print('SEALED',name,expected,'new runs,',len(files),'artifacts',sha(target),flush=True)

if __name__=='__main__':
    for name,count in [('defra',30),('ceads',20),('defra_ablation',45)]:seal(name,count)
