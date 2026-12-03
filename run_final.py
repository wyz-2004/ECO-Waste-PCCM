"""Integrity/import preflight for the current paper source archive; no fitting."""
from pathlib import Path
import argparse,hashlib,importlib.metadata,importlib.util,json,os,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def safe_path(name):
    p=(ROOT/name).resolve()
    if not p.is_relative_to(ROOT):raise ValueError('Manifest path escaped repository')
    return p
def verify_source():
    manifest=read(ROOT/'RELEASE_MANIFEST.json');seen=set()
    for r in manifest['files']:
        if r['path'] in seen:raise ValueError('Duplicate manifest path')
        seen.add(r['path']);p=safe_path(r['path'])
        if not p.is_file() or p.stat().st_size!=r['bytes'] or sha(p)!=r['sha256']:raise RuntimeError('Release file changed: '+r['path'])
    source=read(ROOT/'SOURCE_MANIFEST.json')
    for r in source['files']:
        if not r['original_bytes_preserved'] or sha(safe_path(r['path']))!=r['sha256']:raise RuntimeError('Scientific source differs')
    return len(seen)
def preflight():
    count=verify_source();config=read(ROOT/'config/final_model.json');doc=read(ROOT/'metadata/units/canonical_codec_document.json')
    signature=hashlib.sha256(json.dumps(doc,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    if signature!=config['unit_identity']['metadata_map_sha256']:raise RuntimeError('Canonical metadata differs')
    for k in ['TMP','TEMP','TMPDIR','XDG_CACHE_HOME','XDG_CONFIG_HOME','MPLCONFIGDIR','JOBLIB_TEMP_FOLDER']:os.environ[k]=str(ROOT/'tmp')
    (ROOT/'tmp').mkdir(parents=True,exist_ok=True)
    for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
    os.environ['ECOWASTE_PROJECT_ROOT']=str(ROOT);os.environ['PYTHONDONTWRITEBYTECODE']='1'
    for p in ['code','code/supplemental_20261030','code/consensus_suite_20261202','code/model_revision_20261203','code/model_revision_20261203_round2']:
        sys.path.insert(0,str(ROOT/p))
    def load(name,p):
        s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
    unit=load('_paper_single_canonical_protocol',ROOT/'code/model_revision_20261203_units/protocol.py')
    model=load('_paper_final_r2',ROOT/'code/model_revision_20261203_round2/model.py')
    assert config['model']=='semantic_joint_router' and config['fixed_kwargs']=={'candidate':'semantic_joint_router'}
    assert 'semantic_joint_router' in model.IDS and callable(model.predict)
    assert unit.canonical_split.__globals__ is unit.canonical_sanitize.__globals__
    dependency_names=['common','models','suite_core','protocol_guard','masked_knn','validation','encoded_projection',
      'expert_bank','encoded_classifier','tree_experts','ecowaste_core','run_experiment','run_topvenue_method_comparison','ablation_controls']
    imported_sources={name:Path(sys.modules[name].__file__).resolve() for name in dependency_names}
    if not all(p.is_relative_to(ROOT/'code') for p in imported_sources.values()):raise RuntimeError('Import escaped the packaged source closure')
    names=['numpy','pandas','scipy','scikit-learn','threadpoolctl','openpyxl']
    versions={name:importlib.metadata.version(name) for name in names}
    return {'status':'passed','manifest_files_verified':count,'selected':'semantic_joint_router','selected_module_imported':True,
      'canonical_callbacks_imported_from_single_instance':True,'unit_metadata_signature_matches_formal':True,
      'packaged_dependency_imports':{name:p.relative_to(ROOT).as_posix() for name,p in imported_sources.items()},
      'installed_versions':versions,'raw_workbook_opened':False,'canonical_values_converted':False,'expert_fits':0,'scores_computed':0,
      'portable_real_end_to_end_validated':False}
def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true');g.add_argument('--verify-source',action='store_true');g.add_argument('--show-entrypoint',action='store_true');a=p.parse_args()
    if a.preflight:result=preflight()
    elif a.verify_source:result={'status':'passed','manifest_files_verified':verify_source(),'expert_fits':0,'scores_computed':0}
    else:verify_source();result=read(ROOT/'config/final_model.json')
    print(json.dumps(result,ensure_ascii=True,indent=2))
if __name__=='__main__':main()
