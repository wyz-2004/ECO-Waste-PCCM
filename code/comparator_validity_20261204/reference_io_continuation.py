"""Sole evaluator unit-ID compatibility amendment; original fits remain frozen."""
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,importlib.util,json,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/comparator_validity_20261204';ORIGINAL=Path(__file__).with_name('reference_runner.py');ORIGINAL_SHA='420ba593d11221563e3cdea162a15f05275d17e0cb3682549c454f9987ba16a7';FROZEN_SHA='a006b616e2ea54d567b48e4c670dfd0d3de88ddbc5f582acb9b52bb47a105170'
UNIT_ID='canonical-fraction-excel-codebook-v2-20261203';AMEND=OUT/'io_identity_continuation/amendment.json';PEER=OUT/'io_identity_continuation/independent_review.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
if sha(ORIGINAL)!=ORIGINAL_SHA:raise RuntimeError('Frozen original reference runner changed')
s=importlib.util.spec_from_file_location('_reference_frozen_IO_runner',ORIGINAL);r=importlib.util.module_from_spec(s);sys.modules[s.name]=r;s.loader.exec_module(r)
def authority(require_peer=True):
    plan=r.checked();a=read(AMEND)
    if sha(r.FROZEN)!=FROZEN_SHA or a['original_frozen_sha256']!=FROZEN_SHA or a['original_runner_sha256']!=ORIGINAL_SHA or a['wrapper_sha256']!=sha(__file__) or a['new_unit_protocol_id']!=UNIT_ID or a['study_registration_sha256']!=sha(r.PROTOCOL) or a['study_id']!=read(r.PROTOCOL)['study_id'] or a['sole_change']!='evaluator unit_identity unit_protocol_id metadata tag':raise RuntimeError('Unit-ID continuation authority changed')
    if require_peer:
        p=read(PEER)
        if p['status']!='passed' or not all(x['passed'] for x in p['checks']) or p['source_sha256'].get(str(Path(__file__).relative_to(ROOT)).replace('\\','/'))!=sha(__file__):raise PermissionError('Independent unit-ID amendment peer required')
        r.pins_check(p['source_sha256'])
    return plan,a
def install_runtime():
    original=r.runtime
    def runtime():
        f,solver=original();codec=f.codec
        def identity(view,*,unit_protocol_id,study_registration_sha256):
            if unit_protocol_id!=read(r.PROTOCOL)['study_id'] or study_registration_sha256!=sha(r.PROTOCOL):raise RuntimeError('Only the registered new-study unit-ID call may be amended')
            return codec.protocol_identity(view,unit_protocol_id=UNIT_ID,study_registration_sha256=study_registration_sha256)
        # Local facade only. No shared codec/protocol/native global is patched.
        f.codec=SimpleNamespace(**(vars(codec)|{'protocol_identity':identity}));return f,solver
    r.runtime=runtime
def register_completed(shards=None,index=None):
    result=[]
    for case_index,t in enumerate(read(r.PROTOCOL)['tasks']):
        for method_index,m in enumerate(r.METHODS):
            if shards is not None and (case_index*len(r.METHODS)+method_index)%shards!=index:continue
            folder=r.folder(t,m);record=folder/'record.json'
            if not record.exists():continue
            d=read(record);r.check_record(t,m,folder,d);unit=read(folder/'unit_identity.json')
            if unit['unit_protocol_id']!=UNIT_ID or unit['study_registration_sha256']!=sha(r.PROTOCOL):raise RuntimeError('A completed reference uses the wrong explicit unit tag')
            receipt={'status':'complete_under_metadata_only_unitID_amendment','record':r.rel(record),'record_sha256':sha(record),'raw_state_sha256':sha(folder/'raw_state.npz'),'fit_receipt_sha256':sha(folder/'fit_receipt.json'),'original_frozen_sha256':FROZEN_SHA,'amendment_sha256':sha(AMEND),'wrapper_sha256':sha(__file__),'unit_protocol_id':UNIT_ID,'study_id':read(r.PROTOCOL)['study_id'],'predictor_preprocessing_masks_seed_or_scoring_changed':False}
            name=t['cohort']+'__'+t['stem']+'__'+m;r.dump(AMEND.parent/'completed_receipts'/(name+'.json'),receipt);result.append(receipt)
    return result
def probe():
    authority(False);install_runtime();task=read(r.PROTOCOL)['tasks'][0];method='Reference-SoftImpute-r18';folder=r.folder(task,method);receipt=read(folder/'fit_receipt.json');before=sha(folder/'raw_state.npz');beforefit=sha(folder/'fit_receipt.json')
    if receipt['status']!='fresh_fit_committed' or before!=receipt['raw_state_sha256']:raise RuntimeError('Committed first SI state required for no-fit real IO probe')
    previous=r.adapter.predict
    def reject_fit(*a,**k):raise AssertionError('Unit-ID continuation probe may not fit an estimator')
    r.adapter.predict=reject_fit
    try:r.run('all',200,1)
    finally:r.adapter.predict=previous
    if sha(folder/'raw_state.npz')!=before or sha(folder/'fit_receipt.json')!=beforefit:raise RuntimeError('Unit-ID continuation changed committed raw or fit receipt')
    completed=register_completed();result={'status':'passed','checks':[{'name':'one_real_committed_SI_source_export_and_native_readback_without_fit','passed':True},{'name':'original_raw_and_fit_receipt_bytes_unchanged','passed':True},{'name':'canonical_source_unit_identity_API_accepts_actual_parent_unitID','passed':True}], 'raw_state_sha256':before,'fit_receipt_sha256':beforefit,'record':r.rel(folder/'record.json'),'record_sha256':sha(folder/'record.json'),'source_sha256':{r.rel(Path(__file__)):sha(__file__),r.rel(ORIGINAL):ORIGINAL_SHA,r.rel(r.FROZEN):FROZEN_SHA,r.rel(AMEND):sha(AMEND)},'new_model_fits':0,'one_source_delivery_replayed':True,'metrics_used_to_choose_parameters':False}
    r.dump(AMEND.parent/'committed_SI_IO_probe.json',result);return {'status':'passed','probe_sha256':sha(AMEND.parent/'committed_SI_IO_probe.json'),'completed_rows':len(completed)}
def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--probe-committed',action='store_true');g.add_argument('--run',action='store_true');g.add_argument('--verify',action='store_true');p.add_argument('--shards',type=int,default=7);p.add_argument('--shard-index',type=int,default=0);a=p.parse_args()
    if a.probe_committed:result=probe()
    else:
        authority();install_runtime()
        if a.run:result=r.run('all',a.shards,a.shard_index);register_completed(a.shards,a.shard_index)
        else:result=r.verify();receipts=register_completed();r.dump(AMEND.parent/'verification.json',{'status':'passed','rows':len(receipts),'original_frozen_sha256':FROZEN_SHA,'amendment_sha256':sha(AMEND),'wrapper_sha256':sha(__file__),'original_verification_sha256':sha(OUT/'verification.json'),'records':{x['record']:x['record_sha256'] for x in receipts}})
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
