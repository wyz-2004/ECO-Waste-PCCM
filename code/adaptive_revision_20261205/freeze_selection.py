"""Root's evidence-based final development selection; no test drawing or fit."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,importlib.util,json,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/adaptive_revision_20261205'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def verify_report(p):
    d=read(p)
    if d.get('status')!='passed' or not d.get('checks') or not all(c.get('passed') is True for c in d['checks']):
        raise PermissionError('A nonempty passed independent certificate is required: '+rel(p))
    for n,h in d.get('source_sha256',{}).items():
        if sha(ROOT/n)!=h:raise PermissionError('Certificate source drift: '+n)
    return d

def main():
    authority=OUT/'FINAL_PREDICTOR_SELECTION.json'
    if authority.exists():raise PermissionError('Final authority already exists; do not overwrite or reselect')
    for p in [OUT/'formal/mask_generation_claim.json',OUT/'formal/protocol.json',OUT/'formal/review_execution/review_seeds.json']:
        if p.exists():raise PermissionError('The development choice must precede new confirmation masks')
    summary_path=OUT/'relaxation_development/development_summary.json'
    audit_path=OUT/'relaxation_development/independent_numeric_audit/audit.json'
    summary=read(summary_path);audit=verify_report(audit_path)
    selected=summary['provisional_selection'];reference=summary['reference']
    independent=audit['provisional_selection']
    same=(selected.keys()==independent.keys() and selected['name']==independent['name'] and selected['tasks']==independent['tasks'] and
          all(abs(selected[k]-independent[k])<=1e-12*max(1.,abs(independent[k])) for k in ['mean_MAE','mean_MSE','mean_RMSE','balanced_score']))
    if not same or selected['name']!='lambda0.0_both':
        raise PermissionError('Exactly the independently recomputed prespecified selection is required')
    peer_path=OUT/'final_candidate/independent_review/predictor_peer_review.json'
    peer=verify_report(peer_path)
    encoded_path=OUT/'encoded_independent_audit/audit.json';verify_report(encoded_path)
    spec=importlib.util.spec_from_file_location('_root_adaptive_final_point',HERE/'predictor.py')
    point=importlib.util.module_from_spec(spec);sys.modules[spec.name]=point;spec.loader.exec_module(point)
    pins=point.source_hashes()
    if peer['source_sha256'].get(rel(HERE/'predictor.py'))!=sha(HERE/'predictor.py'):
        raise PermissionError('Final complete predictor peer must bind the current actual wrapper')
    for p in [HERE/'review_ranker.py',HERE/'review_policy.py',Path(__file__)]:pins[rel(p)]=sha(p)
    value={
        'status':'approved_training_selected_reference_relaxation',
        'frozen_utc':datetime.now(timezone.utc).isoformat(),
        'model_id':'reference_relaxation_20261205_final','H':11,
        'proposal_lambda':0.0,'fit_views':'both','encoded_head':'literal_old_mse',
        'selection_metrics':{
            'candidate_macro_MAE':selected['mean_MAE'],'reference_macro_MAE':reference['mean_MAE'],
            'candidate_mean_RMSE':selected['mean_RMSE'],'reference_mean_RMSE':reference['mean_RMSE'],
        },
        'training_evidence_path':rel(summary_path),'training_evidence_sha256':sha(summary_path),
        'independent_numeric_audit_path':rel(audit_path),'independent_numeric_audit_sha256':sha(audit_path),
        'implementation_peer_path':rel(peer_path),'implementation_peer_sha256':sha(peer_path),
        'encoded_decision_audit_path':rel(encoded_path),'encoded_decision_audit_sha256':sha(encoded_path),
        'source_sha256':pins,
        'selection_scope':'Fifteen historical training-only meta tasks, four reference-relaxation candidates; equal-task mean MAE/RMSE noninferiority and prespecified balanced ranking.',
        'encoded_decision':'Both prospective encoded-head changes failed the dual-risk development rule; retain and recompute the literal existing MSE selector with categorical projection.',
        'test_result_selection_allowed':False,'new_confirmation_masks_at_selection':0,
        'fresh_evaluation_required':True,'overall_SOTA_established':False,
    }
    with authority.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    point.require_final_selection(authority)
    print(json.dumps({'status':value['status'],'authority_sha256':sha(authority),'selected':selected,'new_masks':0,'model_fits':0}))
if __name__=='__main__':main()
