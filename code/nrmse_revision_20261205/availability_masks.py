"""Metadata-only replacement for a validation view with unsupported row coverage.

Two meta banks are retained. A parent with an entirely unobserved response row
uses whole-response hiding for its first bank. Other parents keep both original
masks byte for byte. No source values or outer target labels are inspected.
"""
import hashlib,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/supplemental_pydeps'))
import numpy as np
RATE=.16
SEED_OFFSET=97423
def array_sha(a):
    a=np.asarray(a);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()
def validation_masks(safe,seed,original_masks):
    fixed=np.asarray(safe.fixed_mask)
    if fixed.dtype!=bool or fixed.ndim!=2 or len(safe.data.features)!=fixed.shape[1]:raise ValueError('Boolean response mask and static feature names required')
    if [name for name,_ in original_masks]!=['pattern_matched','source_family']:raise ValueError('Original two-view order required')
    original=[(name,np.asarray(mask)) for name,mask in original_masks]
    for name,mask in original:
        if mask.dtype!=bool or mask.shape!=fixed.shape or np.any(mask&~fixed):raise ValueError('Original validation target escaped known pool')
    visible=fixed.any(axis=1);known=np.flatnonzero(visible);empty=~visible
    triggered=bool(empty.any())
    trace={'policy':'availability_matched_two_view_v1','trigger':'any parent response row has zero fixed modeled entries','parent_rows':len(fixed),'parent_empty_response_rows':int(empty.sum()),'eligible_known_rows':int(visible.sum()),'triggered':triggered,'outer_test_labels_read':False,'response_values_read':False,'rate':RATE,'seed_offset':SEED_OFFSET,'country_codes_used':False}
    if not triggered or len(known)<2:
        trace.update(first_view='original_pattern_matched',whole_row_cap_exemption=False,reason='parent_has_no_empty_response_row' if not triggered else 'fewer_than_two_known_rows',original_masks_byte_exact=True)
        return [(name,mask.copy()) for name,mask in original],trace
    count=min(len(known)-1,max(1,int(np.floor(RATE*len(known)))))
    selected=np.random.default_rng(int(seed)+SEED_OFFSET).permutation(known)[:count]
    selected_rows=np.zeros(len(fixed),bool);selected_rows[selected]=True
    val=fixed&selected_rows[:,None];remaining=fixed&~val
    if not val.any() or np.any(val&~fixed) or remaining[selected].any() or val[empty].any():raise AssertionError('Whole-response mask failed its role contract')
    trace.update(first_view='whole_response',whole_row_cap_exemption=True,minimum18_per_column_required=False,selected_rows=sorted(selected.tolist()),selected_rows_sha256=array_sha(selected_rows),validation_target_events=int(val.sum()),validation_rows=int(val.any(axis=1).sum()),validation_zero_response_rows=int((val.any(axis=1)&~remaining.any(axis=1)).sum()),columns_with_zero_fit=int((remaining.sum(axis=0)==0).sum()),columns_below18_after_fit=int((remaining.sum(axis=0)<18).sum()),held_parent_empty_rows_selected=0,original_source_family_mask_byte_exact=True)
    return [('pattern_matched',val),('source_family',original[1][1].copy())],trace
