"""Metadata-authorized source units <-> canonical fractions, outside models.

This module never selects a unit from numerical magnitudes or fit/test roles.
It does not open a real workbook/map or call an estimator on import.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,os,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];TEMP=ROOT/'outputs/model_revision_20261203_units/tmp';TEMP.mkdir(parents=True,exist_ok=True)
for key in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','XDG_CONFIG_HOME','JOBLIB_TEMP_FOLDER']:os.environ[key]=str(TEMP)
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
for directory in [ROOT/'tools/supplemental_pydeps',ROOT/'code/supplemental_20261030',ROOT/'code']:
    if str(directory) not in sys.path:sys.path.insert(0,str(directory))
import numpy as np
import pandas as pd
VERSION='static-cell-fraction-codec-v1'
RESOLVED='resolved_observed_unit';EXPORT='declared_missing_export_unit'

def array_sha(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.shape).encode()+a.dtype.str.encode()+a.tobytes()).hexdigest()
def object_sha(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def readonly(a):
    value=np.array(a,copy=True);value.flags.writeable=False;return value
def _bool(a,shape,label):
    a=np.asarray(a)
    if a.dtype!=bool or a.shape!=shape:raise ValueError('Invalid Boolean '+label)
    return a

@dataclass(frozen=True)
class SourceUnitsView:
    """Evaluator-owned source labels/factors; never put this inside a Bundle."""
    raw_original_values:np.ndarray
    raw_per_canonical:np.ndarray
    observed_mask:np.ndarray
    continuous_percentage_columns:np.ndarray
    features:tuple[str,...]
    row_ids:tuple[str,...]
    workbook_sha256:str
    metadata_map_sha256:str
    raw_values_sha256:str
    canonical_values_sha256:str
    codec_signature:str

def build_view(raw_values,features,row_ids,continuous_percentage_columns,metadata_map,*,workbook_sha256):
    """Require a fully resolved, value-independent authority; return canon/view.

    The map is registered externally. It contains source fingerprints, not a
    statistical unit detector. Observed and missing-cell evidence are distinct.
    """
    raw=np.array(raw_values,dtype=np.float64,copy=True)
    if raw.ndim!=2 or np.isinf(raw).any():raise ValueError('Finite/NaN two-dimensional source values required')
    n,p=raw.shape;features=tuple(features);row_ids=tuple(row_ids);pct=_bool(continuous_percentage_columns,(p,),'continuous-percentage columns')
    if len(features)!=p or len(set(features))!=p or any(not isinstance(x,str) for x in features):raise ValueError('Unique ordered feature names required')
    if len(row_ids)!=n or len(set(row_ids))!=n or any(not isinstance(x,str) for x in row_ids):raise ValueError('Unique ordered row identities required')
    doc=metadata_map;observed=np.isfinite(raw)
    if (doc.get('version')!=VERSION or doc.get('status')!='complete_static_unit_authority'
        or doc.get('workbook_sha256')!=workbook_sha256 or len(workbook_sha256)!=64
        or doc.get('features')!=list(features) or doc.get('row_ids')!=list(row_ids)
        or doc.get('raw_values_sha256')!=array_sha(raw)
        or doc.get('continuous_percentage_features')!=[f for f,b in zip(features,pct) if b]
        or doc.get('unresolved_cells')!=[] or doc.get('factor_decision_uses_numeric_response_values') is not False):raise ValueError('Incomplete/mismatched static source-unit authority')
    factors=np.ones_like(raw);seen=set();by_feature={f:j for j,f in enumerate(features)}
    cells=doc.get('cells')
    if not isinstance(cells,list):raise ValueError('Explicit complete continuous-percentage cell map required')
    for item in cells:
        i=item.get('row_index');feature=item.get('feature');j=by_feature.get(feature)
        if isinstance(i,bool) or not isinstance(i,int) or not 0<=i<n or j is None or not pct[j] or (i,j) in seen:raise ValueError('Duplicate/invalid cell unit entry')
        status=RESOLVED if observed[i,j] else EXPORT
        factor=item.get('raw_per_canonical')
        if (item.get('status')!=status or isinstance(factor,bool) or factor not in (1,1.,100,100.)
            or not isinstance(item.get('evidence'),str) or not item['evidence'].strip()
            or item.get('row_id')!=row_ids[i] or item.get('value_used_for_unit_decision') is not False):raise ValueError('Unknown/mismatched cell unit or evidence')
        factors[i,j]=float(factor);seen.add((i,j))
    if len(seen)!=n*int(pct.sum()):raise ValueError('Every observed/missing percentage cell needs a unit/export decision')
    canonical=raw/factors
    signature=object_sha({'version':VERSION,'workbook_sha256':workbook_sha256,'metadata_map_sha256':object_sha(doc),
        'raw_values_sha256':array_sha(raw),'canonical_values_sha256':array_sha(canonical),'factor_sha256':array_sha(factors),
        'features':features,'row_ids':row_ids,'continuous_percentage_columns_sha256':array_sha(pct)})
    view=SourceUnitsView(readonly(raw),readonly(factors),readonly(observed),readonly(pct),features,row_ids,workbook_sha256,object_sha(doc),array_sha(raw),array_sha(canonical),signature)
    return canonical,view

def validate_view(view):
    raw=view.raw_original_values;f=view.raw_per_canonical
    if (not isinstance(view,SourceUnitsView) or raw.shape!=f.shape or raw.dtype!=np.float64 or f.dtype!=np.float64
        or any(a.flags.writeable for a in [raw,f,view.observed_mask,view.continuous_percentage_columns])
        or not np.array_equal(np.isfinite(raw),view.observed_mask) or not np.isfinite(f).all() or (f<=0).any()
        or array_sha(raw)!=view.raw_values_sha256 or array_sha(raw/f)!=view.canonical_values_sha256):raise ValueError('Source view changed or malformed')
    expected=object_sha({'version':VERSION,'workbook_sha256':view.workbook_sha256,'metadata_map_sha256':view.metadata_map_sha256,
        'raw_values_sha256':view.raw_values_sha256,'canonical_values_sha256':view.canonical_values_sha256,'factor_sha256':array_sha(f),
        'features':view.features,'row_ids':view.row_ids,'continuous_percentage_columns_sha256':array_sha(view.continuous_percentage_columns)})
    if expected!=view.codec_signature:raise ValueError('Source view signature mismatch')

def observation_quality(view):
    """Report canonical bound conflicts without changing/removing observations."""
    validate_view(view);canonical=view.raw_original_values/view.raw_per_canonical
    conflict=view.observed_mask&view.continuous_percentage_columns[None,:]&((canonical<0)|(canonical>1))
    return {'observations_preserved':int(view.observed_mask.sum()),'canonical_fraction_out_of_bounds':int(conflict.sum()),
        'conflicts':[{'row_index':int(i),'row_id':view.row_ids[i],'feature':view.features[j],'canonical_value':float(canonical[i,j])} for i,j in zip(*np.where(conflict))],
        'observations_clipped_removed_or_reinterpreted':False,'study_handling_must_be_preregistered':True}

def source_values(canonical_prediction,view,fixed_mask):
    """Convert a delivered canonical state, restoring fixed source labels."""
    validate_view(view);prediction=np.asarray(canonical_prediction,float);fixed=_bool(fixed_mask,view.observed_mask.shape,'fixed mask')
    if prediction.shape!=fixed.shape or not np.isfinite(prediction).all() or (fixed&~view.observed_mask).any():raise ValueError('Invalid canonical prediction/fixed scope')
    with np.errstate(over='ignore',invalid='ignore'):out=prediction*view.raw_per_canonical
    if not np.isfinite(out).all():raise ValueError('Source conversion overflowed')
    out[fixed]=view.raw_original_values[fixed]
    if out[fixed].tobytes()!=view.raw_original_values[fixed].tobytes():raise AssertionError('Fixed source bytes changed')
    return out

def canonical_values(delivered_source,view,*,fixed_mask=None):
    validate_view(view);values=np.asarray(delivered_source,float)
    if values.shape!=view.observed_mask.shape or not np.isfinite(values).all():raise ValueError('Delivered source matrix invalid')
    if fixed_mask is not None:
        fixed=_bool(fixed_mask,values.shape,'fixed mask')
        if (fixed&~view.observed_mask).any() or values[fixed].tobytes()!=view.raw_original_values[fixed].tobytes():raise ValueError('Delivered fixed source observations changed')
    return values/view.raw_per_canonical

def write_source_csv(path,canonical_prediction,view,fixed_mask):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT/'outputs/model_revision_20261203_units'):raise PermissionError('Source CSV output must stay in the new isolated units output tree')
    path.parent.mkdir(parents=True,exist_ok=True);values=source_values(canonical_prediction,view,fixed_mask)
    # Preserve the sign of observed zero through CSV type inference as well.
    def format_float(value):return ('-0.0' if np.signbit(value) else '0.0') if value==0 else format(value,'.17g')
    pd.DataFrame(values,columns=view.features).to_csv(path,index=False,float_format=format_float)
    return {'path':str(path.relative_to(ROOT)).replace('\\','/'),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'codec_signature':view.codec_signature}

def read_source_csv(path,view,fixed_mask):
    frame=pd.read_csv(path,float_precision='round_trip',dtype=np.float64)
    if frame.columns.tolist()!=list(view.features) or len(frame)!=len(view.row_ids):raise ValueError('Source CSV row/column layout changed')
    return canonical_values(frame.to_numpy(float),view,fixed_mask=fixed_mask)

def protocol_identity(view,*,unit_protocol_id,study_registration_sha256):
    """An evaluator/cache identity, never an extra model-side numeric feature."""
    validate_view(view)
    if not isinstance(unit_protocol_id,str) or not unit_protocol_id.startswith('canonical-fraction-') or len(study_registration_sha256)!=64:raise ValueError('Explicit new canonical-unit study authority required')
    return {'unit_protocol_id':unit_protocol_id,'study_registration_sha256':study_registration_sha256,'codec_version':VERSION,
        'source_workbook_sha256':view.workbook_sha256,'raw_schema_values_sha256':view.raw_values_sha256,
        'canonical_schema_values_sha256':view.canonical_values_sha256,'feature_order_sha256':object_sha(list(view.features)),
        'row_order_sha256':object_sha(list(view.row_ids)),'metadata_map_sha256':view.metadata_map_sha256,
        'factor_map_sha256':array_sha(view.raw_per_canonical),'codec_signature':view.codec_signature}

def make_cache_envelope(view,*,unit_protocol_id,study_registration_sha256,payload_sha256,fresh_execution_receipt):
    """Wrap a newly executed canonical pipeline result; this never fits/reuses it.

    Calling driver owns the actual fresh execution and its pinned receipt. Safe
    input equality alone is expressly insufficient authority to reuse old fits.
    """
    identity=protocol_identity(view,unit_protocol_id=unit_protocol_id,study_registration_sha256=study_registration_sha256)
    receipt=fresh_execution_receipt
    if (len(payload_sha256)!=64 or not isinstance(receipt,dict) or receipt.get('status')!='complete'
        or receipt.get('new_canonical_execution') is not True or receipt.get('old_fitted_cache_reused') is not False
        or receipt.get('unit_identity')!=identity or not isinstance(receipt.get('execution_id'),str) or not receipt['execution_id']
        or not isinstance(receipt.get('source_sha256'),dict) or not receipt['source_sha256']):raise ValueError('Actual fresh canonical execution receipt required; no old cache compatibility fallback')
    return {'status':'fresh_canonical_cache','unit_identity':identity,'payload_sha256':payload_sha256,'fresh_execution_receipt':receipt,
        'fresh_execution_receipt_sha256':object_sha(receipt),'old_cache_allowed':False}

def validate_cache_envelope(envelope,view,*,unit_protocol_id,study_registration_sha256,payload_sha256):
    expected=protocol_identity(view,unit_protocol_id=unit_protocol_id,study_registration_sha256=study_registration_sha256)
    if (not isinstance(envelope,dict) or envelope.get('status')!='fresh_canonical_cache' or envelope.get('old_cache_allowed') is not False
        or envelope.get('unit_identity')!=expected or envelope.get('payload_sha256')!=payload_sha256):raise ValueError('Legacy/different unit-protocol cache refused, even for identical model inputs')
    receipt=envelope.get('fresh_execution_receipt')
    rebuilt=make_cache_envelope(view,unit_protocol_id=unit_protocol_id,study_registration_sha256=study_registration_sha256,payload_sha256=payload_sha256,fresh_execution_receipt=receipt)
    if rebuilt!=envelope:raise ValueError('Canonical cache receipt changed')
    return True
