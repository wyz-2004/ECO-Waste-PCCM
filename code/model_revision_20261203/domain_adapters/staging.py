"""Read sealed Defra/CEADs inputs; route every runtime write to new staging.

Never imports external_runner, defra or external_ceads_domain. CEADs projection
functions alone are compiled unchanged from their sealed source AST. No raw-XLSX
loader, old OUT assignment, old directory creation or old result scorer executes.
"""
from __future__ import annotations

import ast
import copy
from contextlib import contextmanager
from dataclasses import dataclass
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import warnings

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
STAGE_ROOT = (ROOT/'outputs/model_revision_20261203/domain_staging').resolve()
SEALED_ROOT = ROOT/'outputs/consensus_suite_20261202'
CEADS_SOURCE = ROOT/'code/consensus_suite_20261202/external_ceads_domain.py'
for path in [ROOT/'tools/supplemental_pydeps',ROOT/'tools/ems_figure_pydeps',
             ROOT/'code/supplemental_20261030',ROOT/'code']:
    if str(path) not in sys.path:
        sys.path.insert(0,str(path))
import numpy as np
import pandas as pd
import common

# suite_core.projection_context temporarily replaces common.fixed_projection
# with the supplied callback. Keep the original function object so the Defra
# callback cannot call itself recursively through that temporary assignment.
_CITY_PROJECTION = common.fixed_projection

_GUARD_LOCK = threading.RLock()
_GUARD_DEPTH = 0
_GUARD_EVENTS = []
_HOOK_INSTALLED = False
_RUNTIME_READ_ROOTS = {Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve(),
                       Path(sys.executable).resolve().parent}
if os.environ.get('SystemRoot'):
    _RUNTIME_READ_ROOTS.add(Path(os.environ['SystemRoot']).resolve())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _path(value):
    if isinstance(value,int):
        return value
    return Path(os.fsdecode(value)).resolve()


def _under(path,root):
    return path==root or path.is_relative_to(root)


def assert_stage_write(path, *, mkdir=False):
    resolved = _path(path)
    if isinstance(resolved,int):
        if resolved in (0,1,2):
            return
        raise PermissionError('Unresolved file descriptors are not writable in staging')
    # Permit only creation of the required ancestor directories, never ancestor files.
    ancestor_mkdir = mkdir and STAGE_ROOT.is_relative_to(resolved) and _under(resolved,ROOT/'outputs')
    if not _under(resolved,STAGE_ROOT) and not ancestor_mkdir:
        raise PermissionError(f'Runtime write outside external staging: {resolved}')


def assert_stage_read(path):
    resolved = _path(path)
    if isinstance(resolved,int):
        if resolved in (0,1,2):
            return
        raise PermissionError('Unresolved file descriptors are not readable in staging')
    if _under(resolved,ROOT) or any(_under(resolved,base) for base in _RUNTIME_READ_ROOTS):
        return
    raise PermissionError(f'Read outside E workspace/runtime roots: {resolved}')


def _audit(event,args):
    if not _GUARD_DEPTH:
        return
    if event=='open':
        filename,mode,flags = args
        writing = bool(isinstance(mode,str) and any(char in mode for char in 'wax+'))
        writing |= bool(isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:
            assert_stage_write(filename)
            _GUARD_EVENTS.append({'event':event,'path':str(_path(filename))})
        else:
            assert_stage_read(filename)
    elif event in {'os.mkdir','os.remove','os.rmdir','os.chmod','os.chown','os.utime'}:
        assert_stage_write(args[0],mkdir=event=='os.mkdir')
        _GUARD_EVENTS.append({'event':event,'path':str(_path(args[0]))})
    elif event in {'os.rename','os.replace'}:
        assert_stage_write(args[0]);assert_stage_write(args[1])
        _GUARD_EVENTS.append({'event':event,'source':str(_path(args[0])),'destination':str(_path(args[1]))})
    elif event=='shutil.copyfile':
        assert_stage_read(args[0]);assert_stage_write(args[1])
    elif event in {'os.link','os.symlink','subprocess.Popen','os.system'}:
        raise PermissionError(f'{event} is forbidden inside the staging I/O guard')
    elif event in {'os.listdir','os.scandir'} and args and args[0] is not None:
        assert_stage_read(args[0])


@contextmanager
def staging_io_guard():
    """Fail closed on Python-visible writes outside STAGE_ROOT or user-C reads.

    This is an accidental-I/O boundary, not a sandbox for malicious native code.
    Unknown fd-only I/O and subprocesses fail closed. Use one worker process for
    guarded candidate calls; do not overlap unrelated threaded I/O in it.
    """
    global _HOOK_INSTALLED,_GUARD_DEPTH
    with _GUARD_LOCK:
        if not _HOOK_INSTALLED:
            sys.addaudithook(_audit)
            _HOOK_INSTALLED = True
        previous_env = {}
        keys = ['TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','JOBLIB_TEMP_FOLDER',
                'TORCH_HOME','HF_HOME','HUGGINGFACE_HUB_CACHE','NUMBA_CACHE_DIR']
        threads = ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                   'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS']
        previous_tempdir = tempfile.tempdir
        _GUARD_DEPTH += 1
        try:
            STAGE_ROOT.mkdir(parents=True,exist_ok=True)
            temp = STAGE_ROOT/'tmp'
            temp.mkdir(exist_ok=True)
            for key in keys+threads:
                previous_env[key] = os.environ.get(key)
                os.environ[key] = '1' if key in threads else str(temp)
            tempfile.tempdir = None
            yield
        finally:
            tempfile.tempdir = previous_tempdir
            for key,value in previous_env.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value
            _GUARD_DEPTH -= 1


def _read_json(path):
    return json.loads(Path(path).read_text('utf-8'))


def _ceads_functions():
    source = CEADS_SOURCE.read_text('utf-8')
    tree = ast.parse(source)
    nodes = [node for node in tree.body if isinstance(node,ast.FunctionDef)
             and node.name in {'plan_projection','project'}]
    if {node.name for node in nodes}!={'plan_projection','project'}:
        raise AssertionError('The sealed CEADs projection definitions changed')
    forbidden = {'OUT','old','load','Path','open','dump','to_csv','to_excel','mkdir','write_text','write_bytes'}
    for node in nodes:
        identifiers = {part.id for part in ast.walk(node) if isinstance(part,ast.Name)}
        attributes = {part.attr for part in ast.walk(node) if isinstance(part,ast.Attribute)}
        if (identifiers|attributes)&forbidden:
            raise AssertionError('The extracted CEADs functions have filesystem/loader dependencies')
    return nodes


def ceads_projection_ast_manifest():
    nodes = _ceads_functions()
    return {'source':str(CEADS_SOURCE.relative_to(ROOT)),'source_sha256':sha(CEADS_SOURCE),
            'functions':{node.name:hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest() for node in nodes},
            'top_level_module_executed':False,'legacy_loader_available':False,
            'ast_transformations':[]}


def _ceads_namespace():
    # Imported only inside an active staging guard; no legacy I/O module imports.
    if not _GUARD_DEPTH:
        raise RuntimeError('CEADs solver initialization requires staging_io_guard')
    deps = ROOT/'outputs/rerun_20261202/ceads/deps'
    if str(deps) not in sys.path:sys.path.insert(0,str(deps))
    from scipy.optimize import linprog
    from scipy import sparse
    import clarabel
    namespace = {'__name__':'isolated_staged_ceads_projection','np':np,'pd':pd,'common':common,
                 'hashlib':hashlib,'warnings':warnings,'linprog':linprog,'sparse':sparse,
                 'clarabel':clarabel,'_plans':{}}
    extracted = ast.Module(body=copy.deepcopy(_ceads_functions()),type_ignores=[])
    exec(compile(ast.fix_missing_locations(extracted),str(CEADS_SOURCE)+'::isolated_ast','exec'),namespace)
    assert 'load' not in namespace and 'OUT' not in namespace and 'old' not in namespace
    return namespace


@dataclass
class PreparedTask:
    domain: str
    protocol: str
    seed: int
    model_seed: int
    test_sha256: str
    fixed_sha256: str
    training_bundle: common.Bundle
    evaluation_bundle: common.Bundle


class StagingDomain:
    def __init__(self,domain,run_id='interface_preflight'):
        if domain not in {'defra','ceads'}:raise ValueError(domain)
        if not run_id or any(char in run_id for char in '/\\:') or '..' in run_id:
            raise ValueError('run_id must be a simple child name')
        self.domain = domain
        self.output = (STAGE_ROOT/domain/run_id).resolve()
        assert_stage_write(self.output)
        self.sealed = SEALED_ROOT/domain
        self.plan_path = self.sealed/'protocol/frozen_plan.json'
        self.preflight_path = self.sealed/'protocol/input_preflight.json'
        self.plan = _read_json(self.plan_path)
        self.preflight = _read_json(self.preflight_path)
        if sha(self.preflight_path)!=self.plan['input_preflight_sha256']:
            raise AssertionError('Sealed input preflight changed')
        self._schema = None
        self._ceads = None
        self._candidate_predict_calls = 0
        self._source_pins = {self.plan_path:sha(self.plan_path),self.preflight_path:sha(self.preflight_path)}
        for name,digest in self.preflight['input_hashes'].items():
            path = self.sealed/'inputs'/name
            if sha(path)!=digest:raise AssertionError(f'Sealed input changed: {path}')
            self._source_pins[path] = digest
        # Preserve the sealed algorithm source; do not load raw XLSX/CSV sources.
        for name,digest in self.plan['source_hashes'].items():
            if str(name).endswith('.py'):
                path = (ROOT/name).resolve()
                if sha(path)!=digest:raise AssertionError(f'Sealed source changed: {path}')
                self._source_pins[path] = digest

    def load_sealed_schema(self):
        """Load only the four hash-pinned snapshots; no fit or raw-source load."""
        if self._schema is not None:return self._schema
        inputs = self.sealed/'inputs'
        wide = pd.read_csv(inputs/'source_unit_workbook.csv.gz',float_precision='round_trip')
        meta = pd.read_csv(inputs/'public_metadata.csv',float_precision='round_trip')
        context = pd.read_csv(inputs/'public_context.csv',float_precision='round_trip')
        dictionary = pd.read_csv(inputs/'feature_dictionary.csv')
        features = list(wide)
        values = wide.to_numpy(float)
        n,p = values.shape
        if (n,p)!=(self.preflight['rows'],self.preflight['features']):
            raise AssertionError('Sealed schema dimensions changed')
        if len(meta)!=n or len(context)!=n or not meta.city_code.is_unique:
            raise AssertionError('Sealed row identifiers/context differ')
        if not set(features)<=set(dictionary.feature):
            raise AssertionError('Feature dictionary no longer covers the sealed columns')
        if self.domain=='defra':
            percent = {f for f in features if f.startswith(('composition_msw_','waste_treatment_','rate__'))}
            evidence = np.zeros((n,p,len(common.base.EVIDENCE_FEATURE_NAMES)))
        else:
            percent = {f for f in features if f.startswith('carbon_share__') or f=='sector_share_emissions'}
            components = [f for f in features if f.startswith('carbon__')]
            required = {'year','sector','sector_key','national_carbon_total',*['national_'+f for f in components]}
            if not required<=set(meta):raise AssertionError('Public CEADs accounting metadata is incomplete')
            if len(components)!=18:raise AssertionError('Sealed Scope-1 component count changed')
            evidence = np.empty((n,p,len(common.base.EVIDENCE_FEATURE_NAMES)))
            evidence[:] = common.base.evidence_feature_vector(None)[None,None,:]
        reliability = np.full((n,p),.55)
        self._schema = common.base.PreparedData(
            city=meta,codebook=dictionary,features=features,percent_features=percent,binary_features=set(),
            raw_values=wide,model_values=values.copy(),observed_mask=np.isfinite(values),
            feature_mean=np.zeros(p),feature_scale=np.ones(p),static_reliability=reliability.copy(),
            reliability=reliability,evidence_features=evidence,
            evidence_feature_names=list(common.base.EVIDENCE_FEATURE_NAMES),
            evidence_calibration_weights=pd.DataFrame(),evidence_calibration_diagnostics=pd.DataFrame(),context=context)
        return self._schema

    def task_inventory(self,include_ablation=False):
        result = [dict(row,task_kind='primary') for row in self.plan['tasks']]
        if include_ablation:
            result += [dict(row,task_kind='ablation') for row in self.plan.get('ablation_tasks',[])]
        return result

    def load_task_masks(self,protocol,seed):
        candidates = [row for row in self.task_inventory(True) if row['protocol']==protocol and row['seed']==int(seed)]
        if len(candidates)!=1:raise ValueError('Task is not in the sealed protocol inventory')
        record = candidates[0]
        current = self.sealed/f'protocol/{protocol}_{seed}_masks.npz'
        with np.load(current,allow_pickle=False) as payload:
            test,fixed = payload['test'].astype(bool),payload['fixed'].astype(bool)
        if array_sha(test)!=record['test_sha256'] or array_sha(fixed)!=record['fixed_sha256']:
            raise AssertionError('Sealed mask hashes changed')
        if self.domain=='defra':
            original = ROOT/f'outputs/rerun_20261202/defra/protocol/{protocol}_{seed}/masks.npz'
            test_key,fit_key = 'test','fit'
        else:
            original = ROOT/f'outputs/rerun_20261202/ceads/protocol/{protocol}_{seed}.npz'
            test_key,fit_key = 'test_mask','fixed_mask'
        with np.load(original,allow_pickle=False) as payload:
            if not np.array_equal(test,payload[test_key]) or not np.array_equal(fixed,payload[fit_key]):
                raise AssertionError('Masks differ from the original independent-control protocol')
        schema = self.load_sealed_schema()
        if test.shape!=schema.observed_mask.shape or not np.array_equal(fixed,schema.observed_mask & ~test):
            raise AssertionError('Sealed mask roles do not match the source observations')
        if self.domain=='defra' and protocol=='strict_latest_year_holdout':
            latest = schema.city.financial_year.eq('2024_2025').to_numpy()
            if fixed[latest].any():raise AssertionError('Strict latest-year training values are visible')
        self._source_pins[current]=sha(current);self._source_pins[original]=sha(original)
        return test,fixed,record

    def fold_factory(self,schema,test_mask,fit_mask=None):
        bundle = common.split_data(schema,test_mask,fit_mask=fit_mask)
        if self.domain=='ceads':
            for column in ['year','sector_key','sector']:
                bundle.data.city[column] = schema.city[column].to_numpy()
        return bundle

    def projection(self,bundle,pred):
        if not _GUARD_DEPTH:raise RuntimeError('Projection requires an active staging_io_guard')
        if self.domain=='defra':return _CITY_PROJECTION(bundle,pred)
        if self._ceads is None:self._ceads=_ceads_namespace()
        out,diag = self._ceads['project'](bundle,pred)
        diag = diag.copy()
        diag['status'] = np.where(diag.feasible & (diag.max_relative_linear_residual<=1e-5),'pass','review')
        diag['closure_error'] = diag.max_relative_linear_residual
        return out,diag

    def candidate_kwargs(self):
        return {'projection':self.projection,'fold_factory':self.fold_factory}

    def training_only_bundle(self,evaluation_bundle):
        """Unknown labels are NaN; all sealed public accounting metadata remain."""
        fixed = evaluation_bundle.fixed_mask
        schema = copy.copy(evaluation_bundle.schema)
        known = np.where(fixed,evaluation_bundle.original_values,np.nan)
        schema.raw_values = pd.DataFrame(known,columns=schema.features)
        schema.model_values = known.copy();schema.observed_mask = fixed.copy()
        # schema.city/context already contain only the sealed public snapshots.
        schema.city = evaluation_bundle.schema.city.copy()
        schema.context = evaluation_bundle.schema.context.copy()
        safe = self.fold_factory(schema,np.zeros_like(fixed),fit_mask=fixed)
        if not safe.transforms.equals(evaluation_bundle.transforms):
            raise AssertionError('Sanitization changed the permitted-cell preprocessing')
        for values in [safe.truth_norm,safe.physical,safe.original_values,safe.schema.raw_values.to_numpy(float),
                       safe.data.model_values,safe.data.raw_values.to_numpy(float)]:
            if not np.isnan(values[~fixed]).all():raise AssertionError('Unknown labels survived sanitization')
        return safe

    def prepare_task(self,protocol,seed):
        """Future-run helper: constructs split/preprocessing, but never fits a predictor."""
        test,fixed,record = self.load_task_masks(protocol,seed)
        evaluation = self.fold_factory(self.load_sealed_schema(),test,fit_mask=fixed)
        training = self.training_only_bundle(evaluation)
        return PreparedTask(self.domain,protocol,int(seed),int(seed)+17,record['test_sha256'],
                            record['fixed_sha256'],training,evaluation)

    def assert_sources_unchanged(self):
        if any(sha(path)!=digest for path,digest in self._source_pins.items()):
            raise AssertionError('A sealed input, protocol mask or scientific source changed')

    def baseline_reference(self):
        path = self.sealed/'verification/immutable_controls.json'
        return {'policy':'retain all original independent controls; no refit, filtering or score-based selection',
                'sealed_verification':str(path.relative_to(ROOT)),
                'sealed_verification_sha256':sha(path) if path.is_file() else None,
                'frozen_comparison_policy':self.plan['comparison_policy'],
                'metrics_loaded':False}

    def source_manifest(self):
        result = {'domain':self.domain,'staging_output':str(self.output.relative_to(ROOT)),
                  'sealed_source_sha256':{str(p.relative_to(ROOT)):h for p,h in self._source_pins.items()},
                  'adapter_source_sha256':{str(Path(__file__).relative_to(ROOT)):sha(__file__)},
                  'schema_policy':'exact sealed columns/rows, public context/national totals and derived auxiliaries; no raw-source rebuild',
                  'baseline_policy':self.baseline_reference(),
                  'candidate_predict_calls':self._candidate_predict_calls,
                  'real_predictor_fits':0 if self._candidate_predict_calls==0 else None,
                  'benchmark_scores_computed_by_adapter':False,
                  'counter_scope':'this adapter instance; the candidate owns its internal fit count'}
        if self.domain=='ceads':result['ceads_projection_ast']=ceads_projection_ast_manifest()
        return result

    def write_json(self,name,value):
        target = (self.output/name).resolve()
        assert_stage_write(target)
        with staging_io_guard():
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary = target.with_suffix(target.suffix+'.tmp')
            temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),'utf-8')
            temporary.replace(target)
        return target

    def predict_frozen(self,candidate_predict,task,freeze_manifest):
        """Future explicit execution gate. Preparation/audit never calls this."""
        freeze = _read_json(freeze_manifest)
        if freeze.get('status')!='frozen_before_external_run':
            raise PermissionError('External fitting requires a frozen-before-external-run manifest')
        pins = freeze.get('candidate_source_sha256',{})
        if not pins:raise PermissionError('The external freeze must pin candidate source files')
        function = candidate_predict.func if isinstance(candidate_predict,functools.partial) else candidate_predict
        source = Path(inspect.getsourcefile(function)).resolve()
        relative = str(source.relative_to(ROOT))
        normalized_pins = {str(Path(name)):digest for name,digest in pins.items()}
        if relative not in normalized_pins:raise PermissionError('Candidate callable is not pinned by the freeze')
        for name,digest in normalized_pins.items():
            if sha(ROOT/name)!=digest:raise AssertionError('Candidate source differs from the external freeze')
        if task.domain!=self.domain:raise ValueError('Task domain mismatch')
        self.assert_sources_unchanged()
        with staging_io_guard():
            self._candidate_predict_calls += 1
            result = candidate_predict(task.training_bundle,task.model_seed,**self.candidate_kwargs())
        self.assert_sources_unchanged()
        return result
