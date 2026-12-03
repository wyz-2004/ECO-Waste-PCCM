"""Train-visible Bundle reconstruction and preselection mask sealing.

No legacy source or result is changed.  The evaluator owns the unsanitized
Bundle, test labels and domain-constraint callbacks.  Candidates receive only
copies of outer-visible values.  Unknown locations are indistinguishable on
the model side: test_mask is all false and every nonfixed label alias is NaN.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / 'tmp/model_revision_20261203'
TMP.mkdir(parents=True, exist_ok=True)
for key in ['TEMP', 'TMP', 'TMPDIR', 'JOBLIB_TEMP_FOLDER', 'XDG_CACHE_HOME', 'MPLCONFIGDIR']:
    os.environ[key] = str(TMP)
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
sys.dont_write_bytecode = True
for directory in [ROOT / 'tools/supplemental_pydeps', ROOT / 'code/supplemental_20261030', ROOT / 'code']:
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import numpy as np
import pandas as pd
import common

BUNDLE_FIELDS = {'data', 'truth_norm', 'physical', 'transforms', 'fixed_mask',
                 'observed_mask', 'test_mask', 'original_values', 'schema'}
DATA_FIELDS = {'city', 'codebook', 'features', 'percent_features', 'binary_features',
               'raw_values', 'model_values', 'observed_mask', 'feature_mean', 'feature_scale',
               'static_reliability', 'reliability', 'evidence_features', 'evidence_feature_names',
               'evidence_calibration_weights', 'evidence_calibration_diagnostics', 'context'}
TRANSFORM_COLUMNS = ['feature', 'fit_cells', 'percent_divisor', 'log1p', 'centre', 'scale', 'unit_decision']
CONFIRMATION_SEEDS = {'individual': 2026120311, 'source_grouped': 2026120313}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(array):
    value = np.ascontiguousarray(array)
    return hashlib.sha256(str(value.shape).encode() + value.dtype.str.encode() + value.tobytes()).hexdigest()


def _expect_fields(value, expected, label):
    if not is_dataclass(value) or {item.name for item in fields(value)} != expected:
        raise TypeError(label + ' dataclass fields changed; review the whitelist before proceeding')


def _scalar_frame(frame):
    for value in frame.to_numpy(dtype=object).ravel():
        if not pd.api.types.is_scalar(value):
            raise TypeError('Non-scalar object in whitelisted metadata')
    return frame


def _public_city(frame, n_rows):
    allowed = set(common.base.ID_COLS) | set(common.base.CONTEXT_COLS)
    result = pd.DataFrame(index=pd.RangeIndex(n_rows))
    for column in frame.columns:
        if not isinstance(column, str):
            raise TypeError('Metadata column names must be strings')
        result[column] = frame[column].to_numpy(copy=True) if column in allowed else np.nan
    return _scalar_frame(result)


def _public_context(frame, n_rows):
    columns = [name for name in common.base.CONTEXT_COLS if name in frame.columns]
    result = pd.DataFrame({name: frame[name].to_numpy(copy=True) for name in columns},
                          index=pd.RangeIndex(n_rows))
    return _scalar_frame(result)


def sanitize_bundle(eval_bundle):
    """Return a new common.Bundle exposing only eval_bundle.fixed_mask labels.

    The signature intentionally takes no true test-mask/label argument.  The
    constructor explicitly supplies every field; extra dynamic attributes are
    never copied.  All metadata that could hold target-trained reliability or
    arbitrary codebook objects is rebuilt with neutral values.  Domain public
    accounting totals belong to evaluator-owned projection callbacks, not this
    model-side generic city view.
    """
    _expect_fields(eval_bundle, BUNDLE_FIELDS, 'Bundle')
    _expect_fields(eval_bundle.data, DATA_FIELDS, 'PreparedData/data')
    _expect_fields(eval_bundle.schema, DATA_FIELDS, 'PreparedData/schema')
    fixed = np.array(eval_bundle.fixed_mask, dtype=bool, copy=True)
    if fixed.ndim != 2:
        raise ValueError('fixed_mask must be a two-dimensional Boolean array')
    n, p = fixed.shape
    feature_names = list(eval_bundle.data.features)
    if len(feature_names) != p or any(not isinstance(name, str) for name in feature_names):
        raise ValueError('Feature order/width is invalid')
    if list(eval_bundle.schema.features) != feature_names:
        raise ValueError('Evaluator schema and model feature order differ')
    transforms = eval_bundle.transforms[TRANSFORM_COLUMNS].copy(deep=True)
    _scalar_frame(transforms)
    if transforms.feature.tolist() != feature_names:
        raise ValueError('Transform rows are not in the frozen feature order')
    if (transforms.fit_cells.to_numpy() > fixed.sum(axis=0)).any():
        raise ValueError('Transform fit counts exceed currently visible counts')
    if not np.isfinite(transforms[['centre', 'scale', 'percent_divisor']].to_numpy(float)).all():
        raise ValueError('Nonfinite fitted transform')
    if (transforms.scale.to_numpy(float) <= 0).any():
        raise ValueError('Nonpositive fitted scale')

    def visible(value):
        array = np.asarray(value, dtype=float)
        if array.shape != fixed.shape or not np.isfinite(array[fixed]).all():
            raise ValueError('Invalid visible numeric label shape or finiteness')
        return np.where(fixed, array, np.nan)

    raw = visible(eval_bundle.original_values)
    normalized = visible(eval_bundle.truth_norm)
    physical = visible(eval_bundle.physical)
    names = list(common.base.EVIDENCE_FEATURE_NAMES)

    def prepared(source):
        return common.base.PreparedData(
            city=_public_city(source.city, n),
            codebook=pd.DataFrame({'feature': feature_names}),
            features=feature_names.copy(), percent_features=set(source.percent_features),
            binary_features=set(source.binary_features),
            raw_values=pd.DataFrame(raw.copy(), columns=feature_names),
            model_values=normalized.copy(), observed_mask=fixed.copy(),
            feature_mean=transforms.centre.to_numpy(float, copy=True),
            feature_scale=transforms.scale.to_numpy(float, copy=True),
            static_reliability=np.full((n, p), .55), reliability=np.full((n, p), .55),
            evidence_features=np.zeros((n, p, len(names))), evidence_feature_names=names.copy(),
            evidence_calibration_weights=pd.DataFrame(), evidence_calibration_diagnostics=pd.DataFrame(),
            context=_public_context(source.context, n),
        )

    safe = common.Bundle(data=prepared(eval_bundle.data), truth_norm=normalized.copy(),
                         physical=physical.copy(), transforms=transforms,
                         fixed_mask=fixed.copy(), observed_mask=fixed.copy(),
                         test_mask=np.zeros_like(fixed), original_values=raw.copy(),
                         schema=prepared(eval_bundle.schema))
    assert_sanitized(safe)
    return safe


def assert_sanitized(bundle):
    _expect_fields(bundle, BUNDLE_FIELDS, 'Sanitized Bundle')
    if set(vars(bundle)) != BUNDLE_FIELDS:
        raise AssertionError('Unexpected Bundle alias')
    fixed = bundle.fixed_mask
    if bundle.test_mask.any() or not np.array_equal(bundle.observed_mask, fixed):
        raise AssertionError('Model-side masks disclose an evaluator target inventory')
    for array in [bundle.truth_norm, bundle.physical, bundle.original_values]:
        if not np.isnan(np.asarray(array)[~fixed]).all():
            raise AssertionError('Hidden label alias in Bundle')
    allowed_city = set(common.base.ID_COLS) | set(common.base.CONTEXT_COLS)
    for prepared in [bundle.data, bundle.schema]:
        _expect_fields(prepared, DATA_FIELDS, 'Sanitized PreparedData')
        if set(vars(prepared)) != DATA_FIELDS:
            raise AssertionError('Unexpected PreparedData alias')
        for array in [prepared.raw_values.to_numpy(float), prepared.model_values]:
            if not np.isnan(array[~fixed]).all():
                raise AssertionError('Hidden label alias in PreparedData')
        if not np.array_equal(prepared.observed_mask, fixed):
            raise AssertionError('Original finite inventory exposed by PreparedData')
        for column in prepared.city.columns:
            if column not in allowed_city and not prepared.city[column].isna().all():
                raise AssertionError('Non-whitelisted city metadata exposed')
        if not set(prepared.context.columns) <= set(common.base.CONTEXT_COLS):
            raise AssertionError('Unregistered context exposed')
        if list(prepared.codebook.columns) != ['feature'] or prepared.codebook.feature.tolist() != prepared.features:
            raise AssertionError('Arbitrary codebook object exposed')


def view_signature(bundle):
    """Hash every actual dataclass field, including metadata, without labels in logs."""
    assert_sanitized(bundle)
    digest = hashlib.sha256()

    def record(value):
        if is_dataclass(value):
            for item in fields(value):
                digest.update(item.name.encode()); record(getattr(value, item.name))
        elif isinstance(value, pd.DataFrame):
            digest.update(json.dumps(list(value.columns)).encode())
            digest.update(pd.util.hash_pandas_object(value, index=True).to_numpy().tobytes())
        elif isinstance(value, np.ndarray):
            digest.update(array_sha(value).encode())
        elif isinstance(value, (set, list, tuple)):
            digest.update(json.dumps(sorted(value) if isinstance(value, set) else value).encode())
        else:
            digest.update(json.dumps(value).encode())
    record(bundle)
    return digest.hexdigest()


def make_confirmation_masks(observed, feature_names):
    """Use Boolean observation pattern and frozen feature names only, no values."""
    observed = np.asarray(observed)
    if observed.dtype != bool or observed.ndim != 2 or observed.shape[1] != len(feature_names):
        raise ValueError('Expected a Boolean observation matrix and frozen feature names')
    eligible = observed.copy(); eligible[:, observed.sum(axis=0) < 20] = False
    individual = eligible & (np.random.default_rng(CONFIRMATION_SEEDS['individual']).random(observed.shape) < .20)
    groups = defaultdict(list)
    for j, feature in enumerate(feature_names):
        groups[feature.split('::', 1)[0]].append(j)
    grouped = np.zeros_like(observed)
    rng = np.random.default_rng(CONFIRMATION_SEEDS['source_grouped'])
    for columns in groups.values():
        complete = observed[:, columns].all(axis=1)
        if int(complete.sum()) < 20:
            continue
        rows = complete & (rng.random(observed.shape[0]) < .20)
        grouped[np.ix_(rows, columns)] = True
    union = individual | grouped
    return {'individual': individual, 'source_grouped': grouped,
            'confirmation_union': union, 'development_visible': observed & ~union,
            'observed_inventory': observed.copy()}


def seal_confirmation_masks(out=None):
    out = Path(out or ROOT / 'outputs/model_revision_20261203').resolve()
    if not out.is_relative_to(ROOT / 'outputs/model_revision_20261203'):
        raise ValueError('Protocol output must stay within the new phase')
    source = ROOT / 'outputs/supplemental_20261030/protocol/legacy_cells_11_masks.npz'
    feature_source = ROOT / 'outputs/supplemental_20261030/protocol/features.csv'
    inventory = np.load(source)
    observed = inventory['train'] | inventory['test']
    feature_names = pd.read_csv(feature_source, usecols=['feature']).feature.tolist()
    arrays = make_confirmation_masks(observed, feature_names)
    destination = out / 'sealed/confirmation_masks.npz'
    manifest_path = out / 'sealed/confirmation_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text('utf-8'))
        if manifest['mask_archive_sha256'] != sha(destination) or manifest['guard_sha256'] != sha(__file__):
            raise RuntimeError('A sealed protocol changed; create a new phase instead')
        return manifest
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    counts = {name: int(mask.sum()) for name, mask in arrays.items()}
    support = arrays['development_visible'].sum(axis=0)
    continuous = np.array([('::' not in f) for f in feature_names])
    manifest = {
        'status': 'sealed_before_candidate_selection', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Two new 20% masks and their union are protected from all current-phase development fitting and validation. Same workbook; not new cities or an independent external cohort.',
        'selection_input_policy': 'Boolean observed pattern and frozen feature names only; no numeric source values read by this sealing routine.',
        'seeds': CONFIRMATION_SEEDS, 'mask_rules': {'individual': 'legacy observed-column >=20 eligibility, Bernoulli .20', 'source_grouped': 'all encoded siblings jointly masked; complete-source observations >=20; Bernoulli .20'},
        'sources_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [source, feature_source]},
        'guard_sha256': sha(__file__), 'mask_archive': str(destination.relative_to(ROOT)),
        'mask_archive_sha256': sha(destination), 'array_sha256': {name: array_sha(a) for name, a in arrays.items()},
        'shape': list(observed.shape), 'counts': counts,
        'development_support': {'columns_with_zero': int((support == 0).sum()),
                                'columns_below_18': int((support < 18).sum()),
                                'columns_at_least_18': int((support >= 18).sum()),
                                'minimum': int(support.min()), 'median': float(np.median(support)),
                                'continuous_name_proxy_note': 'Continuous/binary strata must use the frozen binary_features set in scoring; no stratum selection is performed here.'},
        'formal_fit_policy': 'After selecting one candidate/config on development only and sealing its hash, each formal fold refits preprocessing and model on observed_inventory minus its own confirmation mask. No confirmation scores select candidates.',
        'complete': True,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


if __name__ == '__main__':
    result = seal_confirmation_masks()
    print(json.dumps({'status': result['status'], 'counts': result['counts'],
                      'support': result['development_support']}, indent=2))
