"""Calibration-only acquisition policy for the prospectively frozen predictor.

This adapter changes ranking, not the point model or the evaluation definition.
The new ranker is fitted only to calibration residuals. Audit and reference
responses never enter its fitting batch or its scoring function.
"""
from pathlib import Path
from types import FunctionType, SimpleNamespace
import hashlib
import numpy as np
import review_ranker as rr


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_policy(original, native, *, authority, point_source, roles_for_seed):
    """Return a private policy; do not modify the historical module globals."""
    ns = dict(original.__dict__)
    ns.update(common=native, base=native.base)
    for name, value in original.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is original.__dict__:
            ns[name] = FunctionType(value.__code__, ns, value.__name__,
                                    value.__defaults__, value.__closure__)
    components = ns['component_arrays']
    point_source = Path(point_source)

    def ranker_fit(bundle, pred, raw, unc, train, calibration, seed):
        pool, reference, expected_calibration, expected_train = roles_for_seed(seed)
        if not np.array_equal(calibration, expected_calibration) or not np.array_equal(train, expected_train):
            raise RuntimeError('Ranker must use the prospectively committed role masks')
        if not np.array_equal(bundle.fixed_mask, train):
            raise RuntimeError('Calibration labels must be excluded from the point predictor')
        comp = components(bundle, pred, raw, unc, train)
        x = np.column_stack([comp[name][calibration] for name in rr.CUE_NAMES])
        rows, columns = np.where(calibration)
        excluded = pool | reference
        batch = {
            'cues': x,
            'absolute_error': np.abs(pred[calibration] - bundle.truth_norm[calibration]),
            'city_rows': rows, 'feature_indices': columns,
            'calibration_mask': calibration.copy(),
            'point_training_mask': train.copy(),
            'review_reference_mask': excluded,
            'identity': {
                'point_model_source_sha256': sha(point_source),
                'point_prediction_sha256': rr.array_sha(pred),
                'calibration_mask_sha256': rr.array_sha(calibration),
                'point_training_mask_sha256': rr.array_sha(train),
                'review_reference_mask_sha256': rr.array_sha(excluded),
                'point_excluded_calibration_labels': True,
            },
        }
        ranker = rr.ReviewRanker(authority, int(seed), review_budget=60,
                                 review_pool_size=int(pool.sum())).fit(batch)
        return {'adaptive_cache': ranker.to_cache(), 'calibration_cells': int(calibration.sum()),
                'primary_objective': 'global_absolute_error_capture', 'evidence_enabled': False}

    def score_queue(bundle, pred, raw, unc, train, remaining, strategy, ranker, random_score, budget):
        comp = components(bundle, pred, raw, unc, train)
        if strategy == 'random':
            score = random_score[remaining]
        elif strategy == 'uncertainty-only':
            score = comp['uncertainty'][remaining]
        elif strategy == 'P-delta':
            score = comp['projection_delta'][remaining]
        elif strategy == 'constraint-only':
            score = comp['constraint_impact'][remaining]
        elif strategy in ('full', 'no-evidence'):
            x = np.column_stack([comp[name][remaining] for name in rr.CUE_NAMES])
            score = rr.ReviewRanker.from_cache(ranker['adaptive_cache']).score(x)
        else:
            raise ValueError('Undeclared acquisition strategy: ' + str(strategy))
        if score.shape != (int(remaining.sum()),) or not np.isfinite(score).all():
            raise ArithmeticError('Queue scores must be finite and cover the remaining pool')
        return score, comp

    ns.update(ranker_fit=ranker_fit, score_queue=score_queue)
    return SimpleNamespace(**{k: v for k, v in ns.items() if not k.startswith('__')})
