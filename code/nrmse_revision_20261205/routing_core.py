"""Training-only common-coordinate continuous routing; no estimator fitting.

Only cached meta predictions and outer-permitted training responses enter this
module. It never scores an outer target or applies a final confirmation model.
"""
from pathlib import Path
import hashlib
import os
import sys
ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / 'outputs/nrmse_revision_20261205/dev_v2/tmp'
TMP.mkdir(parents=True, exist_ok=True)
for key in ('TEMP', 'TMP', 'TMPDIR', 'JOBLIB_TEMP_FOLDER', 'XDG_CACHE_HOME'):
    os.environ[key] = str(TMP)
sys.dont_write_bytecode = True
for p in (ROOT / 'tools/supplemental_pydeps', ROOT / 'tools/ems_figure_pydeps'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import numpy as np

HEADS = ('reference_consensus', 'l2', 'missforest', 'extratrees',
         'extratrees_asinh', 'source_balanced_extratrees', 'knn', 'median', 'overlap_knn')
LAMBDAS = (0., .1, 1., 10.)
STEPS = 512


def array_sha(x):
    x = np.asarray(x)
    return hashlib.sha256(str(x.dtype).encode() + str(x.shape).encode() + x.tobytes()).hexdigest()


def row_folds(stem, n):
    seed = int.from_bytes(hashlib.sha256(('nrmse-routingcv-v1|' + stem).encode()).digest()[:8], 'little')
    order = np.random.default_rng(seed).permutation(n)
    assignment = np.empty(n, dtype=int)
    assignment[order] = np.arange(n) % 5
    return assignment


def simplex_rows(x):
    ordered = np.sort(x, axis=1)[:, ::-1]
    cumulative = np.cumsum(ordered, axis=1) - 1
    index = np.arange(1, x.shape[1] + 1)[None, :]
    rho = np.sum(ordered - cumulative / index > 0, axis=1) - 1
    theta = cumulative[np.arange(len(x)), rho] / (rho + 1)
    value = np.maximum(x - theta[:, None], 0.)
    return value / value.sum(axis=1)[:, None]


def transport_to_common(common_safe, own_safe, prediction, model):
    """Explicit outer-training native-domain policy on a prediction copy.

    Only free predictions in fields selected for log1p by the permitted outer
    training fit receive the already-declared nonnegative native bound. This
    changes Phi, not the saved fitted bank, truth or known observations.
    """
    physical = model.common.to_physical(own_safe, prediction)
    physical[own_safe.fixed_mask] = own_safe.original_values[own_safe.fixed_mask]
    outer_log = common_safe.transforms.log1p.to_numpy(bool)
    known = own_safe.fixed_mask & outer_log[None, :]
    if np.any(physical[known] < 0) or not np.isfinite(physical).all():
        raise ArithmeticError('Invalid known/source value or nonfinite own physical prediction; cannot floor it')
    affected = (~own_safe.fixed_mask) & outer_log[None, :] & (physical < 0)
    records = []
    for j in np.flatnonzero(affected.any(axis=0)):
        records.append({'field': common_safe.data.features[j], 'column': int(j),
            'free_negative_predictions': int(affected[:, j].sum()),
            'minimum_before_domain_floor': float(physical[affected[:, j], j].min()),
            'maximum_before_domain_floor': float(physical[affected[:, j], j].max())})
    physical[affected] = 0.
    common = model.common.to_normalized(common_safe, physical)
    if not np.isfinite(common).all():
        raise ArithmeticError('Explicit domain transport still nonfinite')
    return common, records, affected


def make_training_problem(safe, cache, *, model_module, fold_factory, sanitizer,
                          signature_fn, projection=None, head_names=None):
    if projection is not None:
        raise ValueError('This development implementation is City only; no custom-hook convexity assumed')
    model = model_module
    heads = tuple(head_names or cache.get('candidate_head_names', HEADS))
    if heads not in (HEADS, HEADS + ('Reference-SoftImpute-r18', 'Reference-SoftImpute-r30')):
        raise ValueError('Unregistered candidate library')
    model.guard.assert_sanitized(safe)
    before = signature_fn(safe)
    if before != cache['model_input_signature'] or safe.transforms.to_dict('records') != cache['outer_transforms']:
        raise ValueError('Cache does not belong to this permitted training input')
    views = model._meta_views(safe, cache, fold_factory, sanitizer, signature_fn)
    if [v['cache']['name'] for v in views] != ['pattern_matched', 'source_family']:
        raise ValueError('Both own-fit views are required')
    cont = model.continuous(safe)
    blocks = model._blocks(safe, False)
    block_of = np.full(len(cont), -1, int)
    for g, (_, columns) in enumerate(blocks):
        if np.any(block_of[columns] >= 0):
            raise ValueError('Overlapping City continuous blocks')
        block_of[columns] = g
    if np.any(block_of[cont] < 0) or np.any(block_of[~cont] >= 0):
        raise ValueError('Incomplete continuous block partition')
    parts, contexts, diagnostics, transport_records = [], [], [], []
    for i, view in enumerate(views):
        validation = np.asarray(view['validation'], bool) & cont[None, :]
        if np.any(validation & ~safe.fixed_mask) or np.any(validation & safe.test_mask):
            raise ValueError('Meta target outside outer-permitted labels')
        rows, fields = np.where(validation)
        if not len(rows):
            raise ValueError('An active meta view has no continuous targets')
        projected = view['cache']['projected']
        if set(projected) != set(heads):
            raise ValueError('Complete candidate library changed')
        common_states = []
        for head in heads:
            common, events, affected = transport_to_common(safe, view['safe'], projected[head], model)
            for event in events:
                j = event['column']
                transport_records.append({'view': view['cache']['name'], 'head': head, **event,
                    'meta_validation_predictions_affected': int((affected[:, j] & view['validation'][:, j]).sum()),
                    'known_predictions_affected': 0, 'truth_values_changed': 0})
            if not np.isfinite(common[:, cont]).all():
                raise ArithmeticError('Own-to-common candidate map is invalid; no clipping or head deletion permitted')
            common_states.append(common)
        common_states = np.stack(common_states)
        physical_truth = safe.original_values[validation]
        if not np.isfinite(physical_truth).all():
            raise AssertionError('Sanitized permitted responses missing')
        # Canonical truth matrix is sanitized: no outer target label exists here.
        truth_common = model.common.to_normalized(safe, safe.original_values)
        X = common_states[:, rows, fields].T
        y = truth_common[validation]
        own_y = view['evaluation'].truth_norm[validation]
        own_X = np.column_stack([projected[h][validation] for h in heads])
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ArithmeticError('Nonfinite meta-only design')
        parts.append({'X': X, 'y': y, 'row': rows, 'field': fields,
                      'group': block_of[fields], 'view': np.full(len(rows), i),
                      'own_X': own_X, 'own_y': own_y})
        contexts.append({'view': view, 'common_states': common_states,
                         'rows': rows, 'fields': fields})
        own_log = view['safe'].transforms.log1p.to_numpy(bool)
        outer_log = safe.transforms.log1p.to_numpy(bool)
        ratio = view['safe'].transforms.scale.to_numpy() / safe.transforms.scale.to_numpy()
        diagnostics.append({'view': view['cache']['name'], 'meta_targets': len(rows),
            'meta_rows': int(len(np.unique(rows))), 'own_common_log_policy_mismatch_fields': int(np.sum((own_log != outer_log) & cont)),
            'own_scale_over_common_scale_min': float(ratio[cont].min()),
            'own_scale_over_common_scale_max': float(ratio[cont].max()),
            'own_uniform_MSE': float(np.mean((own_X.mean(axis=1) - own_y) ** 2)),
            'common_uniform_MSE': float(np.mean((X.mean(axis=1) - y) ** 2))})
    problem = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    problem.update({'groups': [name for name, _ in blocks], 'columns': [cols for _, cols in blocks],
                    'views': [v['cache']['name'] for v in views], 'n_rows': len(safe.fixed_mask),
                    'contexts': contexts, 'safe': safe, 'model': model, 'cont': cont,
                    'diagnostics': diagnostics, 'transport_records': transport_records,
                    'head_names': list(heads), 'outer_labels_consumed': 0})
    if signature_fn(safe) != before:
        raise AssertionError('Training-problem construction mutated safe input')
    return problem


def fit_route(problem, sharing, ridge_lambda, training_rows, prior='uniform'):
    if sharing not in ('block', 'global', 'uniform') or ridge_lambda not in LAMBDAS or prior not in ('uniform','reference_consensus'):
        raise ValueError('Unregistered development configuration')
    G, H = len(problem['groups']), problem['X'].shape[1]
    center=np.full(H,1/H)
    if prior=='reference_consensus':center[:]=0.;center[0]=1.
    weights = np.full((G, H), 1 / H)
    train = np.isin(problem['row'], np.asarray(training_rows))
    supports = np.zeros((G, len(problem['views'])), int)
    np.add.at(supports, (problem['group'][train], problem['view'][train]), 1)
    eligible = np.all(supports > 0, axis=1)
    gram = np.zeros((G, H, H)); cross = np.zeros((G, H)); disagreement = np.zeros(G); counts = np.zeros(G, int)
    # A single numeric scale preserves relative pooled-cell weights.
    scale = max(1., float(np.max(np.abs(problem['X'][train]), initial=0)),
                float(np.max(np.abs(problem['y'][train]), initial=0)))
    for g in np.flatnonzero(eligible):
        mask = train & (problem['group'] == g)
        X = problem['X'][mask] / scale; y = problem['y'][mask] / scale
        counts[g] = len(y); gram[g] = X.T @ X / len(y); cross[g] = X.T @ y / len(y)
        disagreement[g] = np.mean((X - X.mean(axis=1)[:, None]) ** 2)
    if sharing != 'uniform' and eligible.any():
        groups = np.flatnonzero(eligible)
        A, b, d = gram[groups], cross[groups], disagreement[groups]
        if sharing == 'global':
            exposure = counts[groups] / counts[groups].sum()
            A = np.sum(A * exposure[:, None, None], axis=0, keepdims=True)
            b = np.sum(b * exposure[:, None], axis=0, keepdims=True)
            d = np.array([np.sum(d * exposure)])
        penalty = ridge_lambda * d
        A = A + penalty[:, None, None] * np.eye(H)[None, :, :]
        b = b + penalty[:, None] * center[None,:]
        largest = np.linalg.eigvalsh(A)[:, -1]
        w = np.full((len(A), H), 1 / H)
        active = largest > 0
        for _ in range(STEPS):
            gradient = np.einsum('gij,gj->gi', A, w) - b
            trial = w.copy(); trial[active] -= gradient[active] / largest[active, None]
            w = simplex_rows(trial)
        weights[groups] = w if sharing == 'block' else w[0]
    if not np.isfinite(weights).all() or np.any(weights < 0) or not np.allclose(weights.sum(axis=1), 1., rtol=0, atol=1e-12):
        raise ArithmeticError('Invalid routing weights')
    if not np.array_equal(weights[~eligible], np.full((int((~eligible).sum()), H), 1 / H)):
        raise AssertionError('Unsupported group did not retain exact uniform')
    return {'weights': weights, 'sharing': sharing, 'ridge_lambda': ridge_lambda,
            'prior':prior,'prior_vector':center,
            'supports': supports, 'eligible': eligible, 'disagreement_scaled': disagreement,
            'numeric_scale': scale, 'training_target_events': int(train.sum())}


def evaluate_route(problem, routes, folds):
    """Actual City projection of all held-routing-fold predictions in two calls.

    Row-factorized City constraints permit assembling each row's held-fold route
    before one native call per view. This batching is not valid for a general
    cross-row external accounting hook.
    """
    model, safe, cont = problem['model'], problem['safe'], problem['cont']
    predictions = []
    before_change = []
    for context in problem['contexts']:
        view = context['view']; states = context['common_states']
        raw = states[0].copy()
        for g, cols in enumerate(problem['columns']):
            row_weights = np.stack([routes[int(f)]['weights'][g] for f in folds])
            raw[:, cols] = np.einsum('rh,hrc->rc', row_weights, states[:, :, cols])
        physical = model.common.to_physical(safe, raw)
        own = model.common.to_normalized(view['safe'], physical)
        own[view['safe'].fixed_mask] = view['safe'].data.model_values[view['safe'].fixed_mask]
        corrected = model._call(model.common.fixed_projection, view['safe'], own)
        corrected[view['safe'].fixed_mask] = view['safe'].data.model_values[view['safe'].fixed_mask]
        common = model.common.to_normalized(safe, model.common.to_physical(view['safe'], corrected))
        rows, fields = context['rows'], context['fields']
        pred = common[rows, fields]
        if not np.isfinite(pred).all():
            raise ArithmeticError('Nonfinite actual post-projection held-route prediction')
        predictions.append(pred)
        before_change.append(float(np.max(np.abs(pred - raw[rows, fields]), initial=0)))
    prediction = np.concatenate(predictions)
    residual = prediction - problem['y']
    if not np.isfinite(residual ** 2).all():
        raise ArithmeticError('Invalid held-routing residuals')
    return {'prediction': prediction, 'residual': residual,
            'count': len(residual), 'MSE': float(np.mean(residual ** 2)),
            'MAE': float(np.mean(np.abs(residual))), 'RMSE': float(np.sqrt(np.mean(residual ** 2))),
            'max_postprojection_change_common': max(before_change), 'native_calls': len(predictions)}
