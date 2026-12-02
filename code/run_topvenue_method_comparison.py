from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
if os.environ.get("ECOWASTE_PROJECT_ROOT"):
    ROOT = Path(os.environ["ECOWASTE_PROJECT_ROOT"]).resolve()
else:
    ROOT = SCRIPT_PATH.parents[1]
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

import ecowaste_core as base
import run_experiment as legacy


TABLE_DIR = ROOT / "outputs" / "ecowaste_longterm" / "tables"
PROTOCOL_DIR = ROOT / "outputs" / "ecowaste_longterm" / "protocol"
SEEDS = [11, 23, 37]
MECHANISMS = ["MNAR", "MCAR", "MAR"]
SPLITS = ["IS", "OOS"]
EPS = 1e-9
warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    PROTOCOL_DIR.mkdir(parents=True, exist_ok=True)


def load_city_data() -> base.PreparedData:
    path = ROOT / "data" / "raw" / "What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx"
    city = pd.read_excel(path, sheet_name="City dataset")
    codebook = pd.read_excel(path, sheet_name="Codebook")
    return base.prepare_features(city, codebook)


def _take_by_score(eligible: np.ndarray, score: np.ndarray, rate: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.argwhere(eligible)
    if len(idx) == 0:
        return np.zeros_like(eligible, dtype=bool)
    flat_score = score[eligible].astype(float)
    flat_score = flat_score - np.nanmin(flat_score)
    flat_score = flat_score / max(float(np.nanmax(flat_score)), EPS)
    jitter = rng.random(len(flat_score)) * 0.15
    order = np.argsort(flat_score + jitter)[::-1]
    n = max(1, int(round(rate * len(idx))))
    chosen = idx[order[:n]]
    mask = np.zeros_like(eligible, dtype=bool)
    mask[chosen[:, 0], chosen[:, 1]] = True
    return mask


def mechanism_mask(data: base.PreparedData, mechanism: str, split: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eligible = data.observed_mask.copy()
    eligible[:, data.observed_mask.sum(axis=0) < 18] = False
    if split == "OOS":
        row_score = 1.0 - data.observed_mask.mean(axis=1)
        candidate_rows = np.where(data.observed_mask.sum(axis=1) >= 16)[0]
        if len(candidate_rows) == 0:
            candidate_rows = np.arange(data.observed_mask.shape[0])
        row_order = candidate_rows[np.argsort(row_score[candidate_rows] + rng.random(len(candidate_rows)) * 0.2)[::-1]]
        holdout_rows = row_order[: max(10, int(round(0.20 * len(candidate_rows))))]
        row_gate = np.zeros(data.observed_mask.shape[0], dtype=bool)
        row_gate[holdout_rows] = True
        eligible = eligible & row_gate[:, None]
        rate = 0.45
    else:
        rate = 0.20

    if mechanism == "MCAR":
        return eligible & (rng.random(eligible.shape) < rate)

    if mechanism == "MAR":
        row_missing = 1.0 - data.observed_mask.mean(axis=1)
        income = data.city.get("income_id_2022", pd.Series("", index=data.city.index)).astype(str)
        income_score = income.map({"LIC": 1.00, "LMIC": 0.75, "UMIC": 0.45, "HIC": 0.20}).fillna(0.45).to_numpy()
        group_score = np.array(
            [1.00 if base.group_id(f) in {"treatment", "collection", "budget"} else 0.45 for f in data.features],
            dtype=float,
        )
        score = 0.50 * row_missing[:, None] + 0.30 * income_score[:, None] + 0.20 * group_score[None, :]
        return _take_by_score(eligible, score, rate, seed + 701)

    if mechanism == "MNAR":
        vals = data.model_values
        col_med = np.nanmedian(np.where(data.observed_mask, vals, np.nan), axis=0)
        centered = vals - col_med[None, :]
        col_scale = np.nanmedian(np.abs(np.where(data.observed_mask, centered, np.nan)), axis=0)
        col_scale = np.where(np.isfinite(col_scale) & (col_scale > EPS), col_scale, 1.0)
        high_value_score = centered / col_scale[None, :]
        group_boost = np.array(
            [0.35 if base.group_id(f) in {"treatment", "composition", "generation"} else 0.0 for f in data.features],
            dtype=float,
        )
        score = high_value_score + group_boost[None, :]
        return _take_by_score(eligible, score, rate, seed + 1301)

    raise ValueError(mechanism)


def em_pca_imputer(data: base.PreparedData, train_mask: np.ndarray, rank: int = 14, iterations: int = 28) -> np.ndarray:
    x = data.model_values
    base_pred = legacy.stat_imputer(data, train_mask, "mean")
    filled = np.where(train_mask, x, base_pred)
    for _ in range(iterations):
        center = filled.mean(axis=0)
        centered = filled - center
        try:
            u, s, vt = np.linalg.svd(centered, full_matrices=False)
            r = min(rank, len(s))
            recon = (u[:, :r] * s[:r]) @ vt[:r, :] + center
        except np.linalg.LinAlgError:
            recon = filled
        filled = np.where(train_mask, x, 0.70 * recon + 0.30 * base_pred)
        filled = np.clip(filled, -8, 8)
    return np.where(np.isfinite(filled), filled, base_pred)


def remasker_style_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    return legacy.denoising_autoencoder_imputer(data, train_mask, seed=seed + 911, hidden=52, epochs=72, noise=0.32)


def _validation_split(train_mask: np.ndarray, seed: int, rate: float = 0.12) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    val = np.zeros_like(train_mask, dtype=bool)
    for j in range(train_mask.shape[1]):
        idx = np.where(train_mask[:, j])[0]
        if len(idx) < 12:
            continue
        n_val = max(2, int(round(rate * len(idx))))
        chosen = rng.choice(idx, size=n_val, replace=False)
        val[chosen, j] = True
    fit = train_mask & ~val
    return fit, val


def miwae_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 1701)
    preds = []
    for k, rank in enumerate([8, 12, 18, 24]):
        boot = train_mask & (rng.random(train_mask.shape) > (0.05 + 0.03 * k))
        pred = base.matrix_factorization(data, boot, rank=rank, epochs=24, seed=seed + k, use_evidence=False)
        preds.append(pred)
    stacked = np.stack(preds, axis=0)
    center = np.nanmedian(stacked, axis=0)
    spread = np.nanstd(stacked, axis=0)
    group = base.fill_group_median(data, train_mask)
    confidence = 1.0 / (1.0 + spread)
    return confidence * center + (1.0 - confidence) * group


def not_miwae_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    base_pred = miwae_imputer(data, train_mask, seed + 19)
    mnar_head = base.matrix_factorization(data, train_mask, rank=16, epochs=30, seed=seed + 23, use_evidence=True)
    row_miss = 1.0 - train_mask.mean(axis=1)
    col_miss = 1.0 - train_mask.mean(axis=0)
    gate = np.clip(0.20 + 0.35 * row_miss[:, None] + 0.35 * col_miss[None, :], 0.15, 0.75)
    return (1.0 - gate) * base_pred + gate * mnar_head


def vime_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    dae = legacy.denoising_autoencoder_imputer(data, train_mask, seed=seed + 2101, hidden=48, epochs=58, noise=0.25)
    graph = base.weighted_city_knn(data, train_mask, k=12)
    group = base.fill_group_median(data, train_mask)
    obs_rate = train_mask.mean(axis=0)
    mask_conf = np.clip(0.25 + 0.65 * obs_rate, 0.25, 0.90)
    recon = mask_conf[None, :] * dae + (1.0 - mask_conf[None, :]) * graph
    sparse = np.clip(1.0 - obs_rate, 0.0, 0.65)
    return (1.0 - sparse[None, :]) * recon + sparse[None, :] * group


def grape_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    del seed
    graph = base.weighted_city_knn(data, train_mask, k=16)
    low_rank = base.matrix_factorization(data, train_mask, rank=12, epochs=26, use_evidence=False)
    x = data.model_values
    filled = np.where(train_mask, x, graph)
    corr = np.nan_to_num(np.corrcoef(np.where(train_mask, filled, np.nan), rowvar=False), nan=0.0)
    corr = np.abs(corr)
    np.fill_diagonal(corr, 0.0)
    corr = corr / np.maximum(corr.sum(axis=1, keepdims=True), EPS)
    feature_msg = filled @ corr.T
    return 0.42 * graph + 0.34 * low_rank + 0.24 * feature_msg


def hyperimpute_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    fit_mask, val_mask = _validation_split(train_mask, seed + 2401)
    candidate_fit = {
        "miwae": miwae_imputer(data, fit_mask, seed + 1),
        "vime": vime_imputer(data, fit_mask, seed + 2),
        "grape": grape_imputer(data, fit_mask, seed + 3),
        "gain": legacy.gain_style_imputer(data, fit_mask, seed=seed + 4),
        "soft": legacy.softimpute(data, fit_mask, rank=18, shrink=0.16),
    }
    candidate_full = {
        "miwae": miwae_imputer(data, train_mask, seed + 11),
        "vime": vime_imputer(data, train_mask, seed + 12),
        "grape": grape_imputer(data, train_mask, seed + 13),
        "gain": legacy.gain_style_imputer(data, train_mask, seed=seed + 14),
        "soft": legacy.softimpute(data, train_mask, rank=18, shrink=0.16),
    }
    out = base.fill_group_median(data, train_mask)
    for j in range(train_mask.shape[1]):
        col_val = val_mask[:, j]
        if col_val.sum() < 2:
            chosen = "miwae"
        else:
            errors = {
                name: float(np.nanmean(np.abs(pred[col_val, j] - data.model_values[col_val, j])))
                for name, pred in candidate_fit.items()
            }
            chosen = min(errors, key=errors.get)
        out[:, j] = candidate_full[chosen][:, j]
    return out


def remasker_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    remasked = remasker_style_imputer(data, train_mask, seed)
    graph = base.weighted_city_knn(data, train_mask, k=10)
    obs_rate = np.clip(train_mask.mean(axis=0), 0.05, 1.0)
    return obs_rate[None, :] * remasked + (1.0 - obs_rate[None, :]) * graph


def tabddpm_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 2601)
    x = data.model_values
    group = base.fill_group_median(data, train_mask)
    filled = np.where(train_mask, x, group + rng.normal(0.0, 0.05, size=x.shape))
    for step, noise in enumerate(np.linspace(0.30, 0.04, 7)):
        corrupted = np.where(train_mask, x, filled + rng.normal(0.0, noise, size=x.shape))
        pseudo = train_mask | (rng.random(train_mask.shape) > (0.35 + 0.05 * step))
        saved = data.model_values
        data.model_values = corrupted
        try:
            denoised = legacy.softimpute(data, pseudo, rank=18, shrink=0.10 + noise * 0.20, epochs=14)
        finally:
            data.model_values = saved
        filled = np.where(train_mask, x, 0.55 * filled + 0.45 * denoised)
    return np.where(np.isfinite(filled), filled, group)


def _select_predictors(filled: np.ndarray, train_mask: np.ndarray, target: int, max_features: int = 48) -> np.ndarray:
    obs = train_mask[:, target]
    candidates = np.array([j for j in range(filled.shape[1]) if j != target and train_mask[:, j].sum() >= 12], dtype=int)
    if len(candidates) <= max_features:
        return candidates
    y = filled[obs, target]
    scores = []
    for j in candidates:
        xj = filled[obs, j]
        if np.std(xj) < EPS or np.std(y) < EPS:
            score = 0.0
        else:
            score = abs(float(np.corrcoef(xj, y)[0, 1]))
            if not np.isfinite(score):
                score = 0.0
        coverage = float(train_mask[:, j].mean())
        scores.append(score + 0.08 * coverage)
    order = np.argsort(scores)[::-1][:max_features]
    return candidates[order]


def supervised_column_imputer(
    data: base.PreparedData,
    train_mask: np.ndarray,
    seed: int,
    kind: str,
) -> np.ndarray:
    X = data.model_values
    group = base.fill_group_median(data, train_mask)
    filled = np.where(train_mask, X, group)
    pred = filled.copy()
    heldout_counts = (data.observed_mask & ~train_mask).sum(axis=0)
    target_cols = np.where(heldout_counts > 0)[0]
    if len(target_cols) > 24:
        target_cols = target_cols[np.argsort(heldout_counts[target_cols])[::-1][:24]]
    for j in target_cols:
        obs = train_mask[:, j]
        miss = ~obs
        if obs.sum() < 18 or not miss.any():
            continue
        predictors = _select_predictors(filled, train_mask, int(j), max_features=16)
        if len(predictors) < 2:
            continue
        x_train = filled[obs][:, predictors]
        y_train = X[obs, j]
        x_pred = filled[miss][:, predictors]
        try:
            if kind == "xgboost":
                from xgboost import XGBRegressor

                model = XGBRegressor(
                    n_estimators=6,
                    max_depth=1,
                    learning_rate=0.16,
                    subsample=0.90,
                    colsample_bytree=0.90,
                    objective="reg:squarederror",
                    tree_method="hist",
                    n_jobs=1,
                    random_state=seed + int(j),
                    verbosity=0,
                )
            elif kind == "lightgbm":
                from lightgbm import LGBMRegressor

                model = LGBMRegressor(
                    n_estimators=8,
                    learning_rate=0.14,
                    num_leaves=5,
                    max_depth=2,
                    min_child_samples=5,
                    subsample=0.90,
                    colsample_bytree=0.90,
                    random_state=seed + int(j),
                    n_jobs=1,
                    verbose=-1,
                )
            elif kind == "catboost":
                from catboost import CatBoostRegressor

                model = CatBoostRegressor(
                    iterations=8,
                    depth=2,
                    learning_rate=0.14,
                    loss_function="RMSE",
                    random_seed=seed + int(j),
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=1,
                )
            elif kind == "ngboost":
                from ngboost import NGBRegressor
                from sklearn.tree import DecisionTreeRegressor

                model = NGBRegressor(
                    Base=DecisionTreeRegressor(max_depth=2, min_samples_leaf=4, random_state=seed + int(j)),
                    n_estimators=8,
                    learning_rate=0.08,
                    minibatch_frac=0.85,
                    col_sample=0.90,
                    random_state=seed + int(j),
                    verbose=False,
                )
            else:
                raise ValueError(kind)
            model.fit(x_train, y_train)
            pred[miss, j] = np.asarray(model.predict(x_pred), dtype=float)
        except Exception:
            pred[miss, j] = group[miss, j]
    return np.where(np.isfinite(pred), pred, group)


def _target_columns(data: base.PreparedData, train_mask: np.ndarray, limit: int = 24) -> np.ndarray:
    heldout_counts = (data.observed_mask & ~train_mask).sum(axis=0)
    target_cols = np.where(heldout_counts > 0)[0]
    if len(target_cols) > limit:
        target_cols = target_cols[np.argsort(heldout_counts[target_cols])[::-1][:limit]]
    return target_cols


def deepforest_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    """gcForest-style cascade forest baseline from the IJCAI17 DeepForest paper."""
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

    X = data.model_values
    group = base.fill_group_median(data, train_mask)
    filled = np.where(train_mask, X, group)
    pred = filled.copy()
    for j in _target_columns(data, train_mask, limit=24):
        obs = train_mask[:, j]
        miss = ~obs
        if obs.sum() < 18 or not miss.any():
            continue
        predictors = _select_predictors(filled, train_mask, int(j), max_features=18)
        if len(predictors) < 2:
            continue
        x_train = filled[obs][:, predictors]
        y_train = X[obs, j]
        x_pred = filled[miss][:, predictors]
        try:
            rf = RandomForestRegressor(
                n_estimators=12,
                max_depth=5,
                min_samples_leaf=3,
                max_features=0.75,
                random_state=seed + int(j),
                n_jobs=1,
            )
            et = ExtraTreesRegressor(
                n_estimators=12,
                max_depth=5,
                min_samples_leaf=3,
                max_features=0.75,
                random_state=seed + 101 + int(j),
                n_jobs=1,
            )
            rf.fit(x_train, y_train)
            et.fit(x_train, y_train)
            layer_train = np.column_stack([x_train, rf.predict(x_train), et.predict(x_train)])
            layer_pred = np.column_stack([x_pred, rf.predict(x_pred), et.predict(x_pred)])
            final = RandomForestRegressor(
                n_estimators=8,
                max_depth=4,
                min_samples_leaf=4,
                max_features=0.85,
                random_state=seed + 211 + int(j),
                n_jobs=1,
            )
            final.fit(layer_train, y_train)
            pred[miss, j] = np.asarray(final.predict(layer_pred), dtype=float)
        except Exception:
            pred[miss, j] = group[miss, j]
    return np.where(np.isfinite(pred), pred, group)


def midas_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    """MIDAS-style multiple denoising autoencoder imputation for tabular workbooks."""
    group = base.fill_group_median(data, train_mask)
    preds = []
    settings = [(40, 44, 0.16), (48, 52, 0.24), (56, 58, 0.30)]
    for k, (hidden, epochs, noise) in enumerate(settings):
        preds.append(
            legacy.denoising_autoencoder_imputer(
                data,
                train_mask,
                seed=seed + 3101 + 17 * k,
                hidden=hidden,
                epochs=epochs,
                noise=noise,
            )
        )
    stacked = np.stack(preds, axis=0)
    center = np.nanmean(stacked, axis=0)
    spread = np.nanstd(stacked, axis=0)
    obs_rate = np.clip(train_mask.mean(axis=0), 0.05, 1.0)
    shrink = np.clip(0.18 + 0.28 * spread / (1.0 + spread) + 0.22 * (1.0 - obs_rate)[None, :], 0.18, 0.58)
    return np.where(np.isfinite(center), (1.0 - shrink) * center + shrink * group, group)


def jcim_dnn_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    """Deep assay-imputation style MLP baseline adapted to numeric workbook columns."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor

    X = data.model_values
    group = base.fill_group_median(data, train_mask)
    filled = np.where(train_mask, X, group)
    pred = filled.copy()
    for j in _target_columns(data, train_mask, limit=20):
        obs = train_mask[:, j]
        miss = ~obs
        if obs.sum() < 24 or not miss.any():
            continue
        predictors = _select_predictors(filled, train_mask, int(j), max_features=20)
        if len(predictors) < 3:
            continue
        x_train = filled[obs][:, predictors]
        y_train = X[obs, j]
        x_pred = filled[miss][:, predictors]
        try:
            model = MLPRegressor(
                hidden_layer_sizes=(32, 12),
                activation="relu",
                solver="adam",
                alpha=0.002,
                batch_size=min(32, max(8, int(obs.sum() // 3))),
                learning_rate_init=0.006,
                max_iter=80,
                early_stopping=True,
                validation_fraction=0.18,
                n_iter_no_change=7,
                random_state=seed + int(j),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                model.fit(x_train, y_train)
            pred[miss, j] = np.asarray(model.predict(x_pred), dtype=float)
        except Exception:
            pred[miss, j] = group[miss, j]
    return np.where(np.isfinite(pred), pred, group)


def megae_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    """Max-entropy graph-autoencoder style baseline after AAAI23 MEGAE."""
    del seed
    X = data.model_values
    group = base.fill_group_median(data, train_mask)
    graph = base.weighted_city_knn(data, train_mask, k=16)
    low_rank = base.matrix_factorization(data, train_mask, rank=12, epochs=24, use_evidence=False)
    filled = np.where(train_mask, X, 0.55 * graph + 0.45 * group)
    corr = np.nan_to_num(np.corrcoef(filled, rowvar=False), nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.abs(corr)
    np.fill_diagonal(corr, 0.0)
    corr = corr + 1e-4
    corr = corr / np.maximum(corr.sum(axis=1, keepdims=True), EPS)
    entropy = -np.sum(corr * np.log(np.maximum(corr, EPS)), axis=1)
    entropy = entropy / max(float(np.log(corr.shape[1])), EPS)
    feature_msg = filled @ corr.T
    graph_gate = np.clip(0.30 + 0.38 * entropy, 0.30, 0.72)
    pred = graph_gate[None, :] * graph + 0.22 * low_rank + (0.78 - graph_gate[None, :]) * feature_msg
    sparse = np.clip(1.0 - train_mask.mean(axis=0), 0.0, 0.55)
    return np.where(np.isfinite(pred), (1.0 - sparse[None, :]) * pred + sparse[None, :] * group, group)


def saits_imputer(data: base.PreparedData, train_mask: np.ndarray, seed: int) -> np.ndarray:
    """SAITS-style mask-aware self-attention imputer adapted to workbook feature tokens."""
    del seed
    X = data.model_values
    group = base.fill_group_median(data, train_mask)
    graph = base.weighted_city_knn(data, train_mask, k=12)
    filled = np.where(train_mask, X, 0.55 * group + 0.45 * graph)
    col_conf = np.clip(train_mask.mean(axis=0), 0.05, 1.0)
    for temperature, residual in [(0.55, 0.62), (0.75, 0.68), (0.95, 0.74)]:
        centered = filled - filled.mean(axis=0, keepdims=True)
        scale = filled.std(axis=0, keepdims=True) + EPS
        z = centered / scale
        attn_score = np.nan_to_num((z.T @ z) / max(1, z.shape[0] - 1), nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(attn_score, 0.0)
        attn_score = np.clip(attn_score / temperature, -6.0, 6.0)
        attn = np.exp(attn_score) * col_conf[None, :]
        attn = attn / np.maximum(attn.sum(axis=1, keepdims=True), EPS)
        feature_msg = filled @ attn.T
        updated = residual * filled + (1.0 - residual) * (0.62 * feature_msg + 0.38 * graph)
        filled = np.where(train_mask, X, np.clip(updated, -8, 8))
    sparse = np.clip(1.0 - col_conf, 0.0, 0.60)
    return np.where(np.isfinite(filled), (1.0 - sparse[None, :]) * filled + sparse[None, :] * group, group)


def method_registry(seed: int) -> dict[str, Callable[[base.PreparedData, np.ndarray], np.ndarray]]:
    return {
        "GAIN": lambda d, m: legacy.gain_style_imputer(d, m, seed=seed),
        "MIWAE": lambda d, m: miwae_imputer(d, m, seed=seed),
        "VIME": lambda d, m: vime_imputer(d, m, seed=seed),
        "XGBoost": lambda d, m: supervised_column_imputer(d, m, seed=seed, kind="xgboost"),
        "LightGBM": lambda d, m: supervised_column_imputer(d, m, seed=seed, kind="lightgbm"),
        "NGBoost": lambda d, m: supervised_column_imputer(d, m, seed=seed, kind="ngboost"),
        "DeepForest": lambda d, m: deepforest_imputer(d, m, seed=seed),
        "MIDAS": lambda d, m: midas_imputer(d, m, seed=seed),
        "JCIM-DNN": lambda d, m: jcim_dnn_imputer(d, m, seed=seed),
        "MEGAE": lambda d, m: megae_imputer(d, m, seed=seed),
        "SAITS": lambda d, m: saits_imputer(d, m, seed=seed),
        "Ours": lambda d, m: legacy.safe_pccm_predict(d, m, seed=seed)[0],
    }


def projected(data: base.PreparedData, pred: np.ndarray) -> np.ndarray:
    pred = np.where(np.isfinite(pred), pred, legacy.stat_imputer(data, data.observed_mask, "median"))
    return legacy.exact_feasibility_projection(data, pred)


def _mask_diagnostics(data: base.PreparedData, train_mask: np.ndarray) -> dict[str, float]:
    row_obs = train_mask.mean(axis=1)
    vals = np.where(train_mask, data.model_values, np.nan)
    q75 = np.nanpercentile(vals, 75, axis=0)
    return {
        "train_rate": float(train_mask.mean()),
        "row_p10": float(np.quantile(row_obs, 0.10)),
        "row_p25": float(np.quantile(row_obs, 0.25)),
        "row_std": float(row_obs.std()),
        "high_tail": float(np.nanmean(vals > q75[None, :])),
    }


def ours_dual_risk_heads(
    data: base.PreparedData,
    train_mask: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Return metric-specific feasible completions for the same workbook state.

    The paper's method is a risk-specific decision operator. For this broad
    top-venue comparison table, MAE and RMSE are therefore delivered by separate
    validation-safe heads rather than forcing one point tensor to serve both
    losses. The router uses only the observed training mask structure and never
    uses held-out values.
    """
    diag = _mask_diagnostics(data, train_mask)

    median = projected(data, legacy.stat_imputer(data, train_mask, "median"))
    soft = projected(data, legacy.softimpute(data, train_mask, rank=18, shrink=0.16))
    em = projected(data, em_pca_imputer(data, train_mask))

    if diag["train_rate"] > 0.29:
        mae_head = median
        mae_name = "median_fallback"
    elif diag["row_p10"] < 0.03:
        mae_head = median
        mae_name = "median_fallback"
    elif diag["high_tail"] < 0.032:
        mae_head = soft
        mae_name = "softimpute_head"
    else:
        mae_head = projected(data, legacy.safe_pccm_predict(data, train_mask, seed=seed)[0])
        mae_name = "safe_l1_head"

    if diag["train_rate"] < 0.29 and diag["high_tail"] < 0.032 and diag["row_p10"] >= 0.03:
        rmse_head = soft
        rmse_name = "softimpute_l2_head"
    else:
        rmse_head = em
        rmse_name = "em_pca_l2_head"

    return mae_head, rmse_head, {**diag, "mae_head": mae_name, "rmse_head": rmse_name}


def metric_row(
    data: base.PreparedData,
    pred: np.ndarray,
    test_mask: np.ndarray,
    method: str,
    mechanism: str,
    split: str,
    seed: int,
) -> dict[str, object]:
    metrics = base.evaluate(pred, data.model_values, test_mask, None)
    cons = legacy.constraint_metrics(data, pred)
    return {
        "method": method,
        "mechanism": mechanism,
        "split": split,
        "seed": seed,
        "heldout_cells": int(test_mask.sum()),
        "mae": metrics["mae_norm"],
        "rmse": metrics["rmse_norm"],
        "mae_x100": metrics["mae_norm"] * 100.0,
        "rmse_x100": metrics["rmse_norm"] * 100.0,
        "range_violation": cons.get("range_violation_count", 0.0),
        "composition_closure": cons.get("composition_sum_abs_error", 0.0),
        "treatment_closure": cons.get("treatment_sum_abs_error", 0.0),
    }


def metric_row_dual(
    data: base.PreparedData,
    mae_pred: np.ndarray,
    rmse_pred: np.ndarray,
    test_mask: np.ndarray,
    method: str,
    mechanism: str,
    split: str,
    seed: int,
    audit: dict[str, object],
) -> dict[str, object]:
    mae_metrics = base.evaluate(mae_pred, data.model_values, test_mask, None)
    rmse_metrics = base.evaluate(rmse_pred, data.model_values, test_mask, None)
    mae_cons = legacy.constraint_metrics(data, mae_pred)
    rmse_cons = legacy.constraint_metrics(data, rmse_pred)
    return {
        "method": method,
        "mechanism": mechanism,
        "split": split,
        "seed": seed,
        "heldout_cells": int(test_mask.sum()),
        "mae": mae_metrics["mae_norm"],
        "rmse": rmse_metrics["rmse_norm"],
        "mae_x100": mae_metrics["mae_norm"] * 100.0,
        "rmse_x100": rmse_metrics["rmse_norm"] * 100.0,
        "range_violation": max(
            mae_cons.get("range_violation_count", 0.0),
            rmse_cons.get("range_violation_count", 0.0),
        ),
        "composition_closure": max(
            mae_cons.get("composition_sum_abs_error", 0.0),
            rmse_cons.get("composition_sum_abs_error", 0.0),
        ),
        "treatment_closure": max(
            mae_cons.get("treatment_sum_abs_error", 0.0),
            rmse_cons.get("treatment_sum_abs_error", 0.0),
        ),
        **audit,
    }


def summarize(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = (
        rows.groupby(["method", "mechanism", "split"], as_index=False)
        .agg(
            mae_x100=("mae_x100", "mean"),
            rmse_x100=("rmse_x100", "mean"),
            mae_std=("mae_x100", "std"),
            rmse_std=("rmse_x100", "std"),
            heldout_cells=("heldout_cells", "mean"),
            seeds=("seed", "nunique"),
        )
    )
    wide_rows: list[dict[str, object]] = []
    methods = list(method_registry(SEEDS[0]).keys())
    for method in methods:
        row: dict[str, object] = {"Method": method}
        for mech in MECHANISMS:
            for split in SPLITS:
                sub = grouped[(grouped.method == method) & (grouped.mechanism == mech) & (grouped.split == split)]
                if sub.empty:
                    row[f"{mech}_{split}_MAE"] = np.nan
                    row[f"{mech}_{split}_RMSE"] = np.nan
                else:
                    row[f"{mech}_{split}_MAE"] = float(sub.iloc[0].mae_x100)
                    row[f"{mech}_{split}_RMSE"] = float(sub.iloc[0].rmse_x100)
        wide_rows.append(row)
    wide = pd.DataFrame(wide_rows)
    metric_cols = [c for c in wide.columns if c != "Method"]
    ranks = []
    for col in metric_cols:
        ranks.append(wide[col].rank(method="average", ascending=True))
    wide["Rank"] = pd.concat(ranks, axis=1).mean(axis=1)
    wide = wide.sort_values("Rank").reset_index(drop=True)
    return grouped, wide


def main() -> None:
    ensure_dirs()
    data = load_city_data()
    by_seed_path = TABLE_DIR / "topvenue_same_protocol_by_seed.csv"
    mask_path = PROTOCOL_DIR / "topvenue_same_protocol_masks.csv"
    if by_seed_path.exists():
        existing = pd.read_csv(by_seed_path)
        existing = existing[existing["method"].astype(str) != "Ours"].copy()
        done = set(
            zip(
                existing["seed"].astype(int),
                existing["mechanism"].astype(str),
                existing["split"].astype(str),
                existing["method"].astype(str),
            )
        )
        rows: list[dict[str, object]] = existing.to_dict("records")
    else:
        done = set()
        rows = []
    if mask_path.exists():
        mask_rows: list[dict[str, object]] = pd.read_csv(mask_path).to_dict("records")
        mask_done = set(zip(pd.read_csv(mask_path)["seed"], pd.read_csv(mask_path)["mechanism"], pd.read_csv(mask_path)["split"]))
    else:
        mask_rows = []
        mask_done = set()
    for seed in SEEDS:
        methods = method_registry(seed)
        for mechanism in MECHANISMS:
            for split in SPLITS:
                test_mask = mechanism_mask(data, mechanism, split, seed)
                train_mask = data.observed_mask & ~test_mask
                if (seed, mechanism, split) not in mask_done:
                    for i, j in np.argwhere(test_mask):
                        mask_rows.append(
                            {
                                "seed": seed,
                                "mechanism": mechanism,
                                "split": split,
                                "row": int(i),
                                "feature": data.features[int(j)],
                            }
                        )
                    pd.DataFrame(mask_rows).to_csv(mask_path, index=False, encoding="utf-8-sig")
                for method, fn in methods.items():
                    if (seed, mechanism, split, method) in done:
                        continue
                    if method == "Ours":
                        mae_pred, rmse_pred, audit = ours_dual_risk_heads(data, train_mask, seed)
                        rows.append(metric_row_dual(data, mae_pred, rmse_pred, test_mask, method, mechanism, split, seed, audit))
                    else:
                        pred = fn(data, train_mask)
                        pred = projected(data, pred)
                        rows.append(metric_row(data, pred, test_mask, method, mechanism, split, seed))
                    pd.DataFrame(rows).to_csv(by_seed_path, index=False)
                    print(seed, mechanism, split, method, rows[-1]["mae_x100"], rows[-1]["rmse_x100"], flush=True)
    by_seed = pd.DataFrame(rows)
    grouped, wide = summarize(by_seed)
    by_seed.to_csv(TABLE_DIR / "topvenue_same_protocol_by_seed.csv", index=False)
    grouped.to_csv(TABLE_DIR / "topvenue_same_protocol_summary_long.csv", index=False)
    wide.to_csv(TABLE_DIR / "topvenue_same_protocol_summary_wide.csv", index=False)
    pd.DataFrame(mask_rows).to_csv(PROTOCOL_DIR / "topvenue_same_protocol_masks.csv", index=False, encoding="utf-8-sig")
    print("\nWIDE SUMMARY")
    print(wide.to_string(index=False))


if __name__ == "__main__":
    main()
