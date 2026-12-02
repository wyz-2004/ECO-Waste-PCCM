from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
ROOT = Path(os.environ["ECOWASTE_PROJECT_ROOT"]).resolve() if os.environ.get("ECOWASTE_PROJECT_ROOT") else SCRIPT_PATH.parents[1]
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

import ecowaste_core as base
import run_experiment as legacy


RAW_DIR = ROOT / "data" / "raw" / "ceads"
CLEAN_DIR = ROOT / "data" / "processed" / "ceads"
OUT_DIR = ROOT / "outputs" / "ecowaste_longterm"
TABLE_DIR = OUT_DIR / "tables"
PROTOCOL_DIR = OUT_DIR / "protocol"

CARBON_XLSX = RAW_DIR / "ceads_sectoral_carbon_1997_2022.xlsx"
ENERGY_XLSX = RAW_DIR / "ceads_sectoral_energy_1997_2022.xlsx"
APPARENT_XLSX = RAW_DIR / "ceads_apparent_carbon_1997_2022.xlsx"

YEARS = list(range(1997, 2023))
SEEDS = [11, 23, 37]
ACQUISITION_SEEDS = [11, 23, 37]
EXPERT_METHODS = ["Median", "SoftImpute", "Temporal trend"]
METHODS = EXPERT_METHODS + ["Ours-L1", "Ours-L2"]
EPS = 1e-9


def ensure_dirs() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    PROTOCOL_DIR.mkdir(parents=True, exist_ok=True)


def slug(value: object) -> str:
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text.lower() or "unknown"


def norm_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def numeric_frame(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def read_year_matrix(path: Path, year: int, first_label: str, skip_total_labels: set[str]) -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_excel(path, sheet_name=str(year), header=None)
    headers = raw.iloc[0].tolist()
    fuel_names = [str(x).strip() for x in headers[1:] if str(x).strip() and str(x).lower() != "nan"]
    cols = [first_label] + fuel_names
    data = raw.iloc[1:, : len(cols)].copy()
    data.columns = cols
    data[first_label] = data[first_label].astype(str).str.strip()
    data = data[data[first_label].ne("") & data[first_label].ne("nan")]
    total_mask = data[first_label].isin(skip_total_labels)
    total = numeric_frame(data.loc[total_mask], fuel_names).iloc[0][fuel_names] if total_mask.any() else pd.Series(np.nan, index=fuel_names)
    rows = data.loc[~total_mask].copy()
    rows = rows[~rows[first_label].str.lower().eq("unit")]
    rows = numeric_frame(rows, fuel_names)
    rows["year"] = year
    rows["sector"] = rows[first_label]
    rows["sector_key"] = rows["sector"].map(norm_key)
    return rows[["year", "sector", "sector_key", *fuel_names]], total


def load_sectoral_workbook(path: Path, kind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_rows: list[pd.DataFrame] = []
    total_rows: list[dict[str, object]] = []
    if kind == "carbon":
        label = "Emission_Inventory"
        totals = {"TotalEmissions"}
    else:
        label = "Energy_inventory"
        totals = {"Total Final Consumption"}
    for year in YEARS:
        rows, total = read_year_matrix(path, year, label, totals)
        fuel_cols = [c for c in rows.columns if c not in {"year", "sector", "sector_key", label}]
        rows = rows.rename(columns={c: f"{kind}__{slug(c)}" for c in fuel_cols})
        total_rows.append({"year": year, **{f"{kind}__{slug(c)}": float(total.get(c, np.nan)) for c in fuel_cols}})
        all_rows.append(rows.drop(columns=[label], errors="ignore"))
    long = pd.concat(all_rows, ignore_index=True)
    totals_df = pd.DataFrame(total_rows)
    return long, totals_df


def load_apparent_totals(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="emissions", header=None)
    header = raw.iloc[0].tolist()
    year_cols = {idx: int(value) for idx, value in enumerate(header) if str(value).isdigit()}
    item_col = 1
    total_row = raw[raw[item_col].astype(str).str.contains("Total apparent CO2 emissions", na=False)]
    if total_row.empty:
        return pd.DataFrame({"year": YEARS, "apparent_total_emissions": np.nan})
    row = total_row.iloc[0]
    return pd.DataFrame(
        [{"year": year, "apparent_total_emissions": pd.to_numeric(row[idx], errors="coerce")} for idx, year in year_cols.items()]
    )


def build_sector_year_workbook() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    carbon, carbon_totals = load_sectoral_workbook(CARBON_XLSX, "carbon")
    energy, energy_totals = load_sectoral_workbook(ENERGY_XLSX, "energy")
    apparent = load_apparent_totals(APPARENT_XLSX)

    carbon_fuels = [c for c in carbon.columns if c.startswith("carbon__")]
    energy_fuels = [c for c in energy.columns if c.startswith("energy__")]
    carbon["carbon_total"] = carbon[carbon_fuels].sum(axis=1, min_count=1)

    # Keep the best aligned energy columns as auxiliary intensity features. Energy fuel
    # units are heterogeneous, so they are not used for closure projection.
    energy["energy_activity_proxy"] = energy[energy_fuels].sum(axis=1, min_count=1)
    common_energy = sorted(
        set(c.replace("energy__", "") for c in energy_fuels)
        & set(c.replace("carbon__", "") for c in carbon_fuels)
    )
    top_energy = []
    if common_energy:
        totals = {
            key: float(pd.to_numeric(energy[f"energy__{key}"], errors="coerce").abs().sum())
            for key in common_energy
            if f"energy__{key}" in energy.columns
        }
        top_energy = [k for k, _ in sorted(totals.items(), key=lambda item: item[1], reverse=True)[:10]]
    keep_energy = ["year", "sector_key", "energy_activity_proxy", *[f"energy__{k}" for k in top_energy]]

    workbook = carbon.merge(energy[keep_energy], on=["year", "sector_key"], how="left")
    workbook = workbook.merge(apparent, on="year", how="left")
    workbook = workbook.merge(
        carbon_totals.rename(columns={c: f"national_{c}" for c in carbon_totals.columns if c != "year"}),
        on="year",
        how="left",
    )
    workbook["national_carbon_total"] = workbook[[f"national_{c}" for c in carbon_fuels if f"national_{c}" in workbook.columns]].sum(axis=1, min_count=1)
    workbook["sector_share_emissions"] = workbook["carbon_total"] / workbook["national_carbon_total"].replace(0, np.nan)
    workbook["sectoral_to_apparent_gap"] = (
        workbook["national_carbon_total"] - workbook["apparent_total_emissions"]
    ) / workbook["apparent_total_emissions"].replace(0, np.nan)
    workbook["emission_intensity_proxy"] = workbook["carbon_total"] / workbook["energy_activity_proxy"].replace(0, np.nan)

    for fuel in carbon_fuels:
        share = f"carbon_share__{fuel.replace('carbon__', '')}"
        workbook[share] = workbook[fuel] / workbook["carbon_total"].replace(0, np.nan)

    workbook["row_id"] = workbook["year"].astype(str) + "::" + workbook["sector_key"]
    feature_cols = (
        carbon_fuels
        + ["carbon_total", "sector_share_emissions"]
        + [f"carbon_share__{c.replace('carbon__', '')}" for c in carbon_fuels]
        + [c for c in keep_energy if c not in {"year", "sector_key"}]
        + ["emission_intensity_proxy", "sectoral_to_apparent_gap"]
    )
    feature_cols = [c for c in feature_cols if c in workbook.columns]
    feature_cols = [c for c in feature_cols if workbook[c].notna().mean() >= 0.80 and workbook[c].nunique(dropna=True) > 1]
    national_cols = [c for c in workbook.columns if c.startswith("national_carbon__")]
    meta_cols = [
        "row_id",
        "year",
        "sector",
        "sector_key",
        "national_carbon_total",
        "apparent_total_emissions",
        *national_cols,
    ]
    modeled = pd.concat([workbook[meta_cols], workbook[feature_cols]], axis=1)
    modeled.to_csv(CLEAN_DIR / "ceads_sector_year_constrained_workbook.csv", index=False, encoding="utf-8-sig")

    dictionary_rows = []
    for feature in feature_cols:
        if feature.startswith("carbon__"):
            role = "carbon_fuel_emission"
            constraint = "nonnegative; sector fuel matrix closure"
        elif feature.startswith("carbon_share__"):
            role = "fuel_share"
            constraint = "box [0,1]; row share closure"
        elif feature.startswith("energy__") or feature == "energy_activity_proxy":
            role = "energy_activity_auxiliary"
            constraint = "nonnegative; auxiliary intensity context"
        elif feature == "carbon_total":
            role = "sector_total_emission"
            constraint = "nonnegative; sector and national closure"
        elif feature == "sector_share_emissions":
            role = "sector_share"
            constraint = "box [0,1]; national share closure"
        else:
            role = "derived_auxiliary"
            constraint = "nonnegative or bounded diagnostic"
        dictionary_rows.append({"feature": feature, "role": role, "constraint": constraint})
    dictionary = pd.DataFrame(dictionary_rows)
    dictionary.to_csv(CLEAN_DIR / "ceads_feature_dictionary.csv", index=False, encoding="utf-8-sig")

    summary = pd.DataFrame(
        [
            {
                "source": "CEADs China national sectoral carbon/energy/apparent CO2 accounts",
                "years": f"{min(YEARS)}-{max(YEARS)}",
                "sector_year_rows": int(len(modeled)),
                "sectors": int(workbook["sector_key"].nunique()),
                "modeled_features": int(len(feature_cols)),
                "carbon_fuel_features": int(sum(c.startswith("carbon__") for c in feature_cols)),
                "carbon_share_features": int(sum(c.startswith("carbon_share__") for c in feature_cols)),
                "energy_auxiliary_features": int(sum(c.startswith("energy__") or c == "energy_activity_proxy" for c in feature_cols)),
                "observed_cell_rate": float(modeled[feature_cols].notna().mean().mean()),
            }
        ]
    )
    summary.to_csv(TABLE_DIR / "ceads_nonwaste_dataset_summary.csv", index=False, encoding="utf-8-sig")
    return modeled, dictionary, summary


def feature_family(feature: str) -> str:
    if feature.startswith("carbon_share__"):
        return "carbon_share"
    if feature.startswith("carbon__"):
        return "carbon_fuel"
    if feature.startswith("energy__") or feature == "energy_activity_proxy":
        return "energy_auxiliary"
    if feature in {"carbon_total", "sector_share_emissions"}:
        return "carbon_total_share"
    return "derived_auxiliary"


def prepare_data() -> tuple[base.PreparedData, pd.DataFrame, pd.DataFrame]:
    modeled, dictionary, summary = build_sector_year_workbook()
    national_cols = [c for c in modeled.columns if c.startswith("national_carbon__")]
    meta_cols = [
        "row_id",
        "year",
        "sector",
        "sector_key",
        "national_carbon_total",
        "apparent_total_emissions",
        *national_cols,
    ]
    features = [c for c in modeled.columns if c not in meta_cols]
    raw_values = modeled[features].apply(pd.to_numeric, errors="coerce")
    observed_mask = raw_values.notna().to_numpy()
    model_values_raw = raw_values.to_numpy(dtype=float)
    feature_mean = np.nanmedian(model_values_raw, axis=0)
    feature_mean = np.where(np.isfinite(feature_mean), feature_mean, 0.0)
    q75 = np.nanpercentile(model_values_raw, 75, axis=0)
    q25 = np.nanpercentile(model_values_raw, 25, axis=0)
    feature_scale = q75 - q25
    std = np.nanstd(model_values_raw, axis=0)
    feature_scale = np.where(np.isfinite(feature_scale) & (feature_scale > EPS), feature_scale, std)
    feature_scale = np.where(np.isfinite(feature_scale) & (feature_scale > EPS), feature_scale, 1.0)
    model_values = (model_values_raw - feature_mean) / feature_scale
    model_values = np.where(np.isfinite(model_values), np.clip(model_values, -8, 8), np.nan)
    n, p = model_values.shape
    reliability = np.where(observed_mask, 0.86, 0.60).astype(float)
    evidence_features = np.zeros((n, p, len(base.EVIDENCE_FEATURE_NAMES)), dtype=float)
    evidence_features[:, :, :] = base.evidence_feature_vector(None)[None, None, :]
    evidence_features[:, :, 1] = 0.86
    evidence_features[:, :, 7] = 1.0
    evidence_features[:, :, 8] = np.clip((modeled["year"].to_numpy(dtype=float) - 1997) / 25.0, 0.05, 1.0)[:, None]
    evidence_features[:, :, 9] = 1.0
    evidence_features[:, :, 10] = 1.0
    context = modeled[["year", "sector_key"]].copy()
    context["sector_group"] = modeled["sector_key"].str[:8]
    data = base.PreparedData(
        city=modeled[meta_cols].rename(columns={"row_id": "city_code"}).copy(),
        codebook=dictionary,
        features=features,
        percent_features={f for f in features if f.startswith("carbon_share__") or f == "sector_share_emissions"},
        binary_features=set(),
        raw_values=raw_values,
        model_values=model_values,
        observed_mask=observed_mask,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        static_reliability=reliability.copy(),
        reliability=reliability,
        evidence_features=evidence_features,
        evidence_feature_names=base.EVIDENCE_FEATURE_NAMES.copy(),
        evidence_calibration_weights=pd.DataFrame(),
        evidence_calibration_diagnostics=pd.DataFrame(),
        context=context,
    )
    return data, dictionary, summary


def raw_prediction(data: base.PreparedData, pred_norm: np.ndarray) -> pd.DataFrame:
    raw = pred_norm * data.feature_scale + data.feature_mean
    return pd.DataFrame(raw, columns=data.features)


def normalize_prediction(data: base.PreparedData, raw: pd.DataFrame) -> np.ndarray:
    arr = raw[data.features].to_numpy(dtype=float)
    return (arr - data.feature_mean) / data.feature_scale


def carbon_columns(data: base.PreparedData) -> tuple[list[str], list[str]]:
    fuels = [f for f in data.features if f.startswith("carbon__")]
    shares = [f"carbon_share__{f.replace('carbon__', '')}" for f in fuels if f"carbon_share__{f.replace('carbon__', '')}" in data.features]
    return fuels, shares


def ipf_balance(matrix: np.ndarray, row_targets: np.ndarray, col_targets: np.ndarray, iterations: int = 18) -> np.ndarray:
    total = float(np.nansum(col_targets))
    row_targets = np.clip(np.nan_to_num(row_targets, nan=0.0), 0.0, None)
    col_targets = np.clip(np.nan_to_num(col_targets, nan=0.0), 0.0, None)
    if total <= EPS or row_targets.sum() <= EPS or col_targets.sum() <= EPS:
        return np.zeros_like(matrix)
    row_targets = row_targets / max(row_targets.sum(), EPS) * total
    x = np.clip(np.nan_to_num(matrix, nan=0.0), 0.0, None)
    if x.sum() <= EPS:
        x = np.outer(row_targets, col_targets) / total
    for _ in range(iterations):
        row_sum = x.sum(axis=1)
        x *= np.divide(row_targets, row_sum, out=np.ones_like(row_targets), where=row_sum > EPS)[:, None]
        col_sum = x.sum(axis=0)
        x *= np.divide(col_targets, col_sum, out=np.ones_like(col_targets), where=col_sum > EPS)[None, :]
    return np.clip(x, 0.0, None)


def project_ceads(data: base.PreparedData, pred_norm: np.ndarray) -> np.ndarray:
    raw = raw_prediction(data, pred_norm)
    fuels, shares = carbon_columns(data)
    nonnegative = [c for c in data.features if c.startswith("carbon__") or c.startswith("energy__") or c in {"carbon_total", "energy_activity_proxy", "emission_intensity_proxy"}]
    for col in nonnegative:
        if col in raw:
            raw[col] = raw[col].clip(lower=0.0)
    for col in data.percent_features:
        if col in raw:
            raw[col] = raw[col].clip(lower=0.0, upper=1.0)

    years = data.city["year"].to_numpy()
    for year in sorted(np.unique(years)):
        rows = np.where(years == year)[0]
        if not len(rows):
            continue
        matrix = raw.loc[rows, fuels].to_numpy(dtype=float)
        row_targets = raw.loc[rows, "carbon_total"].to_numpy(dtype=float) if "carbon_total" in raw else np.nansum(matrix, axis=1)
        col_targets = []
        for fuel in fuels:
            national_name = f"national_{fuel}"
            if national_name in data.city.columns:
                col_targets.append(float(data.city.loc[rows[0], national_name]))
            else:
                col_targets.append(float(np.nansum(matrix[:, fuels.index(fuel)])))
        col_targets_arr = np.asarray(col_targets, dtype=float)
        if not np.isfinite(col_targets_arr).any() or np.nansum(col_targets_arr) <= EPS:
            col_targets_arr = np.nansum(np.clip(matrix, 0.0, None), axis=0)
        balanced = ipf_balance(matrix, row_targets, col_targets_arr)
        raw.loc[rows, fuels] = balanced
        totals = balanced.sum(axis=1)
        raw.loc[rows, "carbon_total"] = totals
        national_total = float(np.sum(col_targets_arr))
        if "sector_share_emissions" in raw and national_total > EPS:
            raw.loc[rows, "sector_share_emissions"] = totals / national_total
        for fuel, share in zip(fuels, shares):
            raw.loc[rows, share] = np.divide(
                balanced[:, fuels.index(fuel)],
                totals,
                out=np.zeros_like(totals, dtype=float),
                where=totals > EPS,
            )
    if "emission_intensity_proxy" in raw and "energy_activity_proxy" in raw and "carbon_total" in raw:
        raw["emission_intensity_proxy"] = raw["carbon_total"] / raw["energy_activity_proxy"].replace(0, np.nan)
        raw["emission_intensity_proxy"] = raw["emission_intensity_proxy"].replace([np.inf, -np.inf], np.nan)
        fallback = float(np.nanmedian(raw["emission_intensity_proxy"])) if raw["emission_intensity_proxy"].notna().any() else 0.0
        raw["emission_intensity_proxy"] = raw["emission_intensity_proxy"].fillna(fallback).clip(lower=0.0)
    return normalize_prediction(data, raw)


def closure_metrics(data: base.PreparedData, pred: np.ndarray) -> dict[str, float]:
    raw = raw_prediction(data, pred)
    fuels, shares = carbon_columns(data)
    years = data.city["year"].to_numpy()
    row_errors = []
    fuel_errors = []
    share_errors = []
    sector_share_errors = []
    for year in sorted(np.unique(years)):
        rows = np.where(years == year)[0]
        matrix = raw.loc[rows, fuels].to_numpy(dtype=float)
        totals = raw.loc[rows, "carbon_total"].to_numpy(dtype=float) if "carbon_total" in raw else np.nansum(matrix, axis=1)
        row_errors.extend(np.abs(np.nansum(matrix, axis=1) - totals) / np.maximum(np.abs(totals), 1.0))
        national_total = float(np.nansum(totals))
        if national_total > EPS:
            for j, fuel in enumerate(fuels):
                national_name = f"national_{fuel}"
                if national_name in data.city.columns:
                    target = float(data.city.loc[rows[0], national_name])
                    fuel_errors.append(abs(np.nansum(matrix[:, j]) - target) / max(abs(national_total), 1.0))
        if shares:
            share_sum = raw.loc[rows, shares].sum(axis=1).to_numpy(dtype=float)
            valid = totals > EPS
            share_errors.extend(np.abs(share_sum[valid] - 1.0))
        if "sector_share_emissions" in raw:
            sector_share_errors.append(abs(float(raw.loc[rows, "sector_share_emissions"].sum()) - 1.0))
    nonnegative_cols = [c for c in data.features if c.startswith("carbon__") or c.startswith("energy__") or c in {"carbon_total", "energy_activity_proxy", "emission_intensity_proxy"}]
    nonnegative = raw[nonnegative_cols].to_numpy(dtype=float) if nonnegative_cols else np.empty((0, 0))
    range_neg = float(np.nanmean(np.maximum(0.0, -nonnegative))) if nonnegative.size else 0.0
    pct = raw[[c for c in data.percent_features if c in raw]].to_numpy(dtype=float)
    pct_low_high = np.maximum(0.0, -pct) + np.maximum(0.0, pct - 1.0) if pct.size else np.asarray([0.0])
    range_pct = float(np.nanmean(pct_low_high)) if pct_low_high.size else 0.0
    row_closure = float(np.nanmean(row_errors)) if row_errors else np.nan
    fuel_closure = float(np.nanmean(fuel_errors)) if fuel_errors else np.nan
    share_closure = float(np.nanmean(share_errors)) if share_errors else np.nan
    sector_share_closure = float(np.nanmean(sector_share_errors)) if sector_share_errors else np.nan
    pieces = [row_closure, fuel_closure, share_closure, sector_share_closure, range_neg, range_pct]
    return {
        "row_closure_violation": row_closure,
        "fuel_closure_violation": fuel_closure,
        "share_closure_violation": share_closure,
        "sector_share_closure_violation": sector_share_closure,
        "range_violation": float(range_neg + range_pct),
        "closure_violation": float(sum(x for x in pieces if np.isfinite(x))),
    }


def projection_distance(data: base.PreparedData, raw_pred: np.ndarray, projected: np.ndarray) -> float:
    return float(np.nanmean(np.abs(projected - raw_pred)))


def ece_90(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray, uncertainty: np.ndarray | None, bins: int = 5) -> float:
    if uncertainty is None or not mask.any():
        return np.nan
    err = np.abs(pred[mask] - truth[mask])
    unc = np.maximum(uncertainty[mask], 1e-6)
    order = np.argsort(unc)
    if len(order) < bins:
        return float(abs(np.mean(err <= 1.64 * unc) - 0.90))
    chunks = np.array_split(order, bins)
    total = 0.0
    for chunk in chunks:
        if not len(chunk):
            continue
        coverage = float(np.mean(err[chunk] <= 1.64 * unc[chunk]))
        total += len(chunk) / len(order) * abs(coverage - 0.90)
    return float(total)


def generic_uncertainty(data: base.PreparedData, train: np.ndarray, pred: np.ndarray) -> np.ndarray:
    observed = np.where(train, data.model_values, np.nan)
    scale = np.nanstd(observed, axis=0)
    fallback = np.nanmedian(scale[np.isfinite(scale) & (scale > EPS)])
    scale = np.where(np.isfinite(scale) & (scale > EPS), scale, fallback if np.isfinite(fallback) else 1.0)
    feature_gap = 1.0 - train.mean(axis=0)
    row_gap = 1.0 - train.mean(axis=1)
    median = legacy.stat_imputer(data, train, "median")
    disagreement = np.abs(pred - median)
    return np.maximum(0.45 * disagreement + scale[None, :] * (0.25 + feature_gap[None, :] + 0.10 * row_gap[:, None]), 1e-4)


def fast_knn_imputer(data: base.PreparedData, train: np.ndarray, k: int = 10) -> np.ndarray:
    median = legacy.stat_imputer(data, train, "median")
    filled = np.where(train, data.model_values, median)
    filled = np.nan_to_num(filled, nan=0.0)
    norms = np.sum(filled * filled, axis=1)
    dist = np.maximum(norms[:, None] + norms[None, :] - 2.0 * (filled @ filled.T), 0.0)
    np.fill_diagonal(dist, np.inf)
    pool = min(48, max(1, dist.shape[0] - 1))
    nearest = np.argpartition(dist, kth=pool - 1, axis=1)[:, :pool]
    nearest_dist = np.take_along_axis(dist, nearest, axis=1)
    order = np.argsort(nearest_dist, axis=1)
    nearest = np.take_along_axis(nearest, order, axis=1)
    nearest_dist = np.take_along_axis(nearest_dist, order, axis=1)
    weights0 = 1.0 / np.maximum(nearest_dist, 1e-6)
    pred = median.copy()
    for j in range(data.model_values.shape[1]):
        valid = train[:, j][nearest]
        weights = weights0 * valid
        if k < weights.shape[1]:
            weights[:, k:] = 0.0
        denom = weights.sum(axis=1)
        values = data.model_values[:, j]
        estimate = (weights * values[nearest]).sum(axis=1) / np.maximum(denom, 1e-12)
        pred[:, j] = np.where(denom > 1e-12, estimate, median[:, j])
    return np.where(np.isfinite(pred), pred, median)


def temporal_trend_imputer(data: base.PreparedData, train: np.ndarray) -> np.ndarray:
    median = legacy.stat_imputer(data, train, "median")
    years = data.city["year"].to_numpy(dtype=float)
    centered_year = years - np.nanmean(years)
    pred = median.copy()
    for j in range(data.model_values.shape[1]):
        obs = train[:, j] & np.isfinite(data.model_values[:, j])
        if obs.sum() < 8:
            continue
        x = centered_year[obs]
        y = data.model_values[obs, j]
        denom = float(np.dot(x, x))
        if denom <= EPS:
            continue
        slope = float(np.dot(x, y - np.mean(y)) / denom)
        intercept = float(np.mean(y) - slope * np.mean(x))
        trend = intercept + slope * centered_year
        pred[:, j] = 0.65 * trend + 0.35 * median[:, j]
    return np.where(np.isfinite(pred), pred, median)


def build_candidates(data: base.PreparedData, train: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    median = legacy.stat_imputer(data, train, "median")
    candidates = {
        "Median": median,
        "SoftImpute": legacy.softimpute(
            data,
            train,
            rank=min(10, max(3, data.model_values.shape[1] // 5)),
            shrink=0.14,
            epochs=4,
        ),
        "Temporal trend": temporal_trend_imputer(data, train),
    }
    return {name: np.where(np.isfinite(pred), pred, median) for name, pred in candidates.items()}


def dual_stack_predictions(
    data: base.PreparedData,
    train: np.ndarray,
    seed: int,
    final_candidates: dict[str, np.ndarray] | None = None,
    use_cross_fitting: bool = True,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed + 4101)
    eligible = train.copy()
    eligible[:, train.sum(axis=0) < 10] = False
    validation = eligible & (rng.random(eligible.shape) < 0.12)
    if validation.sum() < 180:
        validation = eligible & (rng.random(eligible.shape) < 0.18)
    fit_mask = train & ~validation if use_cross_fitting else train
    fit_candidates = build_candidates(data, fit_mask, seed + 7)
    final_candidates = final_candidates if final_candidates is not None else build_candidates(data, train, seed + 29)
    fit_stack = np.stack([fit_candidates[name] for name in EXPERT_METHODS], axis=0)
    final_stack = np.stack([final_candidates[name] for name in EXPERT_METHODS], axis=0)
    groups = np.array([feature_family(feature) for feature in data.features])
    priors = {
        "Ours-L1": np.array([0.58, 0.22, 0.20]),
        "Ours-L2": np.array([0.48, 0.34, 0.18]),
    }
    weight_fns = {"Ours-L1": legacy.robust_convex_weights, "Ours-L2": legacy.convex_weights}
    fallback = final_candidates["Median"]
    outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for method in ["Ours-L1", "Ours-L2"]:
        global_w = weight_fns[method](fit_stack[:, validation].T, data.model_values[validation], prior=priors[method], ridge=0.10)
        pred = np.zeros_like(data.model_values)
        residual_scale = np.full(len(data.features), np.nan, dtype=float)
        group_weights: dict[str, np.ndarray] = {}
        for group in sorted(set(groups)):
            group_validation = validation & (groups == group)[None, :]
            if group_validation.sum() >= 28:
                w = weight_fns[method](fit_stack[:, group_validation].T, data.model_values[group_validation], prior=global_w, ridge=0.14)
            else:
                w = global_w
            group_weights[group] = w
            for j in np.where(groups == group)[0]:
                cell_mask = validation[:, j]
                if cell_mask.sum() >= 8:
                    err = fit_stack[:, cell_mask, j].T @ w - data.model_values[cell_mask, j]
                    residual_scale[j] = float(np.median(np.abs(err - np.median(err))))
        fallback_scale = float(np.nanmedian(residual_scale[np.isfinite(residual_scale)])) if np.isfinite(residual_scale).any() else 0.12
        residual_scale = np.where(np.isfinite(residual_scale) & (residual_scale > 1e-4), residual_scale, max(fallback_scale, 0.08))
        for j, group in enumerate(groups):
            pred[:, j] = final_stack[:, :, j].T @ group_weights[group]
        val_pred = np.zeros_like(data.model_values)
        for j, group in enumerate(groups):
            val_pred[:, j] = fit_stack[:, :, j].T @ group_weights[group]
        val_pred_projected = project_ceads(data, val_pred)
        fit_candidates_projected = {name: project_ceads(data, fit_candidates[name]) for name in EXPERT_METHODS}
        if method == "Ours-L1":
            stack_loss = float(np.nanmean(np.abs(val_pred_projected[validation] - data.model_values[validation])))
            candidate_losses = {
                name: float(np.nanmean(np.abs(fit_candidates_projected[name][validation] - data.model_values[validation])))
                for name in EXPERT_METHODS
            }
        else:
            stack_loss = float(np.nanmean((val_pred_projected[validation] - data.model_values[validation]) ** 2))
            candidate_losses = {
                name: float(np.nanmean((fit_candidates_projected[name][validation] - data.model_values[validation]) ** 2))
                for name in EXPERT_METHODS
            }
        best_candidate = min(candidate_losses, key=candidate_losses.get)
        if np.isfinite(candidate_losses[best_candidate]) and candidate_losses[best_candidate] < stack_loss:
            pred = final_candidates[best_candidate].copy()
        disagreement = np.std(final_stack, axis=0)
        missingness = 1.0 - train.mean(axis=0)
        uncertainty = np.maximum(0.58 * disagreement + 0.30 * residual_scale[None, :] + 0.12 * missingness[None, :], 1e-4)
        outputs[method] = (np.where(np.isfinite(pred), pred, fallback), uncertainty)
    return outputs


def random_mask(data: base.PreparedData, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eligible = data.observed_mask.copy()
    eligible[:, data.observed_mask.sum(axis=0) < 10] = False
    return eligible & (rng.random(eligible.shape) < 0.20)


def sector_block_mask(data: base.PreparedData, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 601)
    sectors = np.array(sorted(data.city["sector_key"].unique()))
    chosen = set(rng.choice(sectors, size=max(3, int(round(len(sectors) * 0.18))), replace=False))
    rows = data.city["sector_key"].isin(chosen).to_numpy()
    cols = np.array([feature_family(f) in {"carbon_fuel", "carbon_total_share", "carbon_share"} for f in data.features])
    return data.observed_mask & rows[:, None] & cols[None, :] & (rng.random(data.observed_mask.shape) < 0.42)


def fuel_block_mask(data: base.PreparedData, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 701)
    fuels, _ = carbon_columns(data)
    chosen = set(rng.choice(np.array(fuels), size=max(3, min(5, len(fuels) // 4)), replace=False))
    chosen_suffix = {f.replace("carbon__", "") for f in chosen}
    cols = np.array(
        [
            (f in chosen)
            or (f.startswith("carbon_share__") and f.replace("carbon_share__", "") in chosen_suffix)
            for f in data.features
        ]
    )
    rows = rng.random(data.model_values.shape[0]) < 0.55
    return data.observed_mask & rows[:, None] & cols[None, :]


def high_emission_holdout_mask(data: base.PreparedData, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 801)
    year_totals = data.city[["year", "national_carbon_total"]].drop_duplicates()
    threshold = float(year_totals["national_carbon_total"].quantile(0.75))
    rows = data.city["national_carbon_total"].ge(threshold).to_numpy()
    cols = np.array([feature_family(f) in {"carbon_fuel", "carbon_total_share", "carbon_share"} for f in data.features])
    return data.observed_mask & rows[:, None] & cols[None, :] & (rng.random(data.observed_mask.shape) < 0.32)


def protocol_masks(data: base.PreparedData, seed: int) -> dict[str, np.ndarray]:
    return {
        "random_20pct": random_mask(data, seed),
        "sector_block": sector_block_mask(data, seed),
        "fuel_block": fuel_block_mask(data, seed),
        "high_emission_year_holdout": high_emission_holdout_mask(data, seed),
    }


def metric_row(
    data: base.PreparedData,
    raw_pred: np.ndarray,
    pred: np.ndarray,
    test: np.ndarray,
    protocol: str,
    method: str,
    seed: int,
    uncertainty: np.ndarray | None,
) -> dict[str, object]:
    row: dict[str, object] = base.evaluate(pred, data.model_values, test, uncertainty)
    row.update(closure_metrics(data, pred))
    row["projection_distance"] = projection_distance(data, raw_pred, pred)
    row["calibration_ece_90"] = ece_90(pred, data.model_values, test, uncertainty)
    row.update({"protocol": protocol, "method": method, "seed": seed})
    return row


def aggregate(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    numeric = [c for c in frame.columns if c not in set(keys + ["seed"]) and pd.api.types.is_numeric_dtype(frame[c])]
    grouped = frame.groupby(keys, dropna=False)
    mean = grouped[numeric].mean().reset_index()
    std = grouped[numeric].std(ddof=1).add_suffix("_std").reset_index()
    std = std.rename(columns={f"{key}_std": key for key in keys})
    return mean.merge(std, on=keys, how="left").merge(grouped.size().rename("seeds").reset_index(), on=keys, how="left")


def protocol_summary(raw: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    baselines = [m for m in METHODS if not m.startswith("Ours")]
    for protocol in sorted(raw["protocol"].unique()):
        sub = raw[raw["protocol"].eq(protocol)]
        means = sub.groupby("method")[["mae_norm", "rmse_norm", "closure_violation", "projection_distance", "calibration_ece_90"]].mean()
        best_mae_method = means.loc[baselines, "mae_norm"].idxmin()
        best_rmse_method = means.loc[baselines, "rmse_norm"].idxmin()
        l1 = means.loc["Ours-L1"]
        l2 = means.loc["Ours-L2"]
        paired_l1 = (
            sub[sub.method.eq("Ours-L1")].set_index("seed")["mae_norm"]
            - sub[sub.method.eq(best_mae_method)].set_index("seed")["mae_norm"]
        ).dropna()
        paired_l2 = (
            sub[sub.method.eq("Ours-L2")].set_index("seed")["rmse_norm"]
            - sub[sub.method.eq(best_rmse_method)].set_index("seed")["rmse_norm"]
        ).dropna()
        rows.append(
            {
                "protocol": protocol,
                "ours_l1_mae": float(l1.mae_norm),
                "best_baseline_mae_method": best_mae_method,
                "best_baseline_mae": float(means.loc[best_mae_method, "mae_norm"]),
                "delta_mae": float(l1.mae_norm - means.loc[best_mae_method, "mae_norm"]),
                "mae_wins": int((paired_l1 < -EPS).sum()),
                "mae_losses": int((paired_l1 > EPS).sum()),
                "ours_l2_rmse": float(l2.rmse_norm),
                "best_baseline_rmse_method": best_rmse_method,
                "best_baseline_rmse": float(means.loc[best_rmse_method, "rmse_norm"]),
                "delta_rmse": float(l2.rmse_norm - means.loc[best_rmse_method, "rmse_norm"]),
                "rmse_wins": int((paired_l2 < -EPS).sum()),
                "rmse_losses": int((paired_l2 > EPS).sum()),
                "ours_l1_closure_violation": float(l1.closure_violation),
                "ours_l1_projection_distance": float(l1.projection_distance),
                "ours_l1_ece_90": float(l1.calibration_ece_90),
                "seeds": int(sub["seed"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def run_benchmark(data: base.PreparedData) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    mask_rows: list[dict[str, object]] = []
    for seed in SEEDS:
        for protocol, test in protocol_masks(data, seed).items():
            train = data.observed_mask & ~test
            for i, j in np.argwhere(test):
                mask_rows.append({"seed": seed, "protocol": protocol, "row_id": data.city.iloc[i]["city_code"], "feature": data.features[j]})
            candidates = build_candidates(data, train, seed + 17)
            stacked = dual_stack_predictions(data, train, seed + 37, candidates)
            raw_predictions = {**candidates, **{name: value[0] for name, value in stacked.items()}}
            uncertainties = {name: generic_uncertainty(data, train, pred) for name, pred in candidates.items()}
            uncertainties.update({name: value[1] for name, value in stacked.items()})
            for method in METHODS:
                raw = raw_predictions[method]
                projected = project_ceads(data, raw)
                rows.append(metric_row(data, raw, projected, test, protocol, method, seed, uncertainties[method]))
    raw_results = pd.DataFrame(rows)
    masks = pd.DataFrame(mask_rows)
    raw_results.to_csv(TABLE_DIR / "ceads_nonwaste_by_seed.csv", index=False, encoding="utf-8-sig")
    aggregate(raw_results, ["protocol", "method"]).to_csv(TABLE_DIR / "ceads_nonwaste_summary.csv", index=False, encoding="utf-8-sig")
    protocol_summary(raw_results).to_csv(TABLE_DIR / "ceads_nonwaste_protocol_summary.csv", index=False, encoding="utf-8-sig")
    masks.to_csv(PROTOCOL_DIR / "ceads_nonwaste_shared_masks.csv", index=False, encoding="utf-8-sig")
    return raw_results, masks


def run_ablation(data: base.PreparedData) -> pd.DataFrame:
    variants = [
        ("Full Ours-L1", "l1", True, True),
        ("w/o projection", "l1", False, True),
        ("w/o cross-fitting", "l1", True, False),
        ("SoftImpute + projection", "softimpute", True, True),
        ("Ours-L2 only", "l2", True, True),
    ]
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        test = random_mask(data, seed + 1600)
        train = data.observed_mask & ~test
        candidates = build_candidates(data, train, seed + 1700)
        full = dual_stack_predictions(data, train, seed + 1800, candidates, use_cross_fitting=True)
        leaked = dual_stack_predictions(data, train, seed + 1900, candidates, use_cross_fitting=False)
        for variant, head, use_projection, _ in variants:
            if head == "softimpute":
                raw = candidates["SoftImpute"]
                unc = generic_uncertainty(data, train, raw)
            elif head == "l2":
                raw, unc = full["Ours-L2"]
            elif variant == "w/o cross-fitting":
                raw, unc = leaked["Ours-L1"]
            else:
                raw, unc = full["Ours-L1"]
            pred = project_ceads(data, raw) if use_projection else raw
            row = metric_row(data, raw, pred, test, "random_20pct_ablation", variant, seed, unc)
            row["variant"] = variant
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "ceads_nonwaste_ablation_by_seed.csv", index=False, encoding="utf-8-sig")
    aggregate(out, ["variant"]).to_csv(TABLE_DIR / "ceads_nonwaste_ablation_summary.csv", index=False, encoding="utf-8-sig")
    return out


def acquisition_scores(data: base.PreparedData, train: np.ndarray, remaining: np.ndarray, uncertainty: np.ndarray) -> np.ndarray:
    feature_gap = 1.0 - train.mean(axis=0)
    high_year = data.city["national_carbon_total"].to_numpy(dtype=float)
    high_year = (high_year - np.nanmin(high_year)) / max(np.nanmax(high_year) - np.nanmin(high_year), EPS)
    constraint_weight = np.array([1.0 if feature_family(f) in {"carbon_fuel", "carbon_share", "carbon_total_share"} else 0.35 for f in data.features])
    entries = np.argwhere(remaining)
    return np.array(
        [
            0.55 * uncertainty[i, j] + 0.22 * feature_gap[j] + 0.15 * constraint_weight[j] + 0.08 * high_year[i]
            for i, j in entries
        ],
        dtype=float,
    )


def run_acquisition(data: base.PreparedData) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for seed in ACQUISITION_SEEDS:
        initial_test = random_mask(data, seed + 2600)
        for strategy in ["Ours safe", "Random"]:
            rng = np.random.default_rng(seed + (3100 if strategy == "Random" else 3200))
            train = data.observed_mask & ~initial_test
            remaining = initial_test.copy()
            for round_idx in range(4):
                candidates = build_candidates(data, train, seed + 3300 + round_idx)
                raw, unc = dual_stack_predictions(data, train, seed + 3400 + round_idx, candidates)["Ours-L1"]
                pred = project_ceads(data, raw)
                metric = base.evaluate(pred, data.model_values, remaining, unc)
                metric.update(closure_metrics(data, pred))
                metric.update(
                    {
                        "strategy": strategy,
                        "seed": seed,
                        "round": round_idx,
                        "cumulative_budget": int(round_idx * 20),
                        "remaining_cells": int(remaining.sum()),
                    }
                )
                rows.append(metric)
                if round_idx == 3 or remaining.sum() == 0:
                    continue
                entries = np.argwhere(remaining)
                if strategy == "Ours safe":
                    order = np.argsort(acquisition_scores(data, train, remaining, unc))[::-1]
                else:
                    order = rng.permutation(len(entries))
                chosen = entries[order[: min(20, len(entries))]]
                train[chosen[:, 0], chosen[:, 1]] = True
                remaining[chosen[:, 0], chosen[:, 1]] = False
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "ceads_nonwaste_acquisition_by_seed.csv", index=False, encoding="utf-8-sig")
    aggregate(out, ["strategy", "cumulative_budget"]).to_csv(TABLE_DIR / "ceads_nonwaste_acquisition_summary.csv", index=False, encoding="utf-8-sig")
    return out


def main() -> None:
    ensure_dirs()
    data, dictionary, dataset_summary = prepare_data()
    benchmark, masks = run_benchmark(data)
    ablation = run_ablation(data)
    acquisition = run_acquisition(data)
    metadata = {
        "experiment": "External Non-Waste Constrained Workbook Validation on Chinese Carbon Accounts",
        "rows": int(data.model_values.shape[0]),
        "features": int(data.model_values.shape[1]),
        "seeds": SEEDS,
        "acquisition_seeds": ACQUISITION_SEEDS,
        "protocols": sorted(benchmark["protocol"].unique().tolist()),
        "outputs": {
            "dataset_summary": str(TABLE_DIR / "ceads_nonwaste_dataset_summary.csv"),
            "protocol_summary": str(TABLE_DIR / "ceads_nonwaste_protocol_summary.csv"),
            "benchmark_by_seed": str(TABLE_DIR / "ceads_nonwaste_by_seed.csv"),
            "ablation_summary": str(TABLE_DIR / "ceads_nonwaste_ablation_summary.csv"),
            "acquisition_summary": str(TABLE_DIR / "ceads_nonwaste_acquisition_summary.csv"),
        },
    }
    (OUT_DIR / "ceads_nonwaste_validation_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(pd.read_csv(TABLE_DIR / "ceads_nonwaste_protocol_summary.csv").to_string(index=False))
    print(pd.read_csv(TABLE_DIR / "ceads_nonwaste_acquisition_summary.csv").to_string(index=False))


if __name__ == "__main__":
    main()
