"""Defra rerun: historical schema, fit-only transforms, fixed export, read-back scores.

Original sources and outputs are read-only. All controlled writes stay in E:/waste.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rerun_20261202/defra"
TMP = ROOT / "tmp/rerun_20261202/defra"
for key in ("TEMP", "TMP", "MPLCONFIGDIR", "JOBLIB_TEMP_FOLDER", "XDG_CACHE_HOME"):
    os.environ[key] = str(TMP)
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "tools/supplemental_pydeps"), str(ROOT / "code/supplemental_20261030"), str(ROOT / "code")]

import argparse
import copy
import hashlib
import importlib.metadata
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import common
import fields
import models
import run_defra_external_validation as original

SEEDS = common.SEEDS
PROTOCOLS = ["random_20pct", "latest_year_masked", "treatment_block", "composition_block", "strict_latest_year_holdout"]
CORE_METHODS = ["Median","KNN","MICE","MissForest","SoftImpute","SoftImpute-rank30","Ours-L1","Ours-L2"]
FOLD_SPLIT = common.split_data


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
    temp.replace(path)


def sources():
    paths = list(original.RAW_DIR.glob("*.csv"))
    paths += [Path(__file__), Path(original.__file__), Path(common.__file__), Path(models.__file__),
              ROOT / "code/ecowaste_core.py", ROOT / "code/run_experiment.py",
              ROOT / "code/run_topvenue_method_comparison.py"]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def prepare():
    """Freeze schema using years strictly before 2024/25; no transform fitting."""
    directory = OUT / "inputs"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "construction.json").exists():
        manifest = json.loads((directory / "construction.json").read_text(encoding="utf-8"))
        for rel, digest in manifest["raw_source_sha256"].items():
            if sha(ROOT / rel) != digest:
                raise RuntimeError(f"Raw input changed: {rel}")
        return load_schema()
    started = time.perf_counter()
    raw = original.read_raw()
    development = raw[raw.financial_year_start < 2024]
    direct, dictionary = original.make_direct_features(raw)
    old_rows = direct.index.get_level_values("financial_year") != "2024_2025"
    direct_keep = original.select_direct_columns(direct.loc[old_rows], max_columns=48)
    tonnage = raw[raw.QuestionNumber.isin(original.CHANNEL_MAP) & original.is_tonnage_record(raw)].copy()
    tonnage["channel"] = tonnage.QuestionNumber.map(original.CHANNEL_MAP)
    tonnage["material_clean"] = tonnage.MaterialGroup.map(lambda v: original.slug(v, 32))
    tonnage.loc[tonnage.MaterialGroup.isna() | tonnage.material_clean.eq("blank"), "material_clean"] = "other_materials"
    training_totals = tonnage[tonnage.financial_year_start < 2024].groupby("material_clean").data_numeric.sum().sort_values(ascending=False)
    materials = [m for m in training_totals.index if m != "other_materials"][:9]
    tonnage["material_bucket"] = np.where(tonnage.material_clean.isin(materials), tonnage.material_clean, "other_materials")
    keys = ["Authority", "financial_year"]
    channel = tonnage.groupby(keys + ["channel"]).data_numeric.sum(min_count=1).unstack("channel")
    material = tonnage.groupby(keys + ["material_bucket"]).data_numeric.sum(min_count=1).unstack("material_bucket")
    # These zeros define an extracted-record mix, not verified zero waste flows.
    channel = channel.reindex(columns=list(original.CHANNEL_MAP.values())).fillna(0.0)
    material = material.reindex(columns=materials + ["other_materials"]).fillna(0.0)
    channel_share = channel.div(channel.sum(axis=1).replace(0, np.nan), axis=0)
    material_share = material.div(material.sum(axis=1).replace(0, np.nan), axis=0)
    channel_share.columns = [f"waste_treatment_{c}_percent" for c in channel_share]
    material_share.columns = [f"composition_msw_{c}_percent" for c in material_share]
    channel.columns = [f"tonnage__channel_{c}" for c in channel]
    material.columns = [f"tonnage__material_{c}" for c in material]
    index = raw[keys].drop_duplicates().sort_values(keys).set_index(keys)
    wide = index.join(direct[direct_keep]).join(channel).join(channel_share).join(material).join(material_share)
    # Keep the entire configured composition, including possible constant parts.
    meta = wide.reset_index()[keys].copy()
    meta["financial_year_start"] = meta.financial_year.str[:4].astype(int)
    meta["authority_type"] = meta.Authority.map(original.authority_type)
    meta["city_code"] = [f"defra_{original.slug(a,38)}_{y}" for a,y in zip(meta.Authority,meta.financial_year)]
    meta["city_name"] = meta.Authority
    meta["country_name"] = "England"
    meta["region_id"] = meta.authority_type
    meta["income_id_2022"] = meta.financial_year
    wide = wide.reset_index(drop=True)
    direct_dict = dictionary[dictionary.feature.isin(direct_keep)].copy()
    extras = pd.DataFrame([{"feature":f,"kind":"rate" if f.endswith("_percent") else "tonnage",
                           "aggregation":"normalized_extracted_records" if f.endswith("_percent") else "sum_extracted_records"}
                          for f in wide if f not in direct_keep])
    pd.concat([direct_dict,extras],ignore_index=True).to_csv(directory / "feature_dictionary.csv",index=False)
    wide.to_csv(directory / "source_unit_workbook.csv.gz",index=False,float_format="%.17g",compression="gzip")
    meta.to_csv(directory / "authority_year_metadata.csv",index=False)
    manifest = dict(
        constructed_at_utc=datetime.now(timezone.utc).isoformat(), rows=len(wide), features=len(wide.columns),
        raw_long_records=len(raw), authorities=int(meta.Authority.nunique()), years=sorted(meta.financial_year.unique()),
        direct_features=direct_keep, material_vocabulary=materials+["other_materials"],
        schema_selection="Direct-column support/variance and top-nine material vocabulary use 2019/20--2023/24 only; frozen across all runs. Random-mask evaluation uses this retrospective development schema.",
        zero_convention="Absent extracted channel/material aggregates are zero only within the derived record-mix definition. Such zeros do not establish unreported physical flows as zero.",
        closure_semantics="composition = normalized material mix among extracted reported tonnage; treatment code group = normalized collection-channel mix, not disposal-treatment technology shares; overlapping source questions need domain interpretation",
        derived_feature_limitation="Amounts and normalized shares are related derived features. Cell masking evaluates completion of this redundant authority-year representation, not independent recovery of raw questionnaire responses.",
        latest_year="latest_year_masked draws 35% of 2024/25 observations, with the remaining same-year cells visible. strict_latest_year_holdout excludes all finite 2024/25 cells from fitting/preprocessing; repeated seeds index model randomness, not distinct test years.",
        raw_source_sha256={str(p.relative_to(ROOT)):sha(p) for p in original.RAW_DIR.glob("*.csv")},
        constructed_workbook_sha256=sha(directory / "source_unit_workbook.csv.gz"),
        metadata_sha256=sha(directory / "authority_year_metadata.csv"), elapsed_seconds=time.perf_counter()-started,
    )
    write_json(directory / "construction.json", manifest)
    print("PREPARED",json.dumps({k:manifest[k] for k in ["rows","features","authorities","years","elapsed_seconds"]}),flush=True)
    return load_schema()


def load_schema():
    folder = OUT / "inputs"
    wide = pd.read_csv(folder / "source_unit_workbook.csv.gz",float_precision="round_trip")
    meta = pd.read_csv(folder / "authority_year_metadata.csv")
    dictionary = pd.read_csv(folder / "feature_dictionary.csv")
    raw = wide.to_numpy(float)
    n,p = raw.shape
    percent = {f for f in wide if f.startswith(("composition_msw_","waste_treatment_","rate__"))}
    reliability=np.full((n,p),.55)
    return common.base.PreparedData(
        city=meta,codebook=dictionary,features=list(wide),percent_features=percent,binary_features=set(),
        raw_values=wide,model_values=raw.copy(),observed_mask=np.isfinite(raw),feature_mean=np.zeros(p),feature_scale=np.ones(p),
        static_reliability=reliability.copy(),reliability=reliability,
        evidence_features=np.zeros((n,p,len(common.base.EVIDENCE_FEATURE_NAMES))),
        evidence_feature_names=list(common.base.EVIDENCE_FEATURE_NAMES),
        evidence_calibration_weights=pd.DataFrame(),evidence_calibration_diagnostics=pd.DataFrame(),
        context=meta[["region_id","income_id_2022"]].copy())


def masks(schema, protocol, seed):
    if protocol == "random_20pct" or protocol == "ablation_random_20pct":
        return common.base.make_random_mask(schema,.20,seed + (2200 if protocol.startswith("ablation") else 0))
    if protocol == "strict_latest_year_holdout":
        return schema.observed_mask & schema.city.financial_year.eq("2024_2025").to_numpy()[:,None]
    if protocol == "latest_year_masked":
        rng=np.random.default_rng(seed+501)
        return schema.observed_mask & schema.city.financial_year.eq("2024_2025").to_numpy()[:,None] & (rng.random(schema.observed_mask.shape)<.35)
    family="treatment" if protocol=="treatment_block" else "composition"
    rng=np.random.default_rng(seed+(701 if family=="treatment" else 901))
    cols=np.array([f.startswith(("waste_treatment_","tonnage__channel_")) if family=="treatment"
                   else f.startswith(("composition_msw_","tonnage__material_")) for f in schema.features])
    return schema.observed_mask & (rng.random(len(schema.city))<.38)[:,None] & cols[None,:]


def metric_rows(bundle,pred,test):
    rows=fields.evaluate_strata(bundle.truth_norm,pred,test,bundle.data.features,set(),
                               truth_physical=bundle.physical,pred_physical=common.to_physical(bundle,pred))
    return rows


def run_one(schema, protocol, seed, method, version, variant=None):
    version=dict(version)
    if variant:
        variant_source=Path(__file__).with_name("ablation.py")
        version[str(variant_source.relative_to(ROOT))]=sha(variant_source)
    stem=f"{protocol}_{seed}_{method.lower().replace(' ','_').replace('/','_')}"
    path=OUT / "records" / f"{stem}.json"
    if path.exists():
        prior=json.loads(path.read_text(encoding="utf-8"))
        if prior.get("source_hashes")==version and prior.get("status")=="complete":
            print("SKIP",stem,flush=True);return prior
        raise RuntimeError(f"Stale record needs explicit separate output: {path}")
    start=time.perf_counter()
    test=masks(schema,protocol,seed)
    bundle=FOLD_SPLIT(schema,test)
    latest=schema.city.financial_year.eq("2024_2025").to_numpy()
    if protocol=="strict_latest_year_holdout" and bundle.fixed_mask[latest].any():
        raise AssertionError("test-year fit cells")
    directory=OUT / "protocol" / f"{protocol}_{seed}"
    directory.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(directory / "masks.npz",test=test,fit=bundle.fixed_mask)
    bundle.transforms.to_csv(directory / "preprocessing.csv",index=False,float_format="%.17g")
    fold_events=[]
    def traced_split(s,t,fit_mask=None):
        b=FOLD_SPLIT(s,t,fit_mask=fit_mask)
        i=len(fold_events)
        folder=OUT / "nested_splits" / stem
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/f"fold_{i}.npz",fit=b.fixed_mask,test=b.test_mask)
        b.transforms.to_csv(folder/f"fold_{i}_preprocessing.csv",index=False,float_format="%.17g")
        overlap=int((b.fixed_mask & b.test_mask).sum())
        latest_fit=int(b.fixed_mask[latest].sum())
        if overlap or (protocol=="strict_latest_year_holdout" and latest_fit): raise AssertionError("nested isolation")
        fold_events.append(dict(fold=i,fit_cells=int(b.fixed_mask.sum()),test_overlap=overlap,
                                latest_year_fit_cells=latest_fit,fit_sha256=array_sha(b.fixed_mask),
                                model_input_sha256=array_sha(b.data.model_values),path=str(folder.relative_to(OUT))))
        return b
    common.split_data=traced_split
    try:
        if variant:
            import ablation
            raw,unc,logs,events=ablation.predict_variant(bundle,variant,seed+17)
            projected,_=ablation.project_variant(bundle,raw,variant)
            event_path=OUT/"protocol"/f"{stem}_internal_splits.npz"
            event_meta=ablation.save_events(event_path,events)
            logs.extend([dict(stage="ablation_split_event",**e) for e in event_meta])
        else:
            raw,unc,logs=models.predict(bundle,method,seed+17)
            projected,_=common.fixed_projection(bundle,raw)
    finally:
        common.split_data=FOLD_SPLIT
    workbook=OUT / "workbooks" / f"{stem}.csv.gz"
    common.export_frame(bundle,projected).to_csv(workbook,index=False,float_format="%.17g",compression="gzip")
    delivered=pd.read_csv(workbook,float_precision="round_trip")
    original_values=delivered[schema.features].to_numpy(float)
    physical=original_values/bundle.transforms.percent_divisor.to_numpy()[None,:]
    pred=common.to_normalized(bundle,physical)
    diag=common.audit_export(bundle,delivered)
    diag.to_csv(OUT/"diagnostics"/f"{stem}.csv",index=False)
    fixed_change=float(np.max(np.abs(original_values[bundle.fixed_mask]-bundle.original_values[bundle.fixed_mask])))
    feasible=diag[diag.feasible]
    failures=int(((diag.status!="pass") & diag.feasible).sum())
    if fixed_change or not np.isfinite(pred).all() or (failures and variant!="no_projection"):
        raise AssertionError(f"delivery failure {stem}: fixed={fixed_change}, groups={failures}")
    err=pred[test]-bundle.truth_norm[test]
    scores=dict(mae_norm=float(np.mean(abs(err))),rmse_norm=float(np.sqrt(np.mean(err**2))),
                n_cells=int(test.sum()),fixed_cells=int(bundle.fixed_mask.sum()),
                max_fixed_change=fixed_change,feasible_groups=len(feasible),infeasible_groups=int((~diag.feasible).sum()),
                feasible_failures=failures,max_feasible_closure_error=float(feasible.closure_error.max()),
                all_group_mean_closure_error=float(diag.closure_error.mean()))
    np.savez_compressed(OUT/"predictions"/f"{stem}.npz",raw=raw,delivered=pred,uncertainty=unc)
    result=dict(status="complete",protocol=protocol,seed=seed,method=method,variant=variant,
                source_hashes=version,workbook=str(workbook.relative_to(OUT)),workbook_sha256=sha(workbook),
                metrics=scores,strata=metric_rows(bundle,pred,test),selection=logs,nested_splits=fold_events,
                mask_sha256=array_sha(test),preprocessing=str(directory.relative_to(OUT)),
                internal_split_file=str(event_path.relative_to(OUT)) if variant else None,
                elapsed_seconds=time.perf_counter()-start,completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(path,result)
    write_json(OUT/"progress.json",dict(last_completed=stem,last_seconds=result["elapsed_seconds"],
                                      completed_records=len(list((OUT/"records").glob("*.json"))),updated_at_utc=result["completed_at_utc"]))
    print(f"DONE {stem} {result['elapsed_seconds']:.2f}s NMAE={scores['mae_norm']:.8f} NRMSE={scores['rmse_norm']:.8f}",flush=True)
    return result


def summarize():
    records=[json.loads(p.read_text(encoding="utf-8")) for p in (OUT/"records").glob("*.json")]
    main=[];strata=[]
    for r in records:
        if r.get("status")!="complete": continue
        k={f:r[f] for f in ["protocol","seed","method"]}
        main.append({**k,**r["metrics"],"elapsed_seconds":r["elapsed_seconds"]})
        strata.extend([{**k,**s} for s in r["strata"]])
    for name,rows in [("main",main),("strata",strata)]:
        df=pd.DataFrame(rows)
        if df.empty: continue
        df.to_csv(OUT/"tables"/f"{name}_by_seed.csv",index=False)
        keys=["protocol","method"]+(["stratum"] if name=="strata" else [])
        fields.summarize_strata(df,keys).to_csv(OUT/"tables"/f"{name}_summary.csv",index=False)
    if not main:return
    df=pd.DataFrame(main);paired=[];rng=np.random.default_rng(20261202)
    for protocol,sub in df.groupby("protocol"):
        for ours in ["Ours-L1","Ours-L2","Full Ours-L1"]:
            a=sub[sub.method==ours].set_index("seed")
            for method in sub.method.unique():
                if method==ours:continue
                b=sub[sub.method==method].set_index("seed")
                for metric in ["mae_norm","rmse_norm"]:
                    if a.empty or b.empty:continue
                    z=pd.concat([a[metric].rename("a"),b[metric].rename("b")],axis=1).dropna()
                    d=(z.a-z.b).to_numpy()
                    boot=rng.choice(d,(5000,len(d)),replace=True).mean(axis=1)
                    paired.append(dict(protocol=protocol,ours=ours,baseline=method,metric=metric,seeds=len(d),
                                       mean_difference=float(d.mean()),ci95_low=float(np.quantile(boot,.025)),
                                       ci95_high=float(np.quantile(boot,.975)),wins=int((d<0).sum()),losses=int((d>0).sum()),ties=int((d==0).sum()),
                                       bootstrap_unit="shared seed on same authority-year workbook; latest-year test rows identical, seeds index model randomness; descriptive, no multiplicity-adjusted claim"))
    pd.DataFrame(paired).to_csv(OUT/"tables/paired_differences.csv",index=False)


def verify():
    """Independent saved-CSV scorer; recompute transforms from saved raw fit cells."""
    schema=load_schema();original_values=schema.raw_values.to_numpy(float)
    verified=[];max_metric_delta=0.;max_fixed_delta=0.;max_closure=0.;nested_count=0
    for file in sorted((OUT/"records").glob("*.json")):
        r=json.loads(file.read_text(encoding="utf-8"))
        split=np.load(OUT/r["preprocessing"]/"masks.npz")
        fit=split["fit"];test=split["test"]
        if np.any(fit&test) or not np.array_equal(test,masks(schema,r["protocol"],r["seed"])):raise AssertionError("split mismatch")
        if r["protocol"]=="strict_latest_year_holdout" and fit[schema.city.financial_year.eq("2024_2025").to_numpy()].any():raise AssertionError("year leakage")
        transforms=pd.read_csv(OUT/r["preprocessing"]/"preprocessing.csv",float_precision="round_trip")
        truth=original_values.copy();divisors=[]
        for j,f in enumerate(schema.features):
            v=original_values[fit[:,j],j]
            divisor=100. if f in schema.percent_features and len(v) and np.quantile(v,.95)>1.5 else 1.
            log=bool(f not in schema.percent_features and len(v) and v.min()>=0 and np.quantile(v,.95)>1000)
            with np.errstate(invalid="ignore",divide="ignore"):
                x=np.log1p(original_values[:,j]) if log else original_values[:,j]/divisor
            visible=x[fit[:,j]];visible=visible[np.isfinite(visible)]
            centre=float(np.median(visible)) if len(visible) else 0.
            scale=float(np.quantile(visible,.75)-np.quantile(visible,.25)) if len(visible) else 1.
            if not np.isfinite(scale) or scale<=1e-9:scale=float(np.std(visible)) if len(visible) else 1.
            if not np.isfinite(scale) or scale<=1e-9:scale=1.
            t=transforms.iloc[j]
            if not np.allclose([divisor,centre,scale],[t.percent_divisor,t.centre,t.scale],rtol=0,atol=1e-13) or bool(t.log1p)!=log:raise AssertionError("transform mismatch")
            truth[:,j]=(x-centre)/scale;divisors.append(divisor)
        path=OUT/r["workbook"]
        if sha(path)!=r["workbook_sha256"]:raise AssertionError("saved workbook hash")
        values=pd.read_csv(path,float_precision="round_trip")[schema.features].to_numpy(float)
        delta=float(np.max(abs(values[fit]-original_values[fit])))
        if delta!=0 or not np.isfinite(values).all():raise AssertionError("fixed/nonfinite export")
        physical=values/np.array(divisors)[None,:];pred=physical.copy()
        for j,t in transforms.iterrows():
            if t.log1p: pred[:,j]=np.log1p(values[:,j])
            pred[:,j]=(pred[:,j]-t.centre)/t.scale
        e=pred[test]-truth[test]
        for metric,value in [("mae_norm",float(np.mean(abs(e)))),("rmse_norm",float(np.sqrt(np.mean(e**2))))]:
            gap=abs(value-r["metrics"][metric]);max_metric_delta=max(max_metric_delta,gap)
            if gap>1e-10:raise AssertionError(f"saved metric mismatch {file}: {metric}")
        for name,js in common.closure_groups(schema.features).items():
            for i in range(len(values)):
                fixed=fit[i,js];fv=(original_values[i,js]/np.array(divisors)[js])[fixed]
                residual=1-fv.sum();free=int((~fixed).sum())
                feasible=np.isfinite(fv).all() and np.all(fv>=-1e-10) and np.all(fv<=1+1e-10) and residual>=-1e-10 and residual<=free+1e-10
                if feasible:
                    closure=abs(physical[i,js].sum()-1);max_closure=max(max_closure,float(closure))
                    if closure>1e-10 and r.get("variant")!="no_projection":raise AssertionError("closure mismatch")
        for event in r["nested_splits"]:
            nested=np.load(OUT/event["path"]/f"fold_{event['fold']}.npz")
            if (nested["fit"]&test).any() or array_sha(nested["fit"])!=event["fit_sha256"]:raise AssertionError("nested split mismatch")
            nested_count+=1
        if r.get("internal_split_file"):
            internal=np.load(OUT/r["internal_split_file"])
            for key in internal.files:
                if key.endswith("_fit") and (internal[key]&test).any():raise AssertionError("ablation final-test overlap")
        verified.append(dict(record=file.name,workbook_sha256=r["workbook_sha256"],test_cells=int(test.sum()),max_fixed_change=delta))
        max_fixed_delta=max(max_fixed_delta,delta)
    result=dict(status="passed",verified_records=len(verified),nested_folds_checked=nested_count,
                max_metric_absolute_delta=max_metric_delta,max_fixed_source_unit_change=max_fixed_delta,
                max_closure_error_including_no_projection_ablation=max_closure,
                raw_source_hashes_unchanged=all(sha(ROOT/p)==h for p,h in json.loads((OUT/"inputs/construction.json").read_text(encoding="utf-8"))["raw_source_sha256"].items()),
                scope="independent source-unit CSV read-back, raw-fit transform recomputation, mask roles, fixed observations, closure and saved numeric metrics; no inference about physical completeness of derived source groups",
                verified_at_utc=datetime.now(timezone.utc).isoformat(),records=verified)
    write_json(OUT/"validation/readback_verification.json",result)
    print("VERIFIED",len(verified),"records",nested_count,"nested folds",flush=True)


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument("--protocols",nargs="+",choices=PROTOCOLS,default=PROTOCOLS)
    parser.add_argument("--seed-count",type=int,default=10)
    parser.add_argument("--methods",nargs="+",default=models.METHODS)
    parser.add_argument("--strict-methods",nargs="+",default=CORE_METHODS)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--summarize-only",action="store_true")
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--ablation",action="store_true")
    parser.add_argument("--only-ablation",action="store_true")
    args=parser.parse_args()
    OUT=args.out.resolve()
    if not OUT.is_relative_to(ROOT/"outputs/rerun_20261202/defra"):
        raise ValueError("Defra outputs must stay within the named new output directory")
    for folder in [TMP,OUT,*[OUT/p for p in ["records","workbooks","predictions","diagnostics","protocol","tables","validation","nested_splits"]]]:
        folder.mkdir(parents=True,exist_ok=True)
    if args.summarize_only:summarize();return
    if args.verify_only:verify();return
    schema=prepare()
    if args.prepare_only:return
    version=sources()
    write_json(OUT/"protocol/source_hashes.json",version)
    write_json(OUT/"protocol/run_plan.json",dict(methods=args.methods,protocols=args.protocols,seed_count=args.seed_count,
                                               structured_seed_count=min(args.seed_count,5),strict_methods=args.strict_methods,thread_count=1,truth_clipping=False,
                                               model_implementation="supplemental_20261030/models.py",ablation=args.ablation or args.only_ablation))
    if not args.only_ablation:
        for protocol in args.protocols:
            for seed in SEEDS[:args.seed_count if protocol=="random_20pct" else min(args.seed_count,5)]:
                for method in args.strict_methods if protocol=="strict_latest_year_holdout" else args.methods:
                    run_one(schema,protocol,seed,method,version)
                summarize()
    if args.ablation or args.only_ablation:
        for seed in SEEDS[:min(args.seed_count,5)]:
            for method,variant in [("Full Ours-L1","ours_l1"),("SoftImpute + projection",None),("Ours-L2 only","ours_l2"),
                                   ("Unweighted projection","unweighted_projection"),("w/o cross-fitting","no_crossfit"),("w/o joint closure projection","no_projection")]:
                run_one(schema,"ablation_random_20pct",seed,"SoftImpute" if variant is None else method,version,variant)
            summarize()
    summarize();verify()


if __name__=="__main__":
    main()
