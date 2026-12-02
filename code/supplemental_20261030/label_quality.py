"""Evaluation-only range diagnostics; never repairs source values or models."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"outputs/supplemental_20261030"
sys.path.insert(0,str(HERE))
import common
import fields


def valid_source(bundle):
    valid=np.isfinite(bundle.truth_norm)
    for j,f in enumerate(bundle.data.features):
        if f in bundle.data.percent_features:
            valid[:,j] &= (bundle.physical[:,j]>=-common.TOL)&(bundle.physical[:,j]<=1+common.TOL)
        elif bool(bundle.transforms.log1p.iloc[j]):
            valid[:,j] &= bundle.physical[:,j]>=0
    return valid


def metric(p,y,mask):
    e=p[mask]-y[mask]
    return dict(nmae=float(np.mean(abs(e))),nrmse=float(np.sqrt(np.mean(e**2)))) if e.size else dict(nmae=np.nan,nrmse=np.nan)


def main():
    dest=OUT/"label_quality"
    dest.mkdir(exist_ok=True)
    schema=common.load_schema()
    cache={}
    strata,flags=[],[]
    for path in (OUT/"records").glob("*.json"):
        r=json.loads(path.read_text(encoding="utf-8"))
        key=(r["protocol"],r["seed"])
        if key not in cache:
            masks=np.load(OUT/"protocol"/f"{key[0]}_{key[1]}_masks.npz")
            bundle=common.split_data(schema,masks["test"],fit_mask=masks["train"])
            cache[key]=bundle
            valid=valid_source(bundle)
            for i,j in np.argwhere(bundle.observed_mask&~valid):
                flags.append(dict(protocol=key[0],seed=key[1],row=int(i),city_code=schema.city.iloc[i].city_code,
                                  feature=schema.features[j],source_value=bundle.original_values[i,j],
                                  interpreted_physical_value=bundle.physical[i,j],percent_divisor=bundle.transforms.percent_divisor.iloc[j],
                                  is_test=bool(bundle.test_mask[i,j]),reason="source_value_outside_configured_range;unit_ambiguity_requires_source_check"))
        bundle=cache[key]
        rawframe=pd.read_csv(ROOT/r["workbook"],float_precision="round_trip")
        physical=rawframe[schema.features].to_numpy(float)/bundle.transforms.percent_divisor.to_numpy()[None,:]
        pred=common.to_normalized(bundle,physical)
        valid=valid_source(bundle)
        mask=bundle.test_mask&valid
        for row in fields.evaluate_strata(bundle.truth_norm,pred,mask,schema.features,schema.binary_features,
                                          truth_physical=bundle.physical,pred_physical=physical):
            strata.append(dict(protocol=key[0],seed=key[1],method=r["method"],
                               excluded_test_cells=int((bundle.test_mask&~valid).sum()),
                               full_test_cells=int(bundle.test_mask.sum()),**row))
    pd.DataFrame(flags).to_csv(dest/"source_range_flags.csv",index=False)
    sf=pd.DataFrame(strata)
    sf.to_csv(dest/"valid_range_strata_by_seed.csv",index=False)
    fields.summarize_strata(sf).to_csv(dest/"valid_range_strata_summary.csv",index=False)
    audit=pd.read_csv(OUT/"audit/audit_by_seed.csv")
    result=[]
    for seed in common.SEEDS[:5]:
        folder=OUT/"audit"/f"seed_{seed}"
        if not folder.exists():
            folder=OUT/"audit"
        masks=np.load(folder/f"masks_seed{seed}.npz")
        b=common.split_data(schema,masks["audit"]|masks["reference"]|masks["calibration"],fit_mask=masks["train"])
        valid=valid_source(b)
        for protocol in ["same_candidate_queue","end_to_end_reveal_refit"]:
            group=audit[(audit.seed==seed)&(audit.protocol==protocol)&(audit.budget==60)]
            for row in group.itertuples():
                strategy=row.strategy
                stem=f"terminal_seed{seed}_{protocol}_{strategy if protocol=='end_to_end_reveal_refit' else 'random'}"
                saved=np.load(folder/f"{stem}.npz")
                # Static terminal file holds the common f0; reconstruct each
                # strategy's actual remaining mask from the saved reveal log.
                remaining=masks["audit"].copy()
                selected=pd.read_csv(OUT/"audit/selected_cells.csv")
                chosen=selected[(selected.seed==seed)&(selected.protocol==protocol)&(selected.strategy==strategy)]
                fj={f:j for j,f in enumerate(schema.features)}
                for cell in chosen.itertuples():
                    remaining[cell.row,fj[cell.feature]]=False
                pool=masks["audit"]&valid
                rem=remaining&valid
                reference=masks["reference"]&valid
                f0=saved["initial_prediction"]
                ft=saved["projected_prediction"]
                r00=metric(f0,b.truth_norm,pool)
                r0t=metric(f0,b.truth_norm,rem)
                rtt=metric(ft,b.truth_norm,rem)
                ref0=metric(f0,b.truth_norm,reference)
                reft=metric(ft,b.truth_norm,reference)
                record=dict(seed=seed,protocol=protocol,strategy=strategy,budget=60,
                            excluded_audit_cells=int((masks["audit"]&~valid).sum()),
                            excluded_reference_cells=int((masks["reference"]&~valid).sum()))
                for m in ["nmae","nrmse"]:
                    record.update({f"remaining_{m}":rtt[m],f"total_gain_{m}":r00[m]-rtt[m],
                                   f"pool_removal_{m}":r00[m]-r0t[m],f"same_remaining_refit_{m}":r0t[m]-rtt[m],
                                   f"reference_gain_{m}":ref0[m]-reft[m]})
                result.append(record)
    af=pd.DataFrame(result)
    af.to_csv(dest/"audit_valid_range_by_seed.csv",index=False)
    af.groupby(["protocol","strategy","budget"],as_index=False).mean(numeric_only=True).to_csv(dest/"audit_valid_range_summary.csv",index=False)
    (dest/"definition.txt").write_text(
        "Evaluation-only sensitivity: percentage/binary source physical truth outside[0,1] and log-selected source truth<0 are excluded from this table only. Full primary results are unchanged. Source values are not repaired. Exact excluded counts and reasons are saved. This identifies range/units ambiguity; it does not establish the correct replacement value.\n",encoding="utf-8")
    print(f"Source diagnostic flags={len(flags)}, sensitivity rows={len(sf)}, audit sensitivity rows={len(af)}")


if __name__=="__main__":
    main()
