"""Complete the original observed workbook; never score unknown real values."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE))
import numpy as np
import pandas as pd
import common
import models


def main():
    out = ROOT / "outputs" / "supplemental_20261030" / "final_workbooks"
    out.mkdir(parents=True,exist_ok=True)
    schema = common.load_schema()
    b = common.split_data(schema,np.zeros_like(schema.observed_mask))
    b.transforms.to_csv(out / "preprocessing.csv",index=False)
    summaries = []
    for method in ["Ours-L1","Ours-L2"]:
        raw, unc, logs = models.predict(b,method,20261030)
        p,_ = common.fixed_projection(b,raw)
        path = out / f"{method}_completed_workbook.csv"
        common.export_frame(b,p).to_csv(path,index=False,encoding="utf-8-sig",float_format="%.17g")
        delivered = pd.read_csv(path,float_precision="round_trip")
        diag = common.audit_export(b,path)
        physical = delivered[schema.features].to_numpy(float)/b.transforms.percent_divisor.to_numpy()[None,:]
        delivered_norm = common.to_normalized(b,physical)
        flags = common.cell_flags(b,delivered_norm,diagnostics=diag)
        flags.to_csv(out/f"{method}_cell_flags.csv.gz",index=False,compression="gzip")
        diag.to_csv(out/f"{method}_closure_checks.csv",index=False)
        original = delivered[schema.features].to_numpy(float)
        delta = float(np.max(abs(original[b.fixed_mask]-b.original_values[b.fixed_mask])))
        good = diag[diag.feasible]
        assert delta==0 and (good.status=="pass").all() and np.isfinite(delivered_norm).all()
        np.savez_compressed(out/f"{method}_candidate_details.npz",raw=raw,delivered=delivered_norm,uncertainty=unc)
        (out/f"{method}_selection_logs.json").write_text(json.dumps(logs,indent=2),encoding="utf-8")
        summaries.append(dict(method=method,rows=len(original),features=len(schema.features),
                              original_observed_cells=int(b.fixed_mask.sum()),imputed_cells=int((~b.fixed_mask).sum()),
                              feasible_groups=int(diag.feasible.sum()),infeasible_groups=int((~diag.feasible).sum()),
                              max_feasible_closure_error=float(good.closure_error.max()),
                              feasible_failed_groups=int((good.status!="pass").sum()),
                              max_original_observation_change=delta,
                              review_cells=int((flags.status=="review").sum()),
                              accuracy="not measurable on genuinely unobserved real cells"))
    (out/"export_verification.json").write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summaries,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
