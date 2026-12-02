"""Independent direct-cell metric and canonical city-identity verification.

This verifier never modifies the frozen runner or any prediction payload.
"""
from pathlib import Path
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
import city_runner as r
import numpy as np
import pandas as pd


def main(task):
    plan = r.check_plan(task)
    out, schema = r.BASE/task, r.common.load_schema()
    checks, identities = [], []
    continuous = np.array(["::" not in f and f not in schema.binary_features for f in schema.features])
    variants = list(r.VARIANT_DEFINITIONS) if task == "ablation" else ["full"]
    for stem, seed, mechanism, split in r.settings(task):
        masks = np.load(out/"protocol"/f"{stem}.npz")
        b = r.common.split_data(schema, masks["test_mask"])
        assert np.array_equal(masks["fixed_mask"], b.fixed_mask)
        for variant in variants:
            key = f"{stem}_{variant}"
            rec = json.loads((out/"records"/f"{key}.json").read_text(encoding="utf8"))
            z = np.load(out/"predictions"/f"{key}.npz")
            physical = pd.read_csv(r.ROOT/rec["workbook"], float_precision="round_trip")[schema.features].to_numpy(float)
            normalized = r.common.to_normalized(b, physical/b.transforms.percent_divisor.to_numpy()[None,:])
            assert np.array_equal(normalized, z["delivered"])
            metric_checks = {}
            for prefix, mask in [("", b.test_mask), ("continuous_", b.test_mask & continuous[None,:])]:
                errors = normalized[mask] - b.truth_norm[mask]
                mae = float(abs(errors).sum()/errors.size)
                rmse = float(np.sqrt(np.dot(errors,errors)/errors.size))
                for label, value in [(prefix+"nmae",mae),(prefix+"nrmse",rmse)]:
                    difference = abs(value-rec["metrics"][label])
                    assert difference < 1e-11, (key,label,difference)
                    metric_checks[label] = difference
            # Reconstruct fixed 0.5 fusion from separately saved actual branches.
            if variant == "full":
                expected = z["raw_l2"].copy()
                expected[:,continuous] = .5*z["projected_l2"][:,continuous] + .5*z["projected_mf"][:,continuous]
                assert np.array_equal(expected,z["raw"])
                expected_unc = z["uncertainty_l2"].copy()
                expected_unc[:,continuous] = (.5*z["uncertainty_l2"]+.5*z["uncertainty_mf"]+.5*abs(z["projected_l2"]-z["projected_mf"]))[:,continuous]
                expected_unc = np.maximum(expected_unc,1e-4)
                assert np.array_equal(expected_unc,z["uncertainty"])
            if task == "ablation" and variant == "full":
                canonical = r.ROOT/f"outputs/model_improvement_20261202/nrmse_v5/consensus/benchmark/splits/legacy_cells_{seed}/predictions/ours-l2-consensus.npz"
                prior = np.load(canonical)
                differences = {name:float(np.max(abs(z[name]-prior[name]))) for name in ("raw","delivered","uncertainty")}
                assert max(differences.values()) < 1e-11, differences
                identities.append({"seed":seed,"canonical_file":str(canonical.relative_to(r.ROOT)),
                                   "canonical_sha256":r.sha(canonical),"maximum_absolute_differences":differences})
            checks.append({"key":key,"metric_absolute_errors":metric_checks,
                           "serialized_predictions_exact":True,"fixed_fusion_reconstructed":variant=="full"})
    result={"status":"passed","independent_direct_metric_checks":len(checks),
            "source_hashes":plan["source_hashes"],"verifier_sha256":r.sha(__file__),
            "checks":checks,"canonical_full_consensus_identity":identities}
    r.dump(out/"validation/independent_artifact_verification.json",result)
    print(json.dumps({"status":"passed","task":task,"records":len(checks),"canonical_identities":len(identities)}),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
