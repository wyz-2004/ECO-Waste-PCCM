"""Independent hidden-target invariance and ablation artifact checks."""
from pathlib import Path
import copy, json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
import city_runner as r
import numpy as np
from threadpoolctl import threadpool_limits


def main():
    out = r.BASE / "ablation/validation"
    out.mkdir(parents=True, exist_ok=True)
    schema = r.common.load_schema()
    mask = r.common.base.make_random_mask(schema, .20, 11)
    original = r.common.split_data(schema, mask)
    changed = copy.copy(schema)
    changed.raw_values = schema.raw_values.copy()
    values = changed.raw_values.to_numpy(copy=True)
    values[mask] = values[mask]*1.113 + .123
    changed.raw_values.iloc[:, :] = values
    poisoned = r.common.split_data(changed, mask)
    assert np.array_equal(original.transforms.to_numpy(), poisoned.transforms.to_numpy())
    assert np.array_equal(original.data.model_values, poisoned.data.model_values, equal_nan=True)
    checks = []
    for variant in ("no_softimpute", "no_crossfit"):
        p, u, logs, trace = r.core.predict(original, 28, variant=variant)
        q, v, qlogs, qtrace = r.core.predict(poisoned, 28, variant=variant)
        assert np.array_equal(p, q) and np.array_equal(u, v)
        projection, _ = r.core.project(original, p, variant=variant)
        reprojection, _ = r.core.project(poisoned, q, variant=variant)
        assert np.array_equal(projection, reprojection)
        for event in trace["validation_events"]:
            assert not np.any(event["fit"] & mask) and not np.any(event["validation"] & mask)
            assert np.all(event["fit"][event["validation"]]) if variant == "no_crossfit" else not np.any(event["fit"] & event["validation"])
        r.assert_log_intervention(variant, logs)
        checks.append({"variant": variant, "outer_target_perturbation_cells": int(mask.sum()),
                       "raw_predictions_exact": True, "uncertainty_exact": True,
                       "projection_exact": True, "outer_test_fit_overlap": 0,
                       "validation_events": len(trace["validation_events"]),
                       "selected_alpha": next(x for x in logs if x.get("stage") == "selection_summary")["selected_alpha"],
                       "all_softimpute_calls_forbidden": variant == "no_softimpute"})
        print("PROBE " + variant + " hidden-target invariance passed", flush=True)
    r.dump(out / "independent_probe.json", {"status": "passed", "checks": checks,
                                             "source_hashes": r.sources(),
                                             "script_sha256": r.sha(__file__),
                                             "scores_accessed": False})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
