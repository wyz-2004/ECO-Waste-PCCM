# Uniform GPU confirmation policy

All 25 TabImpute confirmation cases will use one fixed CUDA configuration on an NVIDIA RTX 3090. The frozen checkpoint, seeds, masks, bfloat16 precision, four permutation passes, 50-by-50 bounded contexts, point statistic, input contract and source-unit read-back scoring are unchanged. One GPU case runs at a time with the original 0.20 allocator fraction.

The final summary selects all 25 GPU outcomes by this prospective device rule, independently of accuracy. Two complete earlier CPU outcomes remain in the audit history and will be superseded by their GPU counterparts. The earlier resource OOM and operator abort also remain recorded. The plan therefore has 175 logical outcomes and, if all scheduled cases complete, 179 physical attempts, including 29 TabImpute attempts. No seed, target or unsuccessful attempt is silently removed, and no additional automatic retry is authorized.

Fair comparison retains the registered splits, masks, source units, fitting boundaries, method-specific input contracts and scoring rules. No new device inventory is added for the other configurations. The fixed synthetic GPU checkpoint checks precede these formal GPU predictions and use no formal evaluation data.

The accompanying JSON commits to the frozen scientific execution, GPU plan, user-approved scope, passed synthetic GPU review and local source registries by hash. This public update contains only these two generic policy documents. Private process-control sources, host identities, live resource measurements and internal diagnostics remain local.
