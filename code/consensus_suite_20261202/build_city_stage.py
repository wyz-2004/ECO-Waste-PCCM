"""Build staged manuscript tables only from independently verified reruns."""
from pathlib import Path
import os, sys, json, hashlib
ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tools/supplemental_pydeps"))
import pandas as pd

BASE = ROOT / "outputs/consensus_suite_20261202"
STAGE = BASE / "paper_stage"
LABELS = {
    "full": "Ours", "without_mf": "Without MissForest", "without_l2": "Without L2 (continuous)",
    "mix_then_project": "Average then project", "no_softimpute": "Without SoftImpute",
    "uniform_stack": "Uniform stack weights", "no_crossfit": "Internal resubstitution",
    "equal_scales": "Equal-scale projection", "no_joint_projection": "Without joint projection",
}
ORDER = list(LABELS)
METHODS = ["GAIN-style", "MIWAE-style", "VIME-style", "XGBoost-adapter", "LightGBM-adapter",
           "NGBoost-adapter", "DeepForest-style", "SAITS-style", "TabImpute (2025)", "Ours"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gate(task):
    paths = [BASE/task/"validation"/name for name in ("final_verification.json", "independent_artifact_verification.json")]
    for path in paths:
        assert json.loads(path.read_text(encoding="utf8"))["status"] == "passed", path
    return paths


def main():
    proof = gate("ablation") + gate("ranking")
    for folder in ("ems_tables", "ems_sections", "editorial"):
        (STAGE/folder).mkdir(parents=True, exist_ok=True)
    ab_source = BASE/"ablation/tables/summary.csv"
    rk_source = BASE/"ranking/tables/aggregate_ranking_all.csv"
    continuous_source = BASE/"ranking/tables/aggregate_ranking_continuous.csv"
    a = pd.read_csv(ab_source, float_precision="round_trip").set_index("variant")
    rk = pd.read_csv(rk_source, float_precision="round_trip").set_index("method")
    rc = pd.read_csv(continuous_source, float_precision="round_trip").set_index("method")
    assert set(a.index) == set(ORDER) and set(rk.index) == set(METHODS)
    rows = []
    displayed_a = {}
    for variant in ORDER:
        q = a.loc[variant]
        cells = []
        for metric in ("continuous_nmae", "continuous_nrmse", "nmae", "nrmse", "feasible_failures"):
            decimals = 1 if metric == "feasible_failures" else 3
            cells.append(f"${q[metric+'_mean']:.{decimals}f}\\pm{q[metric+'_std']:.{decimals}f}$")
        rows.append(LABELS[variant]+" & "+" & ".join(cells)+r" \\")
        displayed_a[variant] = cells
    table_a = r"""\begin{table*}[pos=tbp]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.08}
\caption{Component ablations of the final Consensus model over five shared city masks (mean $\pm$ SD).}
\label{tab:ablation}
\begin{tabular}{lrrrrr}
\toprule
 & \multicolumn{2}{c}{Continuous fields} & \multicolumn{2}{c}{All scored cells} & Feasible groups \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Variant & NMAE & NRMSE & NMAE & NRMSE & failing closure \\
\midrule
"""+"\n".join(rows)+r"""
\bottomrule
\end{tabular}
\par\vspace{3pt}
\begin{minipage}{.98\linewidth}\footnotesize All variants retain every visible observation. Without L2 changes only continuous fields to the MissForest branch; encoded fields retain the final model's L2 policy. Without SoftImpute removes both rank-20 experts and the separate rank-30 blend. Internal resubstitution exposes internal validation cells to fitting while continuing to exclude final-test cells. Equal scales and the no-joint-projection control apply at every projection stage. The latter retains independent bounds. Closure failures are counts, not percentages. Five-seed means differ from Table~\ref{tab:main}, which uses ten seeds.\end{minipage}
\end{table*}
"""
    rows = []
    displayed_r = {}
    for method in METHODS:
        q = rk.loc[method]
        cells = [f"{q.nmae*100:.2f}", f"{q.nrmse*100:.2f}", f"{q['rank']:.2f}"]
        rows.append(method+" & "+" & ".join(cells)+r" \\")
        displayed_r[method] = cells
    table_r = r"""\begin{table}[pos=tbp]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.08}
\caption{All-cell cross-mechanism comparison over six settings and five shared seeds per setting.}
\label{tab:positioning}
\begin{tabular}{lrrr}
\toprule
Method & NMAE $\times100$ & NRMSE $\times100$ & Mean rank \\
\midrule
"""+"\n".join(rows)+r"""
\bottomrule
\end{tabular}
\par\vspace{3pt}
\begin{minipage}{.98\linewidth}\footnotesize Every Ours prediction uses the final Consensus model. Errors score all held-out encoded cells, including binary and one-hot fields; Table~\ref{tab:main} instead scores continuous fields. All ten competitors enter every ranking. Ranks are computed separately for each metric in each seed-averaged setting, then averaged over twelve rankings; ties use average ranks. Unrounded ranks sum to 55. Adapters and style variants use the unchanged local configurations.\end{minipage}
\end{table}
"""
    (STAGE/"ems_tables/current_ablation.tex").write_text(table_a, encoding="utf8")
    (STAGE/"ems_tables/current_ranking.tex").write_text(table_r, encoding="utf8")
    section_a = r"""Nine component variants of the final Consensus model were evaluated on five identical city masks (Table~\ref{tab:ablation}). Ours achieved continuous-field NMAE 0.736 and NRMSE 2.628. Removing MissForest increased NRMSE to 2.679 while reducing NMAE to 0.731, showing the error trade-off addressed by the fixed two-branch ensemble. Using only the MissForest branch for continuous fields gave NMAE 0.763 and NRMSE 2.634. Removing all SoftImpute components increased NRMSE to 2.638, and using equal projection scales increased it to 2.661.

Uniform stack weights and internal resubstitution yielded slightly lower NRMSE means (2.627 and 2.626) than Ours on these five masks; the ablation therefore does not establish that every retained component improves point accuracy. Averaging before projection gave NRMSE 2.628, with an unrounded paired difference of 0.00030 relative to the project-then-average operator. Removing joint projection reduced NMAE to 0.706 and NRMSE to 2.615, but an average of 778.2 feasible groups failed closure, compared with zero for Ours. These controls distinguish point-error changes from the requirement to preserve observations and satisfy feasible accounting constraints. The fixed model was retained without selecting a new configuration from these test results.

\input{ems_tables/current_ablation}
"""
    section_r = r"""The stress comparison crossed MCAR, MAR and MNAR mechanisms with the original IS and OOS masks, giving six settings and five shared seeds per setting. OOS denotes a partial row-targeted masking stress test, not prediction on entirely unobserved future cities. Every Ours result was newly computed with the final Consensus model. The same nine independent comparators were retained on their identical masks; TabImpute participates in all thirty splits, whereas DiffPuter is evaluated in the separate city comparison.

Ours obtained all-cell NMAE $\times100$ of 118.65, NRMSE $\times100$ of 2168.48, and mean rank 2.42 (Table~\ref{tab:positioning}), the lowest aggregate values among the ten implementations. It had the lowest all-cell NRMSE in five of the six settings, but the lowest NMAE in only two. Continuous-only evaluation gave mean NMAE 2.179, NRMSE 33.803 and mean rank 2.33; Ours led three of the six setting-specific NRMSE comparisons, with weaker performance under MNAR--IS. Errors average the six setting means equally. Untruncated targets retain extreme source values, so root-squared aggregates are sensitive to those tails. Mean ranks are descriptive and do not establish statistical significance or universal superiority.

\input{ems_tables/current_ranking}
"""
    (STAGE/"ems_sections/current_ablation_results.tex").write_text(section_a, encoding="utf8")
    (STAGE/"ems_sections/current_ranking_results.tex").write_text(section_r, encoding="utf8")
    outputs = [STAGE/"ems_tables/current_ablation.tex", STAGE/"ems_tables/current_ranking.tex",
               STAGE/"ems_sections/current_ablation_results.tex", STAGE/"ems_sections/current_ranking_results.tex"]
    provenance = {"status": "passed", "ablation_rows": 9, "ranking_rows": 10,
                  "source_csv": {str(p.relative_to(ROOT)): sha(p) for p in (ab_source,rk_source,continuous_source)},
                  "verification_gates": {str(p.relative_to(ROOT)): sha(p) for p in proof},
                  "displayed_ablation_cells": displayed_a, "displayed_ranking_cells": displayed_r,
                  "outputs": {str(p.relative_to(ROOT)): sha(p) for p in outputs},
                  "script_sha256": sha(__file__), "active_manuscript_modified": False,
                  "claims": {"ablation_nseeds":5,"main_city_nseeds":10,
                             "full_continuous_nmae": float(a.loc['full','continuous_nmae_mean']),
                             "full_continuous_nrmse": float(a.loc['full','continuous_nrmse_mean']),
                             "full_ablation_not_every_component_optimum":True,
                             "ranking_all_nmae_x100":float(rk.loc['Ours','nmae']*100),
                             "ranking_all_nrmse_x100":float(rk.loc['Ours','nrmse']*100),
                             "ranking_all_rank":float(rk.loc['Ours','rank']),
                             "ranking_continuous_rank":float(rc.loc['Ours','rank']),
                             "no_new_significance_claim":True}}
    (STAGE/"editorial/city_tables_provenance.json").write_text(json.dumps(provenance,indent=2,ensure_ascii=False),encoding="utf8")
    print("STAGED 9 ablation rows and 10 ranking rows; active manuscript untouched",flush=True)


if __name__ == "__main__":
    main()
