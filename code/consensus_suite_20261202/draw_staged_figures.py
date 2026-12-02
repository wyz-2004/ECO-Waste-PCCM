"""Retain the established plot grammar with verified final-Consensus evidence.

Python-only vector drawing and export; all working files remain in the project.
"""
from pathlib import Path
import os, sys, json, hashlib
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"outputs/consensus_suite_20261202"
STAGE = BASE/"paper_stage"
TMP = ROOT/"tmp/consensus_suite_20261202/figures"
TMP.mkdir(parents=True, exist_ok=True)
for key in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "JOBLIB_TEMP_FOLDER"):
    os.environ[key] = str(TMP)
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT/"tools/ems_figure_pydeps"),str(ROOT/"tools/supplemental_pydeps")]
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator
from pypdf import PdfReader
from PIL import Image

for name in ("arial.ttf","arialbd.ttf"):
    path = Path("C:/Windows/Fonts")/name
    if path.exists():
        font_manager.fontManager.addfont(str(path))
mpl.rcParams.update({"font.family":"Arial","font.size":8,"axes.labelsize":8,
    "axes.titlesize":8,"xtick.labelsize":8,"ytick.labelsize":8,
    "pdf.fonttype":42,"svg.fonttype":"none","figure.facecolor":"white",
    "savefig.facecolor":"white","axes.linewidth":.8,"xtick.major.width":.7,
    "ytick.major.width":.7,"xtick.major.size":2.8,"ytick.major.size":2.8})

SEEDS = [11,23,37,53,71]
BUDGETS = [0,20,40,60]
CONTRACT = {
    "backend":"Python/matplotlib, existing project workflow",
    "archetype":"quantitative grid",
    "figure2":{
        "conclusion":"All eight component interventions change Defra NMAE relative to the same fixed Consensus predictor on matched masks.",
        "evidence_chain":"One red horizontal-bar panel; all eight paired intervention effects retained, including negative changes.",
        "size_mm":[84.1375,70],"font":"Arial, 8 pt",
        "statistics":"Five matched seeds; variant-minus-Ours NMAE multiplied by 100. Bars show means. Sample SD and all five seed differences retained in source CSV; no significance markers.",
        "review_risks":"A negative change is lower point error; no-joint-projection closure failures preclude a delivered-feasibility advantage. No controls are selected or removed after scoring."},
    "figure3":{
        "conclusion":"The seven audit strategies have different remaining-pool error trajectories under final-Consensus evaluation; empirical Full/no-evidence equality may justify one shared display row.",
        "evidence_chain":"Separate NMAE and NRMSE matrices show all four budgets; budget-zero and intermediate states add information beyond the endpoint table.",
        "size_mm":[174,78],"font":"Arial, 8 pt",
        "statistics":"Five-seed means in cells; sample SD and all seed values retained. No significance markers. Independent linear color scales cover all actual means.",
        "review_risks":"Full/no-evidence merged only after independently verified exact metric/trajectory equality. Matched IPR is an independent SoftImpute control; remaining-pool errors are distinct from continuous city benchmark errors."},
    "exports":["editable vector PDF","editable-text SVG","600 dpi LZW TIFF","300 dpi PNG","source CSV","QA JSON"],
    "active_manuscript_modified":False,
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf8")


def start():
    for folder in ("ems_assets","editorial"):
        (STAGE/folder).mkdir(parents=True,exist_ok=True)
    dump(STAGE/"editorial/unified_figures_contract.json", CONTRACT)
    assert font_manager.findfont("Arial",fallback_to_default=False)


def require_passed(path):
    result = json.loads(path.read_text(encoding="utf8"))
    assert result["status"] == "passed", path
    return result


def export(fig, stem, sources, extra):
    # Export the physical canvas without tight crops that rescale type or panels.
    for ax in fig.axes:
        for axis in (ax.xaxis,ax.yaxis):
            low,high=sorted(axis.get_view_interval())
            axis.set_ticks([x for x in axis.get_ticklocs() if low<=x<=high])
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    outside=[]
    for item in fig.findobj(mpl.text.Text):
        if not item.get_visible() or not item.get_text():
            continue
        box=item.get_window_extent(renderer)
        if box.width and box.height and (box.x0<-.5 or box.y0<-.5 or box.x1>fig.bbox.width+.5 or box.y1>fig.bbox.height+.5):
            outside.append(item.get_text())
    assert not outside, (stem,"text outside physical canvas",outside)
    path=STAGE/"ems_assets"/stem
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".svg"))
    fig.savefig(path.with_suffix(".png"),dpi=300)
    fig.savefig(path.with_suffix(".tiff"),dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    pdf=PdfReader(path.with_suffix(".pdf")).pages[0]
    assert len(pdf.images)==0, "Vector PDF unexpectedly contains rasterized panels"
    svg=path.with_suffix(".svg").read_text(encoding="utf8")
    assert "<text" in svg and "Arial" in svg
    with Image.open(path.with_suffix(".tiff")) as im:
        assert all(abs(v-600)<.1 for v in im.info["dpi"])
        assert im.info["compression"]=="tiff_lzw"
        raster_size=list(im.size)
    qa={"status":"passed","script_sha256":sha(__file__),"script":str(Path(__file__).relative_to(ROOT)),
        "width_mm":fig.get_figwidth()*25.4,"height_mm":fig.get_figheight()*25.4,
        "media_box_points":[float(pdf.mediabox.width),float(pdf.mediabox.height)],
        "raster_images_in_pdf":0,"editable_svg_text":True,"font_family":"Arial","body_font_pt":8,
        "tiff_dpi":600,"tiff_size_px":raster_size,"tiff_compression":"LZW",
        "source_hashes":{str(p.relative_to(ROOT)):sha(p) for p in sources},
        "output_hashes":{ext:sha(path.with_suffix("."+ext)) for ext in ("pdf","svg","png","tiff")},
        "contract_sha256":sha(STAGE/"editorial/unified_figures_contract.json"),
        "text_outside_canvas":outside,"visual_review":"pending","active_assets_modified":False,**extra}
    dump(STAGE/"editorial"/f"{stem}_qa.json",qa)
    plt.close(fig)
    print("EXPORTED "+stem,flush=True)


def external_ablation():
    out=BASE/"defra_ablation"
    gates=[out/"verification/independent_rescore.json",out/"verification/independent_algorithm_audit.json"]
    for path in gates:
        require_passed(path)
    source=out/"tables/by_seed.csv"
    data=pd.read_csv(source,float_precision="round_trip")
    assert len(data)==45 and set(data.seed)==set(SEEDS)
    assert set(data.variant)=={"full","without_mf","without_l2","mix_then_project","no_softimpute","uniform_stack","no_crossfit","equal_scales","no_joint_projection"}
    control=data[data.variant=="full"].set_index("seed").sort_index()
    assert control.index.tolist()==SEEDS
    methods=[("without_mf","Without MissForest"),("without_l2","Without L2 (cont.)"),
             ("mix_then_project","Average then project"),("no_softimpute","Without SoftImpute"),
             ("uniform_stack","Uniform weights"),("no_crossfit","No cross-fitting"),
             ("equal_scales","Equal-scale proj."),("no_joint_projection","Without projection")]
    rows,raw=[],[]
    for variant,label in methods:
        q=data[data.variant==variant].set_index("seed").sort_index()
        assert q.index.tolist()==SEEDS
        delta=100*(q.mae_norm-control.mae_norm).to_numpy(float)
        assert np.isfinite(delta).all()
        rows.append({"variant":variant,"label":label,"metric":"paired_nmae_change_x100",
                     "n":5,"mean":float(delta.mean()),"sd":float(delta.std(ddof=1)),
                     "values":json.dumps(delta.tolist()),"seeds":json.dumps(SEEDS),
                     "source_sha256":sha(source)})
        raw.extend({"variant":variant,"seed":seed,"variant_nmae":float(q.loc[seed,"mae_norm"]),
                    "ours_nmae":float(control.loc[seed,"mae_norm"]),"paired_change_x100":float(value),
                    "variant_feasible_failures":int(q.loc[seed,"feasible_failures"]),
                    "ours_feasible_failures":int(control.loc[seed,"feasible_failures"])}
                   for seed,value in zip(SEEDS,delta))
    csv=STAGE/"editorial/unified_external_ablation_source.csv"
    byseed=STAGE/"editorial/unified_external_ablation_by_seed.csv"
    pd.DataFrame(rows).to_csv(csv,index=False,float_format="%.17g")
    pd.DataFrame(raw).to_csv(byseed,index=False,float_format="%.17g")
    fig=plt.figure(figsize=(84.1375/25.4,70/25.4))
    ax=fig.add_axes([.43,.17,.54,.72])
    values=np.asarray([q["mean"] for q in rows]);y=np.arange(8)
    ax.barh(y,values,height=.58,color="#e6585b",zorder=3)
    ax.set_yticks(y,[q["label"] for q in rows]);ax.invert_yaxis()
    ax.grid(axis="x",color="#dddddd",linewidth=.4);ax.set_axisbelow(True)
    ax.axvline(0,color="#555555",lw=.6)
    ax.set_title("External component ablation",loc="left",fontweight="bold",pad=5)
    ax.set_xlabel("NMAE change vs Ours (×100)",labelpad=4)
    low=min(0.,float(values.min()));high=max(0.,float(values.max()));span=max(high-low,.01)
    ax.set_xlim(low-.04*span if low<0 else 0.,high+.06*span)
    small_effect_annotations={}
    for index,value in enumerate(values):
        if abs(value)<.1:
            # These genuine near-zero bars are subpixel at publication size.
            # State their values without altering the common linear scale.
            label=f"{value:+.3f}"
            item=ax.text(.02*span,index,label,ha="left",va="center",fontsize=8,color="#333333")
            item.set_gid(f"small_effect_{index}")
            small_effect_annotations[str(index)]=label
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=5);ax.tick_params(axis="x",length=0,pad=4)
    export(fig,"unified_external_ablation",[source,csv,byseed,*gates],{
        "source_rows":8,"n_seeds":5,"displayed_variants":[x[0] for x in methods],
        "displayed_values":values.tolist(),"axis_limits":list(ax.get_xlim()),
        "small_effect_annotations":small_effect_annotations,
        "statistics":"Means of paired variant-minus-Ours NMAE changes multiplied by100; SD and all matched seed values supplied; no error bars/significance markers.",
        "all_component_interventions_retained":True,"control_model":"final fixed Consensus",
        "style":"Established red horizontal bars, light vertical grid, black left/bottom axes; Arial 8pt.",
        "caption":"External component ablations on five matched Defra masks. Bars show mean paired NMAE changes from Ours, multiplied by 100; negative values indicate lower point error. All eight interventions are retained. The source data include sample SD and per-seed differences; the no-projection intervention is an infeasible-accounting control."})


def nice_limits(values):
    low,high=float(np.min(values)),float(np.max(values))
    span=max(high-low,abs(high)*1e-6,1e-8)
    step=10**np.floor(np.log10(span))/10
    lo=np.floor(low/step)*step
    hi=np.ceil(high/step)*step
    if lo==hi:
        lo-=step;hi+=step
    assert lo<=low and hi>=high
    return float(lo),float(hi)


def audit_matrix():
    out=BASE/"audit"
    gate=out/"independent_verification.json"
    proof=require_passed(gate)
    assert proof["metric_rows_prediction_recomputed"]==260
    assert proof["nonterminal_refit_rows_without_saved_predictions"]==0
    summary_path=out/"publication/audit_publication_summary.json"
    summary=json.loads(summary_path.read_text(encoding="utf8"))
    assert summary["all_metric_states_verified"]==260
    raw_source=out/"audit_by_seed.csv"
    data=pd.read_csv(raw_source,float_precision="round_trip")
    data=data[data.protocol=="end_to_end_reveal_refit"]
    strategies=["full","no-evidence","uncertainty-only","P-delta","constraint-only","matched-IPR","random"]
    label={"full":"Ours","no-evidence":"No evidence","uncertainty-only":"Uncertainty",
           "P-delta":"P-delta","constraint-only":"Constraint only","matched-IPR":"Matched IPR","random":"Random"}
    equivalence_path=out/"independent_queue_equivalence.csv"
    equivalence=pd.read_csv(equivalence_path)
    exact=bool(summary["Full_no_evidence_empirically_equal"] and equivalence.actual_trajectory_equal.all())
    sources=[gate,summary_path,raw_source,equivalence_path]
    records,series=[],{}
    for panel,metric in (("a","remaining_nmae"),("b","remaining_nrmse")):
        mean_path=out/"publication"/f"figure3_{metric}_mean.csv"
        std_path=out/"publication"/f"figure3_{metric}_std.csv"
        assert sha(mean_path)==summary["publication_source_sha256"][mean_path.name]
        assert sha(std_path)==summary["publication_source_sha256"][std_path.name]
        means=pd.read_csv(mean_path,index_col=0,float_precision="round_trip")
        sds=pd.read_csv(std_path,index_col=0,float_precision="round_trip")
        sources.extend([mean_path,std_path])
        assert list(means.columns)==[str(x) for x in BUDGETS]
        for strategy in strategies:
            row=[]
            for budget in BUDGETS:
                q=data[(data.strategy==strategy)&(data.budget==budget)].set_index("seed").sort_index()
                assert q.index.tolist()==SEEDS
                values=q[metric].to_numpy(float)
                mean,sd=float(values.mean()),float(values.std(ddof=1))
                assert abs(mean-means.loc[label[strategy],str(budget)])<1e-12
                assert abs(sd-sds.loc[label[strategy],str(budget)])<1e-12
                row.append(mean)
                records.append({"panel":panel,"metric":metric,"strategy":strategy,"display_name":label[strategy],
                                "budget":budget,"n":5,"mean":mean,"sd":sd,
                                "values":json.dumps(values.tolist()),"seeds":json.dumps(SEEDS),
                                "source_sha256":sha(raw_source)})
            series[(panel,strategy)]=np.asarray(row)
        full=data[data.strategy=="full"].set_index(["seed","budget"])[metric].sort_index()
        no=data[data.strategy=="no-evidence"].set_index(["seed","budget"])[metric].sort_index()
        exact=exact and np.array_equal(full.to_numpy(),no.to_numpy())
    groups=([["full","no-evidence"]] if exact else [["full"],["no-evidence"]]) + [[s] for s in strategies[2:]]
    labels=(["Ours / No evidence"] if exact else ["Ours","No evidence"])+[label[s] for s in strategies[2:]]
    csv=STAGE/"editorial/unified_audit_matrix_source.csv"
    pd.DataFrame(records).to_csv(csv,index=False,float_format="%.17g")
    sources.append(csv)
    cmap=LinearSegmentedColormap.from_list("green_blue_error",["#c9e1ba","#87c8b4","#439eaa","#24627f","#2b285e"],N=256)
    fig=plt.figure(figsize=(174/25.4,78/25.4),facecolor="white")
    axes=[fig.add_axes([.225,.17,.32,.55]),fig.add_axes([.635,.17,.32,.55])]
    color_axes=[fig.add_axes([.225,.79,.32,.04]),fig.add_axes([.635,.79,.32,.04])]
    displayed,limits,annotations={},{},{}
    nrows=len(groups)
    spec=[("a","(a) Remaining NMAE",4,4),("b","(b) Remaining NRMSE",3,5)]
    for ax,cax,(panel,title,decimals,nticks) in zip(axes,color_axes,spec):
        matrix=np.asarray([series[(panel,g[0])] for g in groups])
        assert matrix.shape==(nrows,4)
        low,high=nice_limits(matrix)
        norm=Normalize(low,high,clip=False)
        mesh=ax.pcolormesh(np.arange(5),np.arange(nrows+1),matrix,cmap=cmap,norm=norm,
                           edgecolors="white",linewidth=.7,rasterized=False,shading="flat")
        ax.set_xlim(0,4);ax.set_ylim(nrows,0)
        ax.set_xticks(np.arange(4)+.5,BUDGETS);ax.set_xlabel("Review budget",labelpad=5)
        ax.set_yticks(np.arange(nrows)+.5,labels if panel=="a" else [""]*nrows)
        ax.tick_params(axis="both",length=0,pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        printed=[]
        for row in range(nrows):
            line=[]
            for col in range(4):
                value=matrix[row,col]
                rgba=cmap(norm(value));luminance=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                text=f"{value:.{decimals}f}";line.append(text)
                item=ax.text(col+.5,row+.5,text,ha="center",va="center",fontsize=8,
                             color="white" if luminance<.53 else "#172e3c")
                item.set_gid(f"matrix_{panel}_r{row}_c{col}")
            printed.append(line)
        bar=fig.colorbar(mesh,cax=cax,orientation="horizontal",ticks=np.linspace(low,high,nticks))
        if bar.solids is not None:
            bar.solids.set_rasterized(False);bar.solids.set_edgecolor("face")
        bar.outline.set_visible(False);cax.xaxis.set_ticks_position("top")
        cax.tick_params(labelsize=8,length=2,width=.4,pad=1.5)
        fig.text(ax.get_position().x0,.955,title,ha="left",va="top",fontweight="bold",fontsize=8)
        displayed[panel]=matrix.tolist();limits[panel]=[low,high];annotations[panel]=printed
    fig.text(.59,.015,"Lower error is better; color scales are metric-specific.",
             ha="center",va="bottom",fontsize=8,color="#53616b")
    export(fig,"unified_audit_matrix",sources,{
        "source_rows":56,"n_seeds":5,"strategies":strategies,"budgets":BUDGETS,
        "representation":"annotated_budget_strategy_heatmaps","displayed_row_groups":groups,
        "displayed_row_labels":labels,"displayed_values":displayed,"displayed_annotations":annotations,
        "annotation_decimals":{"a":4,"b":3},"color_limits":limits,"linear_scales_cover_all_means":True,
        "color_direction":"Lighter green indicates lower error; darker blue indicates higher error.",
        "full_no_evidence_exact":exact,"displayed_cells":nrows*4*2,"matrix_rows":nrows,
        "statistics":"Five matched-seed means in cells; all values and sample SD in source CSV. No significance claim.",
        "same_point_model":"Final fixed Consensus for six strategies; Matched IPR is an independent rank18 SoftImpute control.",
        "caption":"Remaining-pool audit errors across review budgets. Cells show five-seed means under (a) NMAE and (b) NRMSE, with independent linear color scales. Ours and No evidence share a row only after their separately fitted predictions and audit trajectories were independently verified to coincide. Matched IPR is an independent SoftImpute control. All seed values and sample SD are supplied as source data; no significance claim is implied."})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("figure",choices=["fig2","fig3","both"]);args=p.parse_args()
    start()
    if args.figure in ("fig2","both"):
        external_ablation()
    if args.figure in ("fig3","both"):
        audit_matrix()
