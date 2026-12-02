"""Build a Chinese experiment report from verified saved results, no new claims."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "supplemental_20261030"
sys.path.insert(0,str(ROOT / "tools" / "supplemental_pydeps"))
import numpy as np
import pandas as pd


def table(frame, columns, digits=6):
    data = frame[columns].copy()
    for c in data.select_dtypes(include="number"):
        data[c] = data[c].map(lambda v: f"{v:.{digits}f}" if pd.notna(v) else "NA")
    return data.to_string(index=False)


def main():
    raw = pd.read_csv(OUT/"tables/main_by_seed.csv")
    ss = pd.read_csv(OUT/"tables/strata_summary.csv")
    strata = pd.read_csv(OUT/"tables/strata_by_seed.csv")
    means = pd.read_csv(OUT/"tables/main_summary.csv")
    paired = pd.read_csv(OUT/"tables/paired_differences.csv")
    audit = pd.read_csv(OUT/"audit/audit_by_seed.csv")
    af = audit[(audit.protocol=="end_to_end_reveal_refit")&(audit.budget==60)]
    ag = af.groupby("strategy",as_index=False).mean(numeric_only=True)
    export = json.loads((OUT/"final_workbooks/export_verification.json").read_text(encoding="utf-8"))
    verification = json.loads((OUT/"validation/final_verification.json").read_text(encoding="utf-8"))
    rows = []
    rows += ["ECO-Waste-PCCM 补充实验报告", "日期：2026-10-30；实验与交付目录：E:\\waste", "",
             "一、已完成范围与读法", "已实际执行三组优先计算实验：E1 固定观测和导出可行性、E2 连续字段与类别成组遮挡、E3 审核收益分解及简单策略对照。",
             f"E1/E2 共 {len(raw)} 个 method×seed×protocol 结果（两种协议，各10种子、13方法）；E3 共 {len(audit)} 条策略×种子×预算结果，5个种子、0/20/40/60格。另交付全观测固定后的两份完整候选CSV。",
             "这些是修正实现的新实验，不是原 Table 1 数字的复现。没有把物理实验、机构部署或人工耗时调查写成已完成。", "",
             "二、实现和评估契约", "1. 保留原231列编码和十种子测试格：legacy_cells。该schema/vocabulary来自原全数据，属于追溯冻结；本次修正的是每个外部/内部split的单位、log选择、median/IQR和模型可见值，不能据此宣称已做前瞻性schema学习。",
             "2. 所有最终测试和原始缺失位置对模型为NaN；每个内部验证折单独拟合预处理。测试值扰动不改变拟合输入、预测、uncertainty和选择日志。",
             "3. 对composition、separation和treatment三个代码配置闭合组，仅投影自由位置到剩余质量；固定观测不改。百分比/二值自由值限制在[0,1]；选中log1p的非负型字段自由值限制>=0。不可行固定观测进入review，仍纳入主精度指标。",
             "4. E1/E2所有主结果来自最终CSV按round-trip浮点重读后的同一矩阵，记录最大固定值改变量、闭合误差、失败数、review率和coverage；另有共同可行子集，不能替代全体指标。E3预算60终端CSV另有复读审计，中间预算的独立复核边界见末节。",
             "5. 新主指标不把真实归一化值裁剪到±8。旧代码裁剪会隐藏长尾；因此同时附capped8_sensitivity，明确为真值和预测都截断后的敏感性指标，不能与未裁剪主指标混用。数值较大不自动意味着性能退化或更接近原论文。特别是原始valp(Valparaíso) coverage=94.6，而同列多数0–1，训练分位数沿原规则把该列当份额；这是疑似混合百分数/份额单位，不可当普通预测大误差解释。本次不擅自把94.6改成0.946，也不从主指标删除。另报剔除已知范围异常标签的敏感性结果和明确计数。",
             "6. Ours仍使用原四专家、分组权重、原混合损失/平方损失及L2 alpha网格；重新实现内部折隔离和坐标转换。Ours-L1原名不是纯L1损失。所有方法同外部split、投影和不可行处理。",
             "7. MICE是本地ridge链式实现，MissForest是本地浅树迭代；GAIN-style、SAITS-style和DeepForest-style保持适配标签，不能当作作者官方完整实现。DeepForest原先以heldout列计数选目标，修正为仅依训练缺失计数选最多24列，避免隔离接口下退化为零预测列。",
             "8. rank-30 SoftImpute使用rank30/shrink0.18/40epochs，原SoftImpute使用rank18/shrink0.16/32epochs；预算、超参和修改均保存。本次运行未根据最终测试误差调参；原超参是否曾用报告种子开发，不能据本次执行确认。", "",
             "三、E1：原单格测试协议的十种子主结果（均值）"]
    main_summary = means[means.protocol=="legacy_cells"].sort_values("mae_norm")
    rows.append(table(main_summary,["method","mae_norm","rmse_norm","capped8_sensitivity_mae_norm","capped8_sensitivity_rmse_norm","coverage"]))
    rows += ["", f"全部{len(raw)}份验证集候选导出中，可行组失败数合计={int(raw.feasible_failures.sum())}；固定观测原单位最大改变量={raw.max_fixed_change_source_units.max():.1f}；可行组最大闭合误差={raw.max_feasible_closure_error.max():.3e}。",
             "不可行组来自固定源观测，本报告不通过删组或改固定值获得闭合。各seed与protocol的数量和原因见diagnostics/及main_by_seed.csv。", "",
             "四、E2：连续字段单独比较（legacy_cells，十种子均值）"]
    continuous = ss[(ss.protocol=="legacy_cells")&(ss.stratum=="continuous")].sort_values("mae_norm")
    rows.append(table(continuous,["method","n_cells","n_features","mae_norm","rmse_norm","macro_mae_norm","macro_rmse_norm"]))
    sample = strata[(strata.method=="Median")&(strata.protocol=="legacy_cells")]
    binary = sample[sample.stratum=="binary"].set_index("seed").n_cells
    total = sample[sample.stratum=="all"].set_index("seed").n_cells
    pct = binary/total*100
    rows += ["", f"116个二值列（108个one-hot、8个原始二值）占旧测试格{pct.min():.4f}%–{pct.max():.4f}%；连续列115个。因此pooled结果不能代替上述连续字段结论。",
             "micro在测试格上汇总；macro先每列求误差再等权平均。分组composition/treatment/separation/generation/coverage/cost/other_continuous按字段名规则预定义，所有方法完整结果见strata_summary.csv。", "",
             "原始字段成组遮挡source_grouped：一个原始类别字段的全部one-hot兄弟位一同遮挡；连续/原始binary也按原始字段抽样。它与legacy_cells是两个不同任务，分别报告，不能拼成同一张检验表。",
             table(ss[(ss.protocol=="source_grouped")&(ss.stratum=="continuous")].sort_values("mae_norm"),["method","n_cells","mae_norm","rmse_norm","macro_mae_norm","macro_rmse_norm"]), "",
             "成组遮挡的二值概率和硬阈值结果（阈值0.5）：",
             table(ss[(ss.protocol=="source_grouped")&(ss.stratum=="binary")],["method","brier","log_loss","accuracy","f1"]),
             "类别级exact_vector_accuracy与indicator_brier_sum见categories_summary.csv；冻结schema未覆盖的稀有类别以全零真向量保留，不强迫各位和为1或虚构未建模类别概率。", "",
             "Ours-L2与rank30的逐种子配对差值（负数=Ours误差较低）："]
    effect = paired[(paired.protocol=="legacy_cells")&(paired.stratum=="continuous")&(paired.ours=="Ours-L2")&(paired.baseline=="SoftImpute-rank30")]
    rows.append(table(effect,["metric","mean_difference","ci95_low","ci95_high","wins","losses","ties"]))
    quality=pd.read_csv(OUT/"label_quality/valid_range_strata_summary.csv")
    q=quality[(quality.protocol=="legacy_cells")&(quality.stratum=="continuous")]
    rows += ["", "范围有效源标签子集敏感性（旧协议连续字段；全部主结果仍保留上文）：",
             table(q,["method","excluded_test_cells","mae_norm","rmse_norm","macro_mae_norm","macro_rmse_norm"]),
             "排除数按种子平均；逐种子原始计数、异常值、角色和原因见label_quality/source_range_flags.csv及valid_range_strata_by_seed.csv。此处只是范围/单位疑点敏感性，不是证实替换值应为0.946。"]
    rows += ["置信区间按相同遮挡种子配对bootstrap 5000次，多个种子共享同一城市表；仅描述遮挡稳定性，不是独立城市总体推断，也没有作多重比较校正后的显著性声明。", "",
             "五、E3：审核收益的严格分解", "新协议保留原seed+6200的20%待审池，另留10%独立reference池和12%校准池；预处理尺度固定在初始imputer训练集。预算每轮增加20格，所有refit使用同一随机种子。",
             "R(U0,f0)-R(Ut,ft) = [R(U0,f0)-R(Ut,f0)] + [R(Ut,f0)-R(Ut,ft)]。",
             "第一项pool_removal只改变待审池构成；第二项same_remaining_refit在相同剩余格上比较原模型与更新模型。NMAE/NRMSE均报告，负收益保留。独立reference不被revealed，reference_gain直接检查固定对象上的泛化变化。",
             "same_candidate_queue是同一初始Ours-L1候选、静态队列、无refit；end_to_end_reveal_refit是reveals+模型重训，matched-IPR替换为rank18 SoftImpute加uncertainty排序。它们是两种控制，不能混称。", "",
             "动态审核预算60，五种子均值：",
             table(ag,["strategy","remaining_nmae","remaining_nrmse","total_gain_nmae","pool_removal_nmae","same_remaining_refit_nmae","reference_gain_nmae"]),"",
             "NRMSE同池分解：",
             table(ag,["strategy","total_gain_nrmse","pool_removal_nrmse","same_remaining_refit_nrmse","reference_gain_nrmse"]), "",
             "范围有效源标签子集的审核敏感性（预算60，五种子均值；单独报告，不替代主结果）：",
             table(pd.read_csv(OUT/"label_quality/audit_valid_range_summary.csv").query("protocol=='end_to_end_reveal_refit'"),
                   ["strategy","remaining_nmae","remaining_nrmse","total_gain_nmae","pool_removal_nmae","same_remaining_refit_nmae","reference_gain_nmae"]), "",
             "这些新结果不能数值分解旧论文的0.018，因为输入、预处理、投影与独立reference协议已改变。固定top-quintile阈值来自各seed的初始待审误差，仅用于事后capture评估，不进入排序；类别capture见audit/capture_by_class.csv。",
             "full和no-evidence在0–60预算下一致：沿用保存代码中budget>=120且校准capture提升>1%的证据评分启用前提；本实验不满足预算前提。这是该配置的结果，不能说所有自适应证据门控总是关闭。",
             "constraint-only使用闭合字段优先（composition/treatment/separation权重1，其余0.25）；P-delta只用投影前后差值；random、uncertainty-only与训练校准的无证据/完整评分均保存每格排序分量。",
             "单位审核成本设为每格1个抽象成本单位；没有人工分钟数、真实机构节省或部署收益数据。", "",
             "六、真正缺失工作簿的最终候选导出"]
    rows.append(table(pd.DataFrame(export),["method","original_observed_cells","imputed_cells","feasible_groups","infeasible_groups","feasible_failed_groups","max_feasible_closure_error","max_original_observation_change","review_cells"]))
    rows += ["CSV保留原单位和原观测；cell_flags给出observed/imputed、训练/测试/原始缺失角色及review原因。真缺失格没有已知标签，不能报告其准确率。完整原观测下不可行组更多，review状态保留。",
             f"两份最终候选的可行组最大闭合误差均为{export[0]['max_feasible_closure_error']:.3e}，固定观测改变量严格为0。", "",
             "七、验证、复现与边界", "独立验证文件：validation/final_verification.json。",
             json.dumps({k:verification[k] for k in ["status","counters","failures","pending"] if k in verification},ensure_ascii=False,indent=2),
             "E3独立重算边界：保存终端预测矩阵的190/260条指标可从预测重算；其余预算20/40的70条动态指标独立核对分解恒等、split与分母，没有声称重算未保存的中间矩阵。", "",
             "复现：在E:\\waste运行 code\\supplemental_20261030\\run_supplemental.ps1。依赖已存tools\\supplemental_pydeps；临时文件和缓存指向tmp\\supplemental。Python运行时只读引用现有安装。source_hashes及源数据SHA256随结果保存。",
             "主表保留原始长尾而非剪裁，优劣须分别看pooled、continuous、macro、类别与固定reference；投影可行不蕴含预测更准。",
             "本次完成优先WaW三组计算补实验。没有重跑Defra/CEADs、恢复Table6原始排名或开展shadow-mode部署；没有更新论文数字或提交rebuttal。新选择日志提供当前修正实现的alpha/weights等，不能冒充旧运行历史。数值闭合仅验证代码配置，不建立三组字段互斥/完备/同分母的领域证据。"]
    (OUT/"实验补充报告.txt").write_text("\n".join(rows),encoding="utf-8-sig")
    packages = ["numpy","pandas","openpyxl","scipy","scikit-learn","joblib","threadpoolctl","cloudpickle","narwhals"]
    lock = {p:importlib.metadata.version(p) for p in packages}
    (OUT/"protocol/environment.json").write_text(json.dumps(dict(python=sys.version,packages=lock),indent=2),encoding="utf-8")
    (ROOT/"code/supplemental_20261030/requirements-lock.txt").write_text("\n".join(f"{p}=={v}" for p,v in lock.items())+"\n",encoding="utf-8")
    paths = [ROOT/"data/raw/What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx",OUT/"inputs/审查结论与补实验清单.md"]
    hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (OUT/"protocol/input_hashes.json").write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding="utf-8")
    print(str(OUT/"实验补充报告.txt"))


if __name__=="__main__":
    main()
