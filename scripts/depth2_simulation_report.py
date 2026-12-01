"""Render frozen simulation outcomes, including failed gates and finite perturbations."""

from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from badminton.depth2_cases import ROOT
from badminton.reconstruct import write_json
from scripts.depth2_decide import evaluate
from scripts.depth2_evaluate import OUT, read
from scripts.depth2_stability import summarize


def supplemental_stability(rows):
    result=[]
    keys=sorted({(r["scenario"],r["pattern"],r["amplitude_px"],r["method"]) for r in rows})
    for key in keys:
        group=[r for r in rows if (r["scenario"],r["pattern"],r["amplitude_px"],r["method"])==key]
        active=[r for r in group if r["shifted_input_count"]]
        contacts=[x for r in active for x in (r["contact_shift_m"] or [])]
        count=sum(r["neighbour_n"] for r in active)
        record=dict(zip(("scenario","pattern","amplitude_px","method"),key))
        record.update(rallies=len(group),rallies_with_changed_input=len(active),
                      zero_input_change_rallies=len(group)-len(active),
                      shifted_input_counts=[r["shifted_input_count"] for r in group],
                      maximum_contact_shift_m=max(contacts,default=None),
                      p90_contact_shift_m=float(np.quantile(contacts,.9)) if contacts else None,
                      neighbour_rms_m=float(np.sqrt(sum(r["neighbour_sse"] for r in active)/count)) if count else None,
                      neighbour_scope="Unperturbed pixels only for short_translation and short_block; whole/jitter also change neighbours.")
        record["nonempty_summary"]=summarize(active)[0] if active else None
        result.append(record)
    return result


def main():
    test=OUT/"test"
    stability=OUT/"stability-test"
    result=evaluate(OUT/"calibration",test,stability)
    write_json(test/"acceptance.json",result)
    rows=read(test/"runs.json")
    summary=read(test/"summary.json")
    perturbed=read(stability/"runs.json")
    stress=read(stability/"summary.json")
    extra=supplemental_stability(perturbed)
    write_json(stability/"supplemental.json",extra)
    method=result["candidate"]
    methods=("baseline",method)
    colors=("#687b8c","#c3662c")
    labels=("Frozen baseline","Selected candidate")
    conditions=[r["scenario"] for r in summary if r["method"]=="baseline" and r["scenario"]!="pooled"]
    fig=Figure(figsize=(12,8),layout="constrained")
    ax=fig.add_subplot(221)
    for i,m in enumerate(methods):
        values=[next(r["common_xyz_rmse_m"] for r in summary if r["method"]==m and r["scenario"]==s) for s in conditions]
        ax.barh(np.arange(len(conditions))+(i-.5)*.35,values,height=.32,color=colors[i],label=labels[i])
    ax.set_yticks(np.arange(len(conditions)),conditions)
    ax.set(xlabel="Common-clock 3D RMSE (m)",title="64 independent test rallies x 7 conditions")
    ax.legend(fontsize=8)
    ax=fig.add_subplot(222)
    errors=[]
    for m in methods:
        group=[]
        for seed in sorted({r["seed"] for r in rows}):
            arm=[r["common"] for r in rows if r["method"]==m and r["seed"]==seed]
            group.append(np.sqrt(sum(r["xyz_sse"] for r in arm)/sum(r["available"] for r in arm)))
        errors.append(group)
    ax.scatter(*errors,s=17,alpha=.75,color=colors[1])
    bound=max(np.ravel(errors))*1.05
    ax.plot([0,bound],[0,bound],"k--",lw=.8)
    ax.set(xlabel="Baseline rally RMSE (m)",ylabel="Candidate rally RMSE (m)",title="Each dot is one complete rally")
    for panel,scenario in enumerate(("manual_clean","occlusion"),223):
        ax=fig.add_subplot(panel)
        for m,color,label in zip(methods,colors,labels):
            for pattern,style in (("independent_jitter","-"),("short_translation","--")):
                data=sorted([r for r in stress if r["method"]==m and r["scenario"]==scenario and r["pattern"]==pattern],key=lambda r:r["amplitude_px"])
                ax.plot([r["amplitude_px"] for r in data],[r["p90_own_rally_change_m"] for r in data],
                        style,color=color,marker="o",label=label+" / "+pattern)
        ax.set(xlabel="Pixel displacement (Euclidean px)",ylabel="P90 rally path change (m)",title=scenario)
        ax.legend(fontsize=6)
    fig.savefig(test/"independent-validation.png",dpi=160)

    by={(r["scenario"],r["method"]):r for r in summary}
    a,b=by["pooled","baseline"],by["pooled",method]
    band=result["interval_coverage"]
    ci=result["paired_bootstrap"]
    passed=result["pass_all"]
    report=["# 第二轮模拟独立验证", "",
       f"**{'通过' if passed else '未通过'}预先封存的完整验收。** 入选方法 `{method}` 在 24 个开发回合上选定后，在另 40 个回合校准区间，再用 64 个未参与选择的回合测试。七种条件共享同一回合的几何及随机扰动，实现成对比较。全部评分均使用原始时间，不按各方法自行重采样。",
       "", "| 指标 | 冻结基线 | 入选候选 |", "|---|---:|---:|"]
    for label,key in (("共同帧三维 RMSE，m","common_xyz_rmse_m"),("短拍沿视线 RMSE，m","common_short_radial_rmse_m"),("回合 RMSE 的90分位，m","p90_common_rally_rmse_m")):
        report.append(f"| {label} | {a[key]:.4f} | {b[key]:.4f} |")
    report.append(f"| 可用 / 计划评分点 | {a['available']}/{a['planned']} | {b['available']}/{b['planned']} |")
    report.extend(["",f"三维误差改善 {(1-b['common_xyz_rmse_m']/a['common_xyz_rmse_m'])*100:.1f}%，预设要求为至少 20%。按整回合成对重采样的误差差值 95% 区间为 [{ci['low_m']:.4f}, {ci['high_m']:.4f}] m。不能据开发集约 25% 的收益声称在这批独立回合上获得同等改进。",
                   "", "| 验收项 | 结果 |", "|---|---|"])
    gate_labels=dict(pooled_xyz="三维误差至少改善20%",short_depth="短拍深度误差至少改善20%",
                     tail="误差较大的回合有所改善",each_condition="各压力条件不明显退化",
                     coverage="保持完整输出覆盖",continuity="物理位置连续",
                     interval_coverage="全部计划时刻的区间覆盖率",interval_width="校准区间不更宽",
                     paired_improvement="回合级统计支持准确性改善",finite_pixel_stability="四类有限像素扰动稳定性")
    report.extend(f"| {gate_labels[key]} | {'通过' if value else '未通过'} |" for key,value in result["gates"].items())
    report.extend(["", "![独立误差与球心偏移后的球路变化](../results/depth2/simulation/test/independent-validation.png)",
                   "", "## 有限像素变化", "",
                   "每次都从正常入口重新初始化、完整拟合。其它输入保持不变。1、2、3 px 指每个被移动球心的二维欧氏距离；球路变化先在每个回合全部可用时刻计算 RMS，再报告回合间的 90 分位。最大单点变化也单列，不能把回合 RMS 当作每个位置的保证。", "",
                   "| 像素幅度 | 基线最坏分组 P90，m | 候选最坏分组 P90，m | 候选最大单点变化，m |", "|---|---:|---:|---:|"])
    for amplitude in (1,2,3):
        values=[max(r["p90_own_rally_change_m"] for r in stress if r["method"]==m and r["amplitude_px"]==amplitude) for m in methods]
        extreme=max(r["own_max_point_change_m"] for r in stress if r["method"]==method and r["amplitude_px"]==amplitude)
        report.append(f"| {amplitude} px | {values[0]:.4f} | {values[1]:.4f} | {extreme:.4f} |")
    empty=max(r["zero_input_change_rallies"] for r in extra)
    report.extend(["",f"遮挡可能让短块内没有可移动的球心，单一分组最多出现 {empty}/64 个这种回合。另行报告非空组的同样指标及未扰动邻段、击球点变化，避免把未发生输入变化当作鲁棒性的证据。[补充统计](../results/depth2/simulation/stability-test/supplemental.json)",
                   "", "上述四类常见模式不能覆盖所有小幅误差。开发集上针对深度弱方向的 3 px 变化仍导致入选方法的球路 RMS 移动超过 1 m，并有两条同输入、正常过网的可行轨迹反例。[弱方向与信息不足](depth2-rally.md)",
                   "", "## 距离区间与限制", "",
                   "区间由每个校准回合所有已输出时间、七种压力条件的最大相机距离误差确定。本次取40个分数中第37位。测试覆盖率把缺失预测计作未覆盖；校准分数不包含拒绝时刻，因此不能声称为拒绝区间也提供了联合覆盖保证。", "",
                   "| 区间统计 | 基线 | 候选 |", "|---|---:|---:|",
                   f"| 区间宽度，m | {band['baseline']['width_m']:.3f} | {band[method]['width_m']:.3f} |",
                   f"| 全部计划点覆盖率 | {band['baseline']['fraction_all_planned']:.2%} | {band[method]['fraction_all_planned']:.2%} |",
                   f"| 全回合所有条件均被覆盖 | {band['baseline']['complete_seeds']}/64 | {band[method]['complete_seeds']}/64 |",
                   "",f"候选的完整回合覆盖率为 {band[method]['complete_seeds']/band[method]['n_seeds']:.1%}，低于名义90%。预设验收使用全部计划时刻的逐点覆盖率，因此该项虽通过，也不能将本次结果描述为已经验证了90%的整回合联合覆盖。",
                   "", "该区间具有模拟分布依赖。种子奇偶固定定位噪声层；训练帧还按真实触球时间排除了 ±26 ms 内的边界点，这是共享的受控模拟条件，实际部署不能知道该真值空窗。动作学高度分布是先验，没有输入真实肩、腕或触球高度。以上结果不能替代比赛隔离的实际录像验证。[独立评估审计](depth2-evaluation-audit.md)",
                   "", "## 复现", "", "```powershell",
                   "python -m scripts.depth2_evaluate --phase calibration --methods baseline feet_posture_white --workers 3",
                   "python -m scripts.depth2_evaluate --phase test --methods baseline feet_posture_white --workers 3",
                   "python -m scripts.depth2_stability --phase test --methods baseline feet_posture_white --workers 3",
                   "python -m scripts.depth2_simulation_report", "```", "",
                   "[封存源码及选型依据](../configs/depth2/selection.json) · [完整验收](../results/depth2/simulation/test/acceptance.json) · [逐回合误差](../results/depth2/simulation/test/runs.json) · [所有扰动](../results/depth2/simulation/stability-test/runs.json)", ""])
    (ROOT/"docs/depth2-simulation.md").write_text("\n".join(report),encoding="utf-8")
    print(result["gates"])


if __name__=="__main__":
    main()
