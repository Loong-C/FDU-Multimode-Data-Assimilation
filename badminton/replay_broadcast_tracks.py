"""Adapt frozen metric flights to source-clock polylines without bridging rejected frames."""
from bisect import bisect_right
from itertools import groupby
from math import isfinite

import numpy as np

from .court import net_height


_STATUS = {
    "camera_rejected": ("missing", "相机标定被拒绝，无法恢复三维位置"),
    "outside_stable_view": ("missing", "位于稳定机位之外"),
    "optimizer_failed": ("missing", "优化器未收敛，未输出三维坐标"),
    "budget_exhausted": ("missing", "耗尽优化预算，未输出三维坐标"),
    "insufficient_observations": ("uncertain", "观测不足，求解器拒绝此段"),
    "structural_misfit": ("uncertain", "观测与所选事件结构不符，求解器拒绝此段"),
    "infeasible": ("conflict", "拟合违反物理约束，求解器拒绝此段"),
    "physical_infeasibility": ("conflict", "不满足物理约束，未输出三维坐标"),
    "before_first_contact": ("missing", "在模型首次接触之前，未输出飞行坐标"),
    "after_unknown": ("missing", "终止类型未确认，模型停止输出"),
}
TERMINALS = {"ground": "落地", "net": "触网", "collision": "碰撞",
             "inferred_ground": "推断落地", "inferred_ground_root": "推断落地",
             "unknown": "终止类型未确认"}


def check_clock(times, other):
    """Archived clocks may differ by floating-point roundoff, never by a frame."""
    if not times or len(times) != len(other):
        raise ValueError("视频与轨迹的帧数不同")
    if any(not isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("源帧时刻必须有限且严格递增")
    if any(not isfinite(b) or abs(a-b) > 1e-6 for a, b in zip(times, other)):
        raise ValueError("两条轨迹的源时间戳不一致")


def marker(kind, time, xyz, label, stroke):
    return dict(kind=kind, time=time, xyz=list(xyz), label=label, stroke=stroke)


def _audit_shots(fit, contacts, net_rows, review, matches):
    """Archive net audits take precedence; identity warnings use the published ±100 ms matches."""
    notes = [[] for _ in fit["contact_times_s"]]
    tau = fit["contact_times_s"]
    cut_times = (review or {}).get("cut_times", [])
    for j, (time, state) in enumerate(zip(tau, fit.get("launches", []))):
        if fit["segment_status"][j] != "ok" or not all(x is not None and isfinite(x) for x in state):
            continue
        if not .15 <= state[2] <= 4:
            notes[j].append(("conflict", f"触球高度 {state[2]:.2f} m 超出既有筛查范围 0.15–4.0 m"))
        if j < len(contacts):
            foot = contacts[j].get("feet_xy_m") or []
            if foot and foot[0] is not None and state[0]*foot[0] < 0:
                notes[j].append(("conflict", "触球点与候选击球人脚点位于球网两侧"))
            if j+1 < len(contacts) and contacts[j].get("side") is not None and contacts[j]["side"] == contacts[j+1].get("side"):
                notes[j].append(("uncertain", "相邻候选指向同一侧击球人"))
        if matches is not None and j not in matches:
            notes[j].append(("uncertain", "该次击球未在 ±100 ms 内匹配复核身份"))
        if matches is not None and j in matches and j+1 in matches and matches[j+1] != matches[j]+1:
            notes[j].append(("uncertain", "两拍之间有未匹配的复核击球"))
        stop = tau[j+1] if j+1 < len(tau) else fit["times_s"][-1]
        if any(time < cut <= stop for cut in cut_times):
            notes[j].append(("uncertain", "航段内存在原片剪接，两侧轨迹断开"))
        if fit.get("near_tie"):
            notes[j].append(("uncertain", "备选击球结构的代价相近"))
    for j, net in net_rows.items():
        issue = net["status"]
        if issue == "at_or_under_net":
            notes[j].append(("conflict", f"网面交点比网顶低 {abs(net['clearance_m']):.2f} m"))
        elif issue == "no_plane_crossing":
            notes[j].append(("conflict", "对手回球在两次触拍之间未穿过网面"))
        elif issue == "outside_posts":
            notes[j].append(("conflict", "对手回球穿过网面的位置在网柱外"))
    return notes


def _estimated_crossings(fit, contacts, matches, cuts):
    """Use adjacent exported coordinates only. Do not infer missing passages."""
    times, tau = fit["times_s"], fit["contact_times_s"]
    ordinary = set()
    for j in range(len(tau)-1):
        if any(tau[j] < times[cut] <= tau[j+1] for cut in cuts):
            continue
        if matches is not None:
            if j in matches and matches.get(j+1) == matches[j]+1:
                ordinary.add(j)
        elif j+1 < len(contacts) and all(c.get("feet_xy_m") for c in contacts[j:j+2]):
            from .event_structure import normal_return
            if normal_return(contacts[j], contacts[j+1]):
                ordinary.add(j)
    output = {}
    for index in range(1, len(times)):
        p, q = fit["position_m"][index-1:index+1]
        if index in cuts or not all(x is not None for x in (*p, *q)):
            continue
        j = bisect_right(tau, times[index])-1
        if j < 0 or j != bisect_right(tau, times[index-1])-1 or j in output:
            continue
        if p[0]*q[0] > 0 or p[0] == q[0]:
            continue
        alpha = p[0]/(p[0]-q[0])
        y, z = (p[k]+alpha*(q[k]-p[k]) for k in (1, 2))
        time = times[index-1]+alpha*(times[index]-times[index-1])
        status = "crossing"
        top = net_height(y)
        if j in ordinary and not isfinite(top):
            status = "outside_posts"
        elif j in ordinary and z < top:
            status = "at_or_under_net"
        output[j] = dict(status=status, time_from_launch_s=time-tau[j], lateral_m=y, height_m=z,
                         clearance_m=z-top if isfinite(top) else None)
    # A sample can miss a real crossing immediately adjacent to contact.
    # Diagnose no crossing only from the archived flight's endpoints: scalar
    # drag preserves the sign of vx and hence monotonicity of x throughout.
    for j in ordinary - output.keys():
        if fit["segment_status"][j] != "ok":
            continue
        start = fit["launches"][j]
        from .posterior import flight_states
        end_x = flight_states(start, [tau[j+1]-tau[j]], fit["k_m_inv"][j])[0,0]
        if start[0]*end_x > 0:
            output[j] = dict(status="no_plane_crossing")
    return output


def _frame_quality(t, status, available, notes, review, assisted):
    phase = None
    if review:
        if review.get("serve_before") is not None and t < review["serve_before"]:
            phase = "复核发球之前"
        elif t > review["after"]:
            phase = "复核首次碰撞或回合结束之后"
    if phase:
        detail = "模型仍输出坐标" if available else _STATUS.get(status, ("", status))[1]
        return "nonflight", f"{phase} · {detail}"
    if not available:
        if status == "before_first_contact" and assisted:
            return "nonflight", "人工辅助模型首次触拍之前"
        if status in ("after_ground", "after_net", "after_collision"):
            return "nonflight", "模型判为" + TERMINALS[status[6:]] + "之后"
        if status.startswith("after_"):
            return "missing", "模型停止输出 · " + status
        return _STATUS.get(status, ("missing", status))
    if notes:
        quality = "conflict" if any(q == "conflict" for q, _ in notes) else "uncertain"
        return quality, " · ".join(s for _, s in notes)
    return "normal", "已输出的模型估计"


def make_variant(fit, *, key, label, mode, inputs, source, events, contacts, review=None,
                 matches=None, net_rows=None):
    times, pos, statuses = fit["times_s"], fit["position_m"], fit["frame_status"]
    check_clock(times, times)
    tau = fit["contact_times_s"]
    if any(not isfinite(t) for t in tau) or any(b <= a for a, b in zip(tau, tau[1:])):
        raise ValueError("击球时刻必须有限且严格递增")
    if not (len(times) == len(pos) == len(statuses) and len(tau) == len(fit["segment_status"]) == len(fit.get("launches", []))):
        raise ValueError("轨迹数组、状态或击球数组长度不一致")
    cuts = set(review.get("cuts", [])) if review else set()
    if net_rows is None:
        net_rows = _estimated_crossings(fit, contacts, matches, cuts)
    notes = _audit_shots(fit, contacts, net_rows, review, matches)
    rows = []
    for t, p, status in zip(times, pos, statuses):
        if len(p) != 3 or not all(x is None or isfinite(x) for x in p):
            raise ValueError("坐标必须为三维有限值或 null")
        available = all(x is not None for x in p)
        j = bisect_right(tau, t)-1
        if available and (j < 0 or status != "ok"):
            raise ValueError("归属或状态与导出的飞行坐标矛盾")
        quality, reason = _frame_quality(t, status, available, notes[j] if j >= 0 else [], review, mode == "assisted")
        if available and p[2] < 0 and quality != "nonflight":
            quality, reason = "conflict", "原始输出低于地面 · " + reason
        rows.append((j, status, quality, reason, available))
    segments, intervals, markers = [], [], []
    # A splice increments the run even if both sides have identical metadata.
    run = np.cumsum([i in cuts for i in range(len(times))]).tolist()
    for _, group in groupby(range(len(times)), key=lambda i: (rows[i], run[i])):
        ids = list(group)
        a, b = ids[0], ids[-1]
        j, status, quality, reason, available = rows[a]
        stroke = j+1 if j >= 0 else None
        intervals.append(dict(start=times[a], end=times[min(b+1, len(times)-1)],
                              quality=quality, reason=reason, status=status, stroke=stroke))
        if available:
            points = [[times[i], *pos[i]] for i in ids]
            segments.append(dict(id=f"{key}-{a}", label=f"第 {stroke} 拍", stroke=stroke, shot=stroke,
                                 start=times[a], end=times[b], quality=quality, reason=reason, points=points))
    frame_period = float(np.median(np.diff(times))) if len(times) > 1 else 0.
    for j, t in enumerate(tau):
        # A numeric crossing/height screen may still yield a diagnostic marker;
        # an unmatched shot identity cannot establish an actual contact or apex.
        if any(quality == "uncertain" for quality, _ in notes[j]):
            continue
        pieces = [s for s in segments if s["stroke"] == j+1 and s["quality"] not in ("nonflight", "uncertain")]
        if not pieces:
            continue
        first = pieces[0]
        launch_quality, _ = _frame_quality(t, "ok", True, notes[j], review, mode == "assisted")
        if (times[0] <= t <= first["start"] <= t+frame_period+1e-7 and
                launch_quality != "nonflight"):
            markers.append(marker("hit", t, fit.get("launches", [])[j][:3], "拟合触球点", j+1))
        # Mark an interior sampled extremum only when its rise AND fall were exported.
        for s in pieces:
            p = s["points"]
            k = max(range(len(p)), key=lambda i: p[i][3])
            if 0 < k < len(p)-1 and p[k][3] > max(p[k-1][3], p[k+1][3]):
                markers.append(marker("apex", p[k][0], p[k][1:], "采样最高点", j+1))
        net = net_rows.get(j, {})
        if "time_from_launch_s" in net:
            tn = t+net["time_from_launch_s"]
            if any(s["start"] <= tn <= s["end"] for s in pieces):
                markers.append(marker("net", tn, [0., net["lateral_m"], net["height_m"]], "拟合网面交点", j+1))
    end = fit.get("terminal_time_s")
    kind = fit.get("terminal_kind", "unknown")
    if end is not None and isfinite(end):
        events.append(dict(id="terminal", time=end, kind="terminal", label=TERMINALS.get(kind,kind),
                           source="模型终止估计", terminalKind=kind))
        final_segment = segments[-1] if segments else {}
        if (kind == "ground" and final_segment.get("stroke") == len(tau) and
                final_segment.get("quality") == "normal" and abs(final_segment["end"]-end) <= frame_period+1e-7):
            from .posterior import landing_event
            dt, xy = landing_event(fit.get("launches", [])[-1], fit["k_m_inv"][-1])
            if abs(end-(tau[-1]+dt)) < .001:
                markers.append(marker("landing", end, [float(xy[0]), float(xy[1]), 0.], "拟合首次落地点", len(tau)))
    if review:
        end_ref = review["terminal"]
        events.append(dict(id="reviewed-end", time=end_ref["time_s"], kind="terminal",
                           label="复核终止 · "+TERMINALS.get(end_ref["kind"], end_ref["kind"]),
                           source=review["source"], terminalKind=end_ref["kind"]))
    events.sort(key=lambda e: e["time"])
    return dict(id=key, label=label, mode=mode, input=inputs, source=source, camera=fit.get("camera"),
                segments=segments, intervals=intervals, events=events, markers=markers,
                reliability=fit.get("reliability"), issues=fit.get("whole_rally_issues", []))
