// Every query is in presentation seconds on the original video clock.
export const qualityLabels = {
  normal: "正常输出", conflict: "物理 / 几何矛盾", uncertain: "可靠性不足",
  missing: "无三维输出", nonflight: "非自由飞行"
};
export const eventLabels = {
  hit: "保留击球", terminal: "终止标记", added: "新增击球", candidate: "原始候选", dropped: "删除事件"
};

function lastAtOrBefore(values, time, key) {
  let lo = 0, hi = values.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (key(values[mid]) <= time) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

export function videoFrame(times, mediaTime) {
  // MP4 timebase rounding is checked to within 0.51 ms at import. Cap at
  // half the next spacing as a safeguard for unusually fast source media.
  const frame = lastAtOrBefore(times, mediaTime + 1e-9, t => t);
  const next = frame + 1;
  if (next < times.length && frame >= 0 &&
      times[next] - mediaTime <= Math.min(0.00051, (times[next] - times[frame]) / 2)) return next;
  return Math.max(0, frame);
}

export function inspectFrame(variant, time) {
  if (!variant || !Number.isFinite(time)) return {};
  const rows = variant.intervals;
  const index = lastAtOrBefore(rows, time + 1e-8, row => row.start);
  const interval = index >= 0 && rows[index].end >= time - 1e-8 ? rows[index] : null;
  const active = variant.segments.find(s => time >= s.start - 1e-8 && time <= s.end + 1e-8);
  if (!active) return { interval };
  const points = active.points;
  const k = lastAtOrBefore(points, time + 1e-8, p => p[0]);
  if (k < 0 || time > points.at(-1)[0] + 1e-8) return { interval };
  const i = Math.min(k, Math.max(0, points.length - 2));
  const a = points[i], b = points[Math.min(i + 1, points.length - 1)];
  const dt = b[0] - a[0];
  const u = dt > 0 ? Math.max(0, Math.min(1, (time - a[0]) / dt)) : 0;
  const delta = [1, 2, 3].map(axis => b[axis] - a[axis]);
  return { active, interval, position: delta.map((d, j) => a[j + 1] + u * d),
           speed: dt > 0 ? Math.hypot(...delta) / dt : null };
}

export function strokeList(variant, times) {
  const strokes = new Map();
  for (const s of variant.segments) {
    const stroke = s.stroke ?? s.shot;
    if (stroke != null && !strokes.has(stroke)) strokes.set(stroke, { stroke, time: s.start, label: s.label });
  }
  // Even a rejected flight can have a retained contact in the event stream.
  for (const e of variant.events) {
    if (["hit", "added"].includes(e.kind) && e.stroke != null) {
      strokes.set(e.stroke, { stroke: e.stroke, time: e.time, label: "第 " + e.stroke + " 拍" });
    }
  }
  const valid = [...strokes.values()].filter(s => s.time <= times.at(-1) + 1e-8);
  for (const s of valid) {
    // The frame containing a fitted sub-frame contact can still be a sample
    // from the previous flight. Browse to the first frame of the new stroke.
    s.frame = Math.min(times.length - 1, lastAtOrBefore(times, s.time - 1e-8, t => t) + 1);
  }
  return valid.sort((a, b) => a.frame - b.frame);
}

export function formatTime(time) {
  if (!Number.isFinite(time)) return "—";
  const ms = Math.round(Math.abs(time) * 1000);
  const minutes = Math.floor(ms / 60000), seconds = Math.floor(ms / 1000) % 60;
  return (time < 0 ? "−" : "") + String(minutes).padStart(2, "0") + ":" +
    String(seconds).padStart(2, "0") + "." + String(ms % 1000).padStart(3, "0");
}

export function validateReplay(replay) {
  if (!replay || !["court", "lab"].includes(replay.space) ||
      !Array.isArray(replay.times) || !replay.times.length ||
      replay.times.some((t, i, a) => !Number.isFinite(t) || t < 0 || (i && t <= a[i - 1]))) {
    throw Error("回放需要明确的坐标系，以及严格递增的原始视频帧时刻 times。");
  }
  if (!Array.isArray(replay.variants) || !replay.variants.length) throw Error("结果未包含算法输出 variants。");
  const ids = new Set();
  for (const v of replay.variants) {
    if (typeof v.id !== "string" || ids.has(v.id)) throw Error("算法标识无效或重复。");
    ids.add(v.id);
    for (const field of ["segments", "intervals", "events", "markers"]) {
      if (!Array.isArray(v[field])) throw Error("算法结果缺少数组 " + field + "。");
    }
    for (const rows of [v.segments, v.intervals]) {
      if (rows.some((s, i) => !Number.isFinite(s.start) || !Number.isFinite(s.end) || s.start > s.end ||
          !(s.quality in qualityLabels) || (i && s.start < rows[i - 1].end - 1e-8))) {
        throw Error("航段或状态区间的时刻、顺序或质量标注无效。");
      }
    }
    for (const s of v.segments) {
      if (!s.points?.length || s.points.some((p, i, a) => !Array.isArray(p) || p.length !== 4 ||
          !p.every(Number.isFinite) || (i && p[0] <= a[i - 1][0]) || p[0] < s.start - 1e-8 || p[0] > s.end + 1e-8)) {
        throw Error("轨迹点必须是同一连续有效区间内的 [源时间, X, Y, Z]。");
      }
      if (s.quality === "missing" || v.intervals.some(r => r.quality === "missing" &&
          r.start < s.end - 1e-8 && r.end > s.start + 1e-8)) throw Error("有效轨迹跨越标记为缺失的时段。");
      const first = videoFrame(replay.times, s.points[0][0]);
      if (s.points.some((p, i) => first + i >= replay.times.length || Math.abs(p[0] - replay.times[first + i]) > 1e-6)) {
        throw Error("轨迹段须按连续源帧提供有效坐标，缺失或被拒绝的帧应分段保存。");
      }
    }
    if (v.events.some(e => !Number.isFinite(e.time) || !(e.kind in eventLabels)) ||
        v.markers.some(m => !Number.isFinite(m.time) || !Array.isArray(m.xyz) ||
          m.xyz.length !== 3 || !m.xyz.every(Number.isFinite))) throw Error("事件时刻或标记坐标无效。");
  }
  return replay;
}

export function verifyMedia(replay, media) {
  if (replay.videoSha256 && replay.videoSha256.toLowerCase() !== media.videoSha256?.toLowerCase()) {
    throw Error("视频 SHA-256 与重建来源不匹配，请选择生成该结果的原始文件。");
  }
  if (media.times?.length !== replay.times.length ||
      replay.times.some((t, i) => Math.abs(t - media.times[i]) > 0.00051)) {
    throw Error("视频帧数或逐帧 PTS 与重建结果不一致，无法同步。");
  }
}
