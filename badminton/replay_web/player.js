import { ReplayScene } from "./scene.js";
import { eventLabels, formatTime, inspectFrame, qualityLabels, strokeList, validateReplay, verifyMedia, videoFrame } from "./playback.js";
import { SourceClock, localVideo, publisherVideo } from "./site-playback.js";

const $ = id => document.getElementById(id);
const hosted = document.documentElement.dataset.site === "true";
const localSamples = new Map();
const linkedMedia = new Map();
let catalog = [], court, replay, primary, comparison, strokes = [], media = $("video");
let loadSerial = 0, mediaReady = false, frame = -1, requestedFrame = null, jobRunning = false;
let pendingDuration = null;
let sourceClock = null;
let publisherRequest = null;
const scene = new ReplayScene($("scene"), () => { $("view").value = "free"; });
const defaultEvents = ["hit", "terminal", "added"];
const modeLabels = { assisted: "人工辅助", automatic: "完全自动", auto: "完全自动", reference: "双机位参考" };
let shownEvents = new Set(defaultEvents);

function option(value, label) {
  return new Option(label, value);
}

function inform(message = "") {
  $("notice").textContent = message;
  $("notice").hidden = !message;
}

async function json(url, init) {
  const response = await fetch(url, init);
  let result;
  try { result = await response.json(); }
  catch { throw Error("服务返回无效响应（HTTP " + response.status + "）。"); }
  if (!response.ok) throw Error(result.error || result.message || "请求失败（HTTP " + response.status + "）。");
  return result;
}

async function refreshCatalog() {
  const data = await json(hosted ? "./data/catalog.json" : "/api/catalog");
  catalog = [...data.samples, ...[...localSamples.values()].filter(s => !data.samples.some(d => d.id === s.id))];
  const matches = [...new Set(catalog.map(s => s.match))];
  $("match").replaceChildren(...matches.map(m => option(m, m)));
}

function populateRallies(match) {
  const samples = catalog.filter(s => s.match === match);
  $("rally").replaceChildren(...samples.map(s => option(s.id, s.label)));
  return samples;
}

function mediaMessage(message = "", allowRelink = false) {
  $("media-message").textContent = message;
  $("media-cover").hidden = !message;
  $("relink-label").hidden = !allowRelink;
}

function setTransport(enabled) {
  for (const id of ["play", "seek", "previous-frame", "next-frame", "rate", "shot", "previous-shot", "next-shot", "sound"]) {
    $(id).disabled = !enabled;
  }
  if (sourceClock) $("sound").disabled = true;
  if (enabled) updateNavigation();
}

function updateNavigation() {
  const index = requestedFrame ?? frame;
  $("previous-frame").disabled = !mediaReady || index <= 0;
  $("next-frame").disabled = !mediaReady || index >= replay.times.length - 1;
  $("previous-shot").disabled = !mediaReady || !strokes.some(s => s.frame < index);
  $("next-shot").disabled = !mediaReady || !strokes.some(s => s.frame > index);
  $("shot").disabled = !mediaReady || !strokes.length;
}

function describe(value) {
  if (!value) return "";
  if (Array.isArray(value)) return value.map(describe).join(" · ");
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function updateSources() {
  const sources = [$("rally").selectedOptions[0]?.text, replay.description].filter(Boolean);
  if (replay.mediaSource) sources.push(replay.mediaSource);
  for (const v of [primary, comparison].filter(Boolean)) {
    const mode = modeLabels[v.mode] || describe(v.mode);
    sources.push([v.label, mode, describe(v.input), describe(v.source)].filter(Boolean).join("　·　"));
    if (v.playersSource) sources.push("球员位置　" + v.playersSource);
    if (v.issues?.length) sources.push("整回合诊断　" + describe(v.issues));
  }
  if (primary.events.some(e => e.id === "reviewed-end")) {
    sources.push("回合终止行同时列出模型估计与原片复核时刻，逐事件记录保留各自来源。");
  }
  $("source-info").replaceChildren(...sources.map(s => {
    const p = document.createElement("p"); p.textContent = s; return p;
  }));
  if (!hosted) {
    const button = document.createElement("button");
    button.className = "plain-button";
    button.textContent = "下载回放 JSON";
    button.onclick = () => {
      const { video, videoError, ...data } = replay;
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: "application/json" }));
      link.download = data.id + ".json";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 5000);
    };
    $("source-info").append(button);
    if (replay.video && replay.preparedVideoSha256) {
      const link = document.createElement("a");
      link.href = replay.video;
      link.download = replay.id + ".mp4";
      link.textContent = "下载已对齐的 MP4 播放副本";
      $("source-info").append("　", link);
    }
  }
}

function inClip(time) {
  return time >= replay.times[0] - 0.00051 && time <= clipEnd() + 0.00051;
}

function clipEnd() {
  return Number.isFinite(pendingDuration) ? pendingDuration : replay.times.at(-1);
}

function percent(time) {
  const first = replay.times[0], duration = clipEnd() - first;
  return duration > 0 ? Math.max(0, Math.min(100, (time - first) / duration * 100)) : 0;
}

function drawEvents() {
  const filters = $("filters"), tracks = $("event-track"), list = $("event-list");
  filters.replaceChildren(); tracks.replaceChildren(); list.replaceChildren();
  const visible = primary.events.filter(e => shownEvents.has(e.kind)).sort((a, b) => a.time - b.time);
  for (const [kind, name] of Object.entries(eventLabels)) {
    const count = primary.events.filter(e => e.kind === kind).length;
    if (!count) continue;
    const label = document.createElement("label"), check = document.createElement("input");
    label.dataset.kind = kind;
    check.type = "checkbox"; check.checked = shownEvents.has(kind);
    check.addEventListener("change", () => {
      if (check.checked) shownEvents.add(kind);
      else shownEvents.delete(kind);
      drawEvents();
      filters.querySelector('[data-kind="' + kind + '"] input')?.focus();
    });
    label.append(check, document.createElement("i"), name + " " + count);
    filters.append(label);
    if (!check.checked) continue;
    const row = document.createElement("div");
    row.className = "event-row"; row.dataset.kind = kind; row.setAttribute("aria-label", name);
    for (const e of visible.filter(e => e.kind === kind && inClip(e.time))) {
      const button = document.createElement("button");
      button.style.left = percent(e.time) + "%";
      button.title = [formatTime(e.time), e.label, describe(e.source)].filter(Boolean).join(" · ");
      button.setAttribute("aria-label", button.title);
      button.disabled = !mediaReady;
      button.addEventListener("click", () => seekTime(e.time));
      row.append(button);
    }
    tracks.append(row);
  }
  if (!primary.events.length) filters.textContent = "此结果未记录击球或终止事件";
  for (const e of visible) {
    const button = document.createElement("button"), clock = document.createElement("time"), name = document.createElement("span");
    clock.textContent = formatTime(e.time);
    name.textContent = [e.label || eventLabels[e.kind], describe(e.source), inClip(e.time) ? "" : "时刻超出录像"].filter(Boolean).join(" · ");
    button.append(clock, name);
    button.disabled = !mediaReady || !inClip(e.time);
    button.addEventListener("click", () => seekTime(e.time)); list.append(button);
  }
  $("event-count").textContent = visible.length + " / " + primary.events.length;
}

function updateScale() {
  const start = replay.times[0], end = clipEnd();
  $("seek").min = start; $("seek").max = end; $("duration").textContent = formatTime(end);
  $("ticks").replaceChildren(...Array.from({ length: 5 }, (_, i) => {
    const tick = document.createElement("span");
    tick.textContent = formatTime(start + (end - start) * i / 4);
    return tick;
  }));
  drawEvents();
}

function drawFrame(index) {
  frame = index;
  const time = index >= 0 ? replay.times[index] : NaN;
  const p = inspectFrame(primary, time), c = inspectFrame(comparison, time);
  const status = p.interval || p.active;
  const competing = primary?.competingDepthRanges?.[index];
  const hasRange = competing?.length === 3 && competing.every(Number.isFinite);
  const originalQuality = status?.quality || "missing";
  const quality = hasRange && competing[2] >= 0.2 && originalQuality === "normal" ? "uncertain" : originalQuality;
  $("quality").textContent = index < 0 ? "等待视频帧" : qualityLabels[quality];
  $("quality").dataset.quality = index < 0 ? "" : quality;
  $("reason").textContent = index < 0 ? "" : status?.reason || "此帧未提供可用三维坐标";
  if (hasRange) {
    $("reason").textContent += " · 两个可行解的相机距离 " + competing[0].toFixed(2) + "–" +
      competing[1].toFixed(2) + " m，两解相距 " + competing[2].toFixed(2) + " m";
  }
  $("speed").textContent = Number.isFinite(p.speed) ? p.speed.toFixed(1) : "—";
  $("height").textContent = p.position ? p.position[2].toFixed(2) : "—";
  $("xyz").textContent = p.position ? p.position.map(x => x.toFixed(2)).join(", ") : "—";
  $("clock").textContent = formatTime(time);
  $("current-frame").textContent = index >= 0 ? "源帧 " + index + " / " + (replay.times.length - 1) : "—";
  $("seek").value = index >= 0 ? time : replay.times[0];
  $("seek").setAttribute("aria-valuetext", formatTime(time));
  $("event-track").style.setProperty("--pos", (index >= 0 ? percent(time) : 0) + "%");
  $("shot").value = String(status?.stroke ?? p.active?.stroke ?? p.active?.shot ?? "");
  $("compare-status").hidden = !comparison || index < 0;
  if (comparison && index >= 0) {
    const state = c.interval || c.active;
    $("compare-status").textContent = "对比 · " + qualityLabels[state?.quality || "missing"] + (state?.reason ? "　" + state.reason : "");
  }
  scene.render({ time, frame: index, primary, comparison, mode: $("mode").value, color: $("color").value,
    markers: $("markers").checked, active: p.active ?? null, compActive: c.active ?? null,
    position: p.position ?? null, compPosition: c.position ?? null });
  if (mediaReady) updateNavigation();
}

function loadVariants(reset = false) {
  const name = v => {
    const mode = modeLabels[v.mode];
    return mode && !v.label?.includes(mode) && !(v.mode === "automatic" && v.label?.includes("自动"))
      ? [v.label, mode].filter(Boolean).join(" · ") : v.label || v.id;
  };
  if (reset) {
    $("variant").replaceChildren(...replay.variants.map(v => option(v.id, name(v))));
    $("compare").replaceChildren();
  }
  primary = replay.variants.find(v => v.id === $("variant").value);
  const previous = $("compare").value, others = replay.variants.filter(v => v !== primary);
  $("compare").replaceChildren(option("", others.length ? "不叠加" : "无对齐结果"), ...others.map(v => option(v.id, name(v))));
  $("compare").value = others.some(v => v.id === previous) ? previous : "";
  $("compare").disabled = others.length === 0;
  comparison = others.find(v => v.id === $("compare").value) || null;
  $("compare-legend").hidden = !comparison;
  const cameraChoice = $("view").querySelector('[value="camera"]');
  cameraChoice.textContent = primary.camera?.center_world_m ?
    (replay.space === "lab" ? "左侧实验机位" : "比赛机位") : "近似机位（无标定）";
  strokes = strokeList(primary, replay.times);
  $("shot").replaceChildren(option("", "击球片段"), ...strokes.map(s => option(s.stroke, s.label || "第 " + s.stroke + " 拍")));
  updateSources();
  updateScale();
  drawFrame(frame);
}

// Keep one callback chain on the active element. The browser supplies the
// decoded presentation timestamp, including when frames drop in slow decode.
function setPlaying(playing) {
  $("play").classList.toggle("playing", playing);
  $("play").setAttribute("aria-label", playing ? "暂停" : "播放");
}

function useSourceClock(message) {
  if (!sourceClock) {
    sourceClock = new SourceClock(replay.times, i => {
      if (i !== frame) drawFrame(i);
    }, setPlaying);
    sourceClock.setRate(Number($("rate").value));
    sourceClock.seek(Math.max(0, frame));
    setPlaying(false);
  }
  pendingDuration = null;
  mediaReady = true;
  setTransport(true);
  updateScale();
  $("media-info").textContent = "仅三维回放";
  mediaMessage(message, true);
}

function connectVideo(url) {
  const v = media;
  let seekLock = null;
  if (hosted) {
    useSourceClock(url ? "正在读取录像，三维轨迹可先行播放。" :
      "按原始帧时刻回放三维轨迹。关联对应录像后可同步观看。");
    if (!url) return;
  } else if (!url) {
    mediaMessage(replay.videoError || "本地未找到对应的原始录像。", true);
    return;
  }
  const capture = () => {
    if (v !== media) return;
    if (v.requestVideoFrameCallback) {
      v.requestVideoFrameCallback((_, metadata) => {
        if (v !== media) return;
        if (mediaReady && !sourceClock && !v.seeking) {
          const presented = videoFrame(replay.times, metadata.mediaTime);
          // pause() can precede the callback for the last composited frame.
          // Honour it unless a newer paused seek has already selected a frame.
          if (!v.paused || (requestedFrame ?? seekLock ?? presented) === presented) drawFrame(presented);
        }
        capture();
      });
    } else {
      requestAnimationFrame(() => {
        if (v !== media) return;
        if (mediaReady && !sourceClock && !v.seeking && !v.paused) {
          const next = videoFrame(replay.times, v.currentTime);
          if (next !== frame) drawFrame(next);
        }
        capture();
      });
    }
  };
  const active = fn => () => { if (media === v) fn(); };
  v.addEventListener("loadeddata", active(() => {
    const last = replay.times.at(-1);
    if (!Number.isFinite(v.duration) || v.duration < last - .00051) {
      const message = "录像时长不能覆盖结果的源时间戳，无法同步。";
      if (hosted) useSourceClock(message);
      else mediaMessage(message, true);
      return;
    }
    const resume = sourceClock?.playing;
    sourceClock?.pause();
    sourceClock = null;
    const initialFrame = Math.max(0, frame);
    pendingDuration = v.duration;
    mediaReady = true; v.playbackRate = Number($("rate").value);
    $("media-info").textContent = v.videoWidth + " × " + v.videoHeight;
    mediaMessage();
    updateScale();
    setTransport(true);
    if (initialFrame > 0 || replay.times[0] > .00051) seekTime(replay.times[initialFrame], initialFrame);
    else drawFrame(videoFrame(replay.times, v.currentTime));
    if (resume && initialFrame < replay.times.length - 1) v.play().catch(() => setPlaying(false));
  }), { once: true });
  v.addEventListener("error", active(() => {
    if (hosted) {
      useSourceClock("录像暂时无法读取或浏览器不支持其编码。可继续三维回放，或关联已核验的 H.264 播放副本。");
      return;
    }
    mediaReady = false; setTransport(false); drawFrame(-1); drawEvents();
    mediaMessage("无法解码或读取原始录像" + (v.error?.message ? " · " + v.error.message : "") + "。", true);
  }));
  v.addEventListener("seeked", active(() => {
    if (!mediaReady || sourceClock || v.seeking) return;
    seekLock = videoFrame(replay.times, v.currentTime);
    requestedFrame = null;
    drawFrame(seekLock);
  }));
  for (const event of ["play", "pause", "ended"]) v.addEventListener(event, active(() => {
    if (sourceClock) return;
    if (event === "play") seekLock = null;
    setPlaying(!v.paused);
    if (event === "ended" && mediaReady) drawFrame(replay.times.length - 1);
  }));
  v.addEventListener("volumechange", active(() => {
    $("sound").setAttribute("aria-pressed", String(v.muted));
    $("sound").textContent = v.muted ? "取消静音" : "静音";
  }));
  v.src = url; v.load(); capture();
}

function replaceVideo() {
  publisherRequest?.abort();
  publisherRequest = null;
  sourceClock?.pause();
  sourceClock = null;
  // Events from a delayed seek or a previous source cannot mutate a new replay.
  const old = media, fresh = document.createElement("video");
  fresh.id = "video"; fresh.playsInline = true; fresh.preload = "auto"; fresh.muted = old.muted;
  fresh.setAttribute("aria-label", "原始比赛视频");
  media = fresh; old.pause(); old.replaceWith(fresh); old.removeAttribute("src"); old.load();
  mediaReady = false; requestedFrame = null; frame = -1; pendingDuration = null;
  $("play").classList.remove("playing"); $("play").setAttribute("aria-label", "播放");
  $("media-info").textContent = ""; $("current-frame").textContent = "—";
  setTransport(false);
}

async function openSample(id) {
  const serial = ++loadSerial;
  replaceVideo(); replay = null; primary = comparison = null;
  $("scene").style.visibility = "hidden"; mediaMessage("正在载入录像…"); inform();
  try {
    const sample = localSamples.get(id) || await json(hosted ?
      "./data/replay/" + encodeURIComponent(id) + ".json" : "/api/replay/" + encodeURIComponent(id));
    if (serial !== loadSerial) return;
    replay = validateReplay({ ...sample, ...linkedMedia.get(id) });
    shownEvents = new Set(defaultEvents);
    $("scene-title").textContent = replay.space === "lab" ? "三维实验空间" : "三维球场";
    $("space-label").textContent = replay.space === "lab" ? "实验室坐标 · 米" : "球场坐标 · 米";
    $("height-heading").textContent = replay.space === "lab" ? "实验室 Z" : "离地高度";
    $("view").querySelector('[value="baseline"]').disabled = replay.space === "lab";
    $("view").value = "camera";
    scene.load(replay, court); $("scene").style.visibility = "";
    loadVariants(true); scene.setView("camera");
    if (hosted && replay.video?.startsWith("https://")) {
      useSourceClock("正在从发布方读取录像并核对 SHA-256，三维轨迹可先行播放。");
      const request = new AbortController();
      publisherRequest = request;
      try {
        const url = await publisherVideo(replay, request.signal);
        if (serial === loadSerial && !request.signal.aborted) connectVideo(url);
      } catch (error) {
        if (serial === loadSerial && !request.signal.aborted) {
          useSourceClock("发布方录像暂不可用。可继续三维回放或关联本地原片。" + error.message);
        }
      }
    } else {
      connectVideo(replay.video);
    }
  } catch (error) {
    if (serial !== loadSerial) return;
    inform(error.message); mediaMessage("此回放未能载入。");
    $("source-info").replaceChildren(); $("event-track").replaceChildren(); $("event-list").replaceChildren(); $("filters").replaceChildren();
    $("quality").textContent = "载入失败"; $("reason").textContent = error.message;
    for (const id of ["clock", "duration", "speed", "height", "xyz", "event-count"]) $(id).textContent = "—";
  }
}

function seekTime(time, frameIndex) {
  if (!mediaReady || !Number.isFinite(time)) return;
  const index = frameIndex ?? videoFrame(replay.times, time);
  if (sourceClock) {
    sourceClock.seek(index);
    return;
  }
  media.pause();
  requestedFrame = index;
  // Seek into the target source frame, avoiding container timestamp rounding.
  const start = replay.times[index], next = replay.times[index + 1] ?? clipEnd();
  const target = Math.max(start + Math.min(.001, Math.max(0, next - start) / 2), Math.min(time, next - .00052));
  const at = Math.min(Math.max(replay.times[0], target), Math.max(start, clipEnd() - .00001));
  if (Math.abs(at - media.currentTime) < .000001 && !media.seeking) {
    requestedFrame = null; drawFrame(index);
  } else media.currentTime = at;
  updateNavigation();
}

async function togglePlay() {
  if (!mediaReady) return;
  if (sourceClock) {
    if (sourceClock.playing) sourceClock.pause();
    else sourceClock.play();
    return;
  }
  if (!media.paused) { media.pause(); return; }
  if (media.ended || frame === replay.times.length - 1) media.currentTime = replay.times[0];
  try { await media.play(); }
  catch (error) { if (error.name !== "AbortError") inform("播放失败 · " + error.message); }
}

function step(direction) {
  if (!mediaReady) return;
  const i = Math.max(0, Math.min(replay.times.length - 1, (requestedFrame ?? frame) + direction));
  seekTime(replay.times[i], i);
}

function moveStroke(direction) {
  if (!mediaReady) return;
  const current = requestedFrame ?? frame, shots = direction < 0 ? [...strokes].reverse() : strokes;
  const target = shots.find(s => (s.frame - current) * direction > 0);
  if (target) seekTime(replay.times[target.frame], target.frame);
}

$("match").onchange = () => { const [s] = populateRallies($("match").value); if (s) openSample(s.id); };
$("rally").onchange = () => openSample($("rally").value);
$("variant").onchange = () => { if (replay) { loadVariants(); scene.setView($("view").value); } };
$("compare").onchange = () => { if (replay) loadVariants(); };
$("view").onchange = () => scene.setView($("view").value);
for (const id of ["mode", "color", "markers"]) $(id).onchange = () => {
  $("marker-legend").hidden = !$("markers").checked;
  $("speed-legend").hidden = $("color").value !== "speed";
  if (replay) drawFrame(frame);
};
$("play").onclick = togglePlay; $("sound").onclick = () => { media.muted = !media.muted; };
$("previous-frame").onclick = () => step(-1); $("next-frame").onclick = () => step(1);
$("previous-shot").onclick = () => moveStroke(-1); $("next-shot").onclick = () => moveStroke(1);
$("shot").onchange = () => {
  const s = strokes.find(s => String(s.stroke) === $("shot").value);
  if (s) seekTime(replay.times[s.frame], s.frame);
};
$("rate").onchange = () => {
  const rate = Number($("rate").value);
  media.playbackRate = rate;
  sourceClock?.setRate(rate);
};
$("seek").oninput = () => seekTime(Number($("seek").value));
document.addEventListener("keydown", event => {
  if ($("import-dialog").open || event.target.closest("button,select,input,textarea,summary,[contenteditable]") ||
      event.ctrlKey || event.altKey || event.metaKey || !mediaReady) return;
  if (![" ", "ArrowLeft", "ArrowRight"].includes(event.key)) return;
  event.preventDefault();
  if (event.key === " ") togglePlay();
  else step(event.key === "ArrowLeft" ? -1 : 1);
});

async function uploadMedia(file) {
  return json("/api/media", { method: "POST", headers: { "Content-Type": "video/mp4", "X-File-Name": encodeURIComponent(file.name) }, body: file });
}

$("relink").onchange = async () => {
  const file = $("relink").files[0], current = replay, serial = loadSerial;
  if (!file || !current) return;
  mediaMessage(hosted ? "正在核对本地录像 SHA-256…" : "正在读取并核对原片时间戳…");
  try {
    if (hosted) {
      const url = await localVideo(current, file);
      if (serial !== loadSerial) { URL.revokeObjectURL(url); return; }
      const previous = linkedMedia.get(current.id);
      linkedMedia.set(current.id, { video: url });
      const index = Math.max(0, frame), playing = sourceClock?.playing;
      replaceVideo();
      connectVideo(url);
      sourceClock.seek(index);
      if (playing) sourceClock.play();
      if (previous) URL.revokeObjectURL(previous.video);
      return;
    }
    const result = await uploadMedia(file);
    if (serial !== loadSerial) return;
    verifyMedia(current, result);
    linkedMedia.set(current.id, { video: result.video, videoSha256: result.videoSha256,
      preparedVideoSha256: result.preparedVideoSha256, sourceFirstPts: result.sourceFirstPts });
    await openSample(current.id);
  } catch (error) { if (serial === loadSerial) mediaMessage(error.message, true); }
  finally { $("relink").value = ""; }
};

let rawMode = false;
function setImportMode(raw) {
  rawMode = raw; $("json-label").hidden = raw; $("import-json").required = !raw;
  $("tab-result").classList.toggle("selected", !raw); $("tab-raw").classList.toggle("selected", raw);
  $("tab-result").setAttribute("aria-pressed", String(!raw)); $("tab-raw").setAttribute("aria-pressed", String(raw));
  if (hosted) {
    $("import-video").parentElement.hidden = raw;
    $("import-video").required = false;
    $("import-submit").hidden = raw;
    $("import-hint").textContent = raw ?
      "在实验仓库运行 python -m badminton.replay，打开本地工作台，选择「从视频自动重建」。完成后可在「样本与算法来源」下载回放 JSON，再到本站打开。" :
      "选择从本地工作台导出的回放 JSON。可同时关联原片或已核验的播放副本，文件只在本页读取。";
  } else {
    $("import-hint").textContent = raw ? "选取单个稳定机位的比赛短片。服务将在本机运行 Stage 7.5 自动重建，耗时取决于视频和设备。" :
      "选择原始 MP4 及对应的回放 JSON，或 joint_video 输出的 rally.json。";
  }
  $("import-submit").textContent = raw ? "开始重建" : "载入回放";
  $("job-status").textContent = "";
}

function busyImport(busy) {
  jobRunning = busy;
  for (const id of ["import-submit", "tab-raw", "tab-result", "import-video", "import-json"]) $(id).disabled = busy;
  $("open-import").textContent = busy ? "查看处理进度" : "导入视频与结果";
}

$("open-import").onclick = () => { media.pause(); sourceClock?.pause(); $("import-dialog").showModal(); };
$("close-import").onclick = () => $("import-dialog").close();
$("tab-raw").onclick = () => setImportMode(true); $("tab-result").onclick = () => setImportMode(false);

async function importResult(file, inputJson) {
  $("job-status").textContent = "正在读取重建结果…";
  let result;
  try { result = JSON.parse(await inputJson.text()); }
  catch { throw Error("无法解析 JSON 文件。"); }
  if (result?.observations && result.fit) {
    if (hosted) throw Error("请选择统一回放 JSON。可在本地工作台载入 rally.json 后从「样本与算法来源」下载。");
    result = await json("/api/convert", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(result) });
    result.label = file.name;
  }
  validateReplay(result);
  let video = null;
  if (hosted) {
    if (file) {
      $("job-status").textContent = "正在核对本地视频 SHA-256…";
      video = await localVideo(result, file);
    }
  } else {
    $("job-status").textContent = "正在读取原片并核验逐帧时间戳…";
    const uploaded = await uploadMedia(file);
    verifyMedia(result, uploaded);
    video = uploaded.video;
    result.videoSha256 = uploaded.videoSha256;
    result.preparedVideoSha256 = uploaded.preparedVideoSha256;
    result.sourceFirstPts = uploaded.sourceFirstPts;
  }
  const id = "local-" + crypto.randomUUID();
  const sample = { ...result, id, match: "本地导入", label: result.label || file?.name || inputJson.name, video };
  localSamples.set(id, sample);
  return id;
}

async function reconstruct(file) {
  $("job-status").textContent = "正在提交原始视频…";
  const job = await json("/api/jobs", {
    method: "POST", headers: { "Content-Type": "video/mp4", "X-File-Name": encodeURIComponent(file.name) }, body: file
  });
  while (true) {
    const state = await json("/api/jobs/" + encodeURIComponent(job.id));
    if (state.status === "failed") throw Error(state.error || state.message || "重建失败。");
    if (state.status === "complete") return state;
    if (!["queued", "running"].includes(state.status)) throw Error("无法识别的处理状态：" + state.status);
    $("job-status").textContent = (state.status === "queued" ? "已排队" : "处理中") + (state.message ? " · " + state.message : "…");
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
}

$("import-form").onsubmit = async event => {
  event.preventDefault();
  if (jobRunning || (hosted && rawMode)) return;
  const file = $("import-video").files[0], inputJson = $("import-json").files[0];
  busyImport(true);
  try {
    const job = rawMode ? await reconstruct(file) : null;
    const id = job ? job.sampleId : await importResult(file, inputJson);
    await refreshCatalog();
    const sample = catalog.find(s => s.id === id);
    if (!sample) throw Error("已处理，未找到可载入的回放结果。");
    $("match").value = sample.match; populateRallies(sample.match); $("rally").value = id;
    await openSample(id);
    if (job?.message && replay?.id === id) inform(job.message);
    $("job-status").textContent = "处理完成"; $("import-dialog").close();
  } catch (error) {
    $("job-status").textContent = "处理失败 · " + error.message;
    if (!$("import-dialog").open) inform($("job-status").textContent);
  } finally { busyImport(false); }
};

async function start() {
  setTransport(false);
  if (hosted) {
    $("tab-raw").textContent = "本机自动重建";
    $("import-title").textContent = "打开本地回放";
    $("import-video").parentElement.firstChild.textContent = "关联视频（可选）";
    $("relink-label").firstChild.textContent = "关联本地录像";
    $("relink").accept = $("import-video").accept = "video/*,.avi,.mp4";
    setImportMode(false);
  }
  try {
    [court] = await Promise.all([json(hosted ? "./data/court.json" : "/api/court"), refreshCatalog()]);
    if (!catalog.length) { mediaMessage("未找到演示录像，可从右上角导入本地结果。"); return; }
    const sample = catalog.find(s => s.mediaAvailable !== false) || catalog[0];
    $("match").value = sample.match;
    populateRallies(sample.match);
    $("rally").value = sample.id;
    await openSample(sample.id);
  } catch (error) { inform(error.message); mediaMessage("回放服务未就绪。"); }
}
start();
