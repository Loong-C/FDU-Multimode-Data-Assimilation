import { videoFrame } from "./playback.js";

// Replay the archived presentation times when only the research data is available.
// The app switches back to the video's presentation clock as soon as it can decode it.
export class SourceClock {
  constructor(times, onFrame, onPlaying) {
    this.times = times;
    this.onFrame = onFrame;
    this.onPlaying = onPlaying;
    this.time = times[0];
    this.rate = 1;
    this.animation = null;
  }

  get playing() {
    return this.animation !== null;
  }

  currentTime(now = performance.now()) {
    return this.playing ? Math.min(this.times.at(-1), this.time + (now - this.started) * this.rate / 1000) : this.time;
  }

  play() {
    if (this.playing || this.times.length < 2) return;
    if (this.time >= this.times.at(-1)) this.seek(0);
    this.started = performance.now();
    const advance = now => {
      const t = this.currentTime(now);
      this.onFrame(videoFrame(this.times, t));
      if (t >= this.times.at(-1)) this.pause();
      else this.animation = requestAnimationFrame(advance);
    };
    this.animation = requestAnimationFrame(advance);
    this.onPlaying(true);
  }

  pause() {
    if (!this.playing) return;
    this.time = this.currentTime();
    cancelAnimationFrame(this.animation);
    this.animation = null;
    this.onFrame(videoFrame(this.times, this.time));
    this.onPlaying(false);
  }

  seek(index) {
    this.pause();
    this.time = this.times[index];
    this.onFrame(index);
  }

  setRate(rate) {
    this.time = this.currentTime();
    this.started = performance.now();
    this.rate = rate;
  }
}

async function digest(bytes) {
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash), n => n.toString(16).padStart(2, "0")).join("");
}

export async function localVideo(replay, file) {
  const accepted = [replay.videoSha256, replay.preparedVideoSha256]
    .filter(value => typeof value === "string" && /^[a-f0-9]{64}$/i.test(value));
  if (!accepted.length) throw Error("结果缺少视频 SHA-256，无法核对原片。可只载入 JSON 浏览三维轨迹。");
  if (file.size > 256 * 1024 * 1024) throw Error("请选取 256 MiB 以内的回合短片。");
  const hash = await digest(await file.arrayBuffer());
  if (!accepted.some(value => value.toLowerCase() === hash)) {
    throw Error("视频 SHA-256 与结果记录不匹配，请选取对应的原片或已核验的播放副本。");
  }
  if (Math.abs(replay.sourceFirstPts || 0) > 0.00051 && replay.preparedVideoSha256?.toLowerCase() !== hash) {
    throw Error("此原片的首帧 PTS 非零，请关联本地工作台导出的已对齐 MP4 播放副本。");
  }
  return URL.createObjectURL(file);
}

const publisherCopies = new Map();

export async function publisherVideo(replay, signal) {
  const expected = replay.videoSha256?.toLowerCase();
  if (!expected) throw Error("缺少发布方原片的 SHA-256。");
  if (publisherCopies.has(expected)) return publisherCopies.get(expected);
  const response = await fetch(replay.video, { mode: "cors", credentials: "omit", signal });
  if (!response.ok) throw Error("发布方返回 HTTP " + response.status + "。");
  const bytes = await response.arrayBuffer();
  if ((await digest(bytes)) !== expected) throw Error("发布方文件的 SHA-256 与此回合记录不符。");
  signal.throwIfAborted();
  const url = URL.createObjectURL(new Blob([bytes], { type: "video/mp4" }));
  publisherCopies.set(expected, url);
  return url;
}
