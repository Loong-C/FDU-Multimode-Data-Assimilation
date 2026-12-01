"""Make seekable local browser copies while auditing every presentation timestamp."""
from hashlib import file_digest
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

import imageio_ffmpeg


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check_clock(expected, actual):
    if not expected or len(expected) != len(actual):
        raise ValueError(f"视频与结果帧数不同 ({len(actual)} / {len(expected)})")
    for index, (a, b) in enumerate(zip(expected, actual)):
        if not math.isfinite(a) or not math.isfinite(b) or abs(a - b) > 0.00051:
            raise ValueError(f"第 {index} 帧的原片与结果时钟不匹配 ({b:.6f} / {a:.6f} s)")


def _frame_clock(source, output=None, *, shift=0.0, first_only=False):
    # showinfo reports presentation order, including reordered B frames. Retain
    # integer PTS and the rational time base, rather than relying on printed fps.
    format_name = "avi" if source.suffix.lower() == ".avi" else "mov"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-nostats",
           "-xerror", "-copyts", "-threads", "2", "-protocol_whitelist", "file,pipe",
           "-itsoffset", f"{shift:.9f}", "-f", format_name, "-i", str(source), "-map", "0:v:0",
           "-vf", "showinfo=checksum=0", "-fps_mode", "passthrough"]
    if first_only:
        cmd += ["-frames:v", "1"]
    if output:
        cmd += ["-map", "0:a:0?", "-c:a", "aac", "-b:a", "160k",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "2",
                "-crf", "18", "-preset", "veryfast", "-g", "30",
                "-enc_time_base:v", "filter", "-movflags", "+faststart", str(output)]
    else:
        cmd += ["-an", "-f", "null", "-"]
    try:
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=600)
    except subprocess.TimeoutExpired as error:
        raise ValueError("视频解码或转换超过 10 分钟，请选择较短的回合片段") from error
    log = result.stderr.decode("utf-8", "replace")
    if result.returncode:
        raise ValueError("视频解码或转换失败。 " + log[-800:].strip())
    unit = re.search(r"config in time_base:\s*(\d+)/(\d+)", log)
    frames = re.findall(r"Parsed_showinfo[^\n]*?\bn:\s*(\d+) pts:\s*(-?\d+) pts_time:", log)
    if not unit or not frames:
        raise ValueError("未能读取视频的逐帧时间戳")
    num, den = map(int, unit.groups())
    times = []
    for index, pts in frames:
        time = int(pts) * num / den
        if int(index) != len(times) or (times and time <= times[-1]):
            raise ValueError("原片帧号或显示时间戳不连续递增")
        times.append(time)
    return times


class MediaCache:
    def __init__(self, directory):
        self.directory = Path(directory)
        self._lock = Lock()
        self._keys = {}

    def prepare(self, source, expected_sha=None):
        if not source.is_file():
            raise FileNotFoundError(f"找不到原始录像 {source.name}，请按 docs/stage9a.md 获取相应数据。")
        stat = source.stat()
        stamp = (source.resolve(), stat.st_size, stat.st_mtime_ns)
        # Short rally clips. Serialize conversion and publish only fully
        # decoded, clock-verified files. Cache key is the original bytes.
        with self._lock:
            digest = self._keys.get(stamp) or sha256(source)
            if expected_sha and expected_sha != digest:
                raise ValueError("视频 SHA-256 与重建记录不匹配")
            self._keys[stamp] = digest
            path = self.directory / (digest + ".mp4")
            manifest = path.with_suffix(".pts.json")
            if not manifest.is_file() or not path.is_file():
                self.directory.mkdir(exist_ok=True, parents=True)
                with TemporaryDirectory(dir=self.directory) as temp:
                    movie = Path(temp) / "stream.mp4"
                    # joint_video and the replay format use seconds relative to
                    # the first picture. Shift audio and video together.
                    first = _frame_clock(source, first_only=True)[0]
                    times = _frame_clock(source, movie, shift=-first)
                    if abs(times[0]) > .00051:
                        raise ValueError("无法将首帧对齐到短片时间零点")
                    check_clock(times, _frame_clock(movie))
                    metadata = dict(times=times, sourceFirstPts=first, preparedVideoSha256=sha256(movie))
                    info = Path(temp) / "clock.json"
                    info.write_text(json.dumps(metadata, allow_nan=False), encoding="utf-8")
                    movie.replace(path)
                    info.replace(manifest)
            else:
                metadata = json.loads(manifest.read_text(encoding="utf-8"))
                if "preparedVideoSha256" not in metadata:
                    metadata["preparedVideoSha256"] = sha256(path)
                    with TemporaryDirectory(dir=self.directory) as temp:
                        info = Path(temp) / "clock.json"
                        info.write_text(json.dumps(metadata, allow_nan=False), encoding="utf-8")
                        info.replace(manifest)
        return dict(video=f"/media/{digest}.mp4", videoSha256=digest, **metadata)
