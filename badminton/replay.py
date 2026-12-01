"""Local Stage 9A replay workstation. Run python -m badminton.replay."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Lock, Thread
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from .court import court_wireframe, DOUBLES_HALF_WIDTH, HALF_LENGTH, LINE_WIDTH, NET_DEPTH
from .replay_data import adapt_joint, broadcast_samples
from .replay_media import MediaCache, check_clock
from .replay_nycu import nycu_samples


ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).with_name("replay_web")
WORK = ROOT / "data/work/stage9a"
MAX_VIDEO = 256 * 1024 ** 2
ASSETS = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def native_sample(record, sample_id, label):
    bundle, fit = record["observations"], record["fit"]
    times = bundle["times_s"]
    check_clock(times, fit["times_s"])
    if len(fit["position_m"]) != len(times) or len(fit["frame_status"]) != len(times):
        raise ValueError("重建逐帧记录的长度不一致")
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("重建结果的帧时间必须严格递增")
    variant = adapt_joint(bundle, fit, "joint-video", "Stage 7.5 · 全自动")
    return dict(id=sample_id, match="本地导入", label=label, space="court",
                description="单段 MP4 · 自动相机、球心、球员、视听击球候选与自由飞行拟合",
                times=times, videoSha256=bundle.get("video_sha256"), variants=[variant])


class Library:
    def __init__(self, work=WORK):
        self.work = work
        self.cache = MediaCache(work / "media")
        self.samples = {s["id"]: (s, Path(path)) for s, path in
                        chain(broadcast_samples(include_depth2=True), nycu_samples(include_depth=True))}
        self.jobs = {}
        self.lock = Lock()
        self.worker = BoundedSemaphore(1)
        # Completed local runs can be reopened after restarting the server.
        for record_path in sorted((work / "jobs").glob("*/rally.json")):
            try:
                self.restore(record_path.parent)
            except (ValueError, TypeError, KeyError, OSError, IndexError) as error:
                print(f"跳过无法读取的本地任务 {record_path.parent.name}: {error}", flush=True)

    def restore(self, folder):
        name = read_json(folder / "request.json")["name"]
        sample = native_sample(read_json(folder / "rally.json"), "job-" + folder.name, name)
        source = folder / "input.mp4"
        media = self.cache.prepare(source, sample.get("videoSha256"))
        check_clock(sample["times"], media["times"])
        variant = sample["variants"][0]
        message = "已生成回放，可用区间和算法判定见时间轴。"
        if not variant["segments"]:
            reasons = dict.fromkeys(i["reason"] for i in variant["intervals"])
            message = "未获得可用的三维轨迹。 " + " · ".join(reasons)
        with self.lock:
            self.samples[sample["id"]] = (sample, source)
            self.jobs[folder.name] = dict(id=folder.name, status="complete", message=message, sampleId=sample["id"])

    def catalog(self):
        with self.lock:
            return {"samples": [{**{key: sample[key] for key in ("id", "match", "label", "description", "space")},
                                 "mediaAvailable": path.is_file()}
                                for sample, path in self.samples.values()]}

    def replay(self, sample_id):
        with self.lock:
            entry = self.samples.get(sample_id)
        if entry is None:
            raise LookupError("找不到该回合")
        sample, path = entry
        try:
            media = self.cache.prepare(path, sample.get("videoSha256"))
            check_clock(sample["times"], media["times"])
            return dict(sample, video=media["video"], videoSha256=media["videoSha256"],
                        preparedVideoSha256=media["preparedVideoSha256"],
                        sourceFirstPts=media["sourceFirstPts"])
        except (OSError, ValueError) as error:
            return dict(sample, video=None, videoError=str(error))

    def start_job(self, upload, filename):
        if not self.worker.acquire(blocking=False):
            raise RuntimeError("已有一个重建任务正在处理，请稍后重试。")
        job_id = uuid4().hex
        folder = self.work / "jobs" / job_id
        try:
            folder.mkdir(parents=True)
            upload.replace(folder / "input.mp4")
            (folder / "request.json").write_text(json.dumps({"name": filename}), encoding="utf-8")
            self.set_job(job_id, "queued", "已接收 MP4")
            Thread(target=self.run_job, args=(job_id, folder), daemon=True).start()
        except Exception:
            self.worker.release()
            raise
        return {"id": job_id}

    def set_job(self, key, status, message, **extra):
        with self.lock:
            self.jobs[key] = dict(id=key, status=status, message=message, **extra)

    def run_job(self, key, folder):
        try:
            self.set_job(key, "running", "检查原片逐帧时间戳")
            source = folder / "input.mp4"
            media = self.cache.prepare(source)
            import cv2
            cap = cv2.VideoCapture(str(source))
            try:
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                cap.release()
            if count != len(media["times"]):
                raise ValueError(f"原检测器读取的容器帧数 {count} 与实际可解码的 {len(media['times'])} 帧不同")
            self.set_job(key, "running", "Stage 7.5 正在检测球与球员、估计击球事件并拟合三维轨迹")
            from .joint_video import reconstruct_video
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1):
                reconstruct_video(source, folder)
            # restore checks the detector's actual clock against decoded PTS.
            self.restore(folder)
        except Exception as error:
            self.set_job(key, "failed", f"{type(error).__name__} · {error}")
        finally:
            self.worker.release()


class ReplayHandler(BaseHTTPRequestHandler):
    server_version = "RallyReplay/9A"

    def json(self, data, status=200):
        content = json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def local_request(self):
        # The service accepts file uploads and starts local GPU work. Limit
        # requests to the loopback origin (including DNS rebinding defenses).
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            hosts.update({"127.0.0.1", "localhost"})
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in hosts or (origin and origin not in {"http://" + h for h in hosts}):
            self.json({"error": "仅接受本机回放页面的请求"}, 403)
            return False
        return True

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self.local_request():
            return
        path = urlsplit(self.path).path
        library = self.server.library
        try:
            if path == "/api/catalog":
                self.json(library.catalog())
            elif path == "/api/court":
                self.json(dict(lines={k: v.tolist() for k, v in court_wireframe().items()},
                               line_width=LINE_WIDTH, half_length=HALF_LENGTH,
                               doubles_half_width=DOUBLES_HALF_WIDTH, net_depth=NET_DEPTH))
            elif path.startswith("/api/replay/"):
                self.json(library.replay(unquote(path[len("/api/replay/"):])))
            elif path.startswith("/api/jobs/"):
                with library.lock:
                    job = library.jobs.get(path.split("/")[-1])
                if job is None:
                    raise LookupError("任务不存在或服务已重新启动")
                self.json(job)
            elif re.fullmatch(r"/media/[a-f0-9]{64}\.mp4", path):
                self.file(library.cache.directory / path.split("/")[-1], "video/mp4", ranges=True)
            elif path == "/" or re.fullmatch(r"/[a-zA-Z][\w-]*\.(?:js|css|html)", path):
                asset = WEB / (path[1:] or "index.html")
                self.file(asset, ASSETS[asset.suffix] + "; charset=utf-8")
            elif path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            else:
                raise LookupError("资源不存在")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # A seek or sample change cancels in-flight video ranges.
        except (LookupError, FileNotFoundError) as error:
            self.json({"error": str(error)}, 404)
        except Exception as error:
            self.json({"error": str(error)}, 500)

    def file(self, path, mime, ranges=False):
        with path.open("rb") as stream:
            size = path.stat().st_size
            start, end = 0, size - 1
            requested = self.headers.get("Range") if ranges else None
            if requested:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                if match and any(match.groups()):
                    first, last = match.groups()
                    start = int(first) if first else max(0, size - int(last))
                    end = min(int(last), end) if first and last else end
                else:
                    start = size
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if requested else 200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("X-Content-Type-Options", "nosniff")
            if ranges:
                self.send_header("Accept-Ranges", "bytes")
            if requested:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command != "HEAD":
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    block = stream.read(min(remaining, 256 * 1024))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)

    def do_POST(self):
        if not self.local_request():
            return
        library = self.server.library
        try:
            path = urlsplit(self.path).path
            if path not in {"/api/convert", "/api/media", "/api/jobs"}:
                self.json({"error": "资源不存在"}, 404)
                return
            size = int(self.headers.get("Content-Length", 0))
            limit = 32 * 1024 ** 2 if path == "/api/convert" else MAX_VIDEO
            if size < 1 or size > limit:
                self.json({"error": f"文件为空或超过 {limit >> 20} MiB"}, 413)
                return
            if path == "/api/convert":
                record = json.loads(self.rfile.read(size))
                self.json(native_sample(record, "import", "本地重建结果"))
                return
            library.work.mkdir(exist_ok=True, parents=True)
            with TemporaryDirectory(dir=library.work) as temp:
                upload = Path(temp) / "input.mp4"
                with upload.open("wb") as dest:
                    remaining = size
                    while remaining:
                        block = self.rfile.read(min(remaining, 256 * 1024))
                        if not block:
                            raise ValueError("视频上传中断")
                        dest.write(block)
                        remaining -= len(block)
                if path == "/api/media":
                    self.json(library.cache.prepare(upload))
                else:
                    name = unquote(self.headers.get("X-File-Name", "本地回合"))
                    self.json(library.start_job(upload, Path(name).name[:160]), 202)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except RuntimeError as error:
            self.json({"error": str(error)}, 409)
        except (ValueError, LookupError, TypeError, ArithmeticError) as error:
            self.json({"error": f"输入无效 · {error}"}, 400)
        except Exception as error:
            self.json({"error": str(error)}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), ReplayHandler) as server:
        server.library = Library()
        print(f"羽毛球三维回放  http://127.0.0.1:{server.server_port}/  (Ctrl+C 退出)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
