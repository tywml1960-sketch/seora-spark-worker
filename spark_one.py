#!/usr/bin/env python3
"""SeoraAI — Spark One analysis worker.

Takes a video, pulls frames out of it, sends them to the site's spark-one route
(the vision chain: Workers AI qwen3.8-27b, then whatever the fleet falls back
to), and returns one structured report. No GPU: frame extraction is ffmpeg and
the vision call is one HTTP POST, so this runs on any free CPU box.

    python3 spark_one.py --file clip.mp4 --out report.json
    python3 spark_one.py --file clip.mp4 --frames 6 --backend none
    python3 spark_one.py --file clip.mp4 --upload-id <queue job id>

Auth: x-video-worker-key (the same key the render worker uses; the route scopes
it to spark-one and spark-zero). SEORA_SPARK_TOKEN is sent as x-spark-service
too when it is set.

The report is honest about what it could not see: when the vision call fails,
every frame carries `vision: "unavailable"` with the reason instead of a
made-up description.
"""

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

SITE = os.environ.get("SEORA_BASE", "https://seoraai.tyw-m-l1960.workers.dev").rstrip("/")
KEY = os.environ.get("SEORA_WORKER_KEY", "")
SPARK_TOKEN = os.environ.get("SEORA_SPARK_TOKEN", "")
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
UA = "SeoraSparkOne/1.0"  # Cloudflare rejects the default urllib agent with a 403

PROMPT = (
    "You are analysing frames of one video, in order. For each frame list every element you can "
    "actually see: subjects, their positions, the setting, lighting, colours, camera angle "
    "(eye level / low / high / aerial / close-up / wide) and motion blur. Then give one overall "
    "summary of the clip. Be concrete and short; if something is unclear, say unclear."
)


def _post(url, payload, timeout=300, headers=None):
    h = {"User-Agent": UA, "Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def probe(path):
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
        capture_output=True, text=True, check=True,
    ).stdout
    j = json.loads(out)
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    return {
        "duration_s": round(float(j.get("format", {}).get("duration") or 0), 3),
        "width": v.get("width"),
        "height": v.get("height"),
        "fps": round(fps, 3),
        "codec": v.get("codec_name"),
        "frames": int(v.get("nb_frames") or 0) or None,
    }


def scenes(path, threshold=0.3):
    """Shot boundaries ffmpeg itself detects, in seconds."""
    out = subprocess.run(
        [FFMPEG, "-i", path, "-filter:v", "select='gt(scene,%s)',showinfo" % threshold, "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    marks = []
    for line in out.splitlines():
        if "pts_time:" in line:
            try:
                marks.append(round(float(line.split("pts_time:")[1].split()[0]), 3))
            except (IndexError, ValueError):
                pass
    return marks[:40]


def extract(path, count, workdir, meta):
    dur = meta["duration_s"] or 1.0
    step = max(dur / float(count), 0.05)
    frames = []
    for i in range(count):
        t = min(round(i * step, 3), max(dur - 0.05, 0))
        out = os.path.join(workdir, "f%02d_%.2fs.jpg" % (i, t))
        subprocess.run(
            [FFMPEG, "-y", "-ss", str(t), "-i", path, "-frames:v", "1",
             "-vf", "scale='min(768,iw)':-2", "-q:v", "4", out],
            capture_output=True,
        )
        if os.path.exists(out) and os.path.getsize(out) > 1000:
            frames.append({"index": i, "t_s": t, "path": out, "bytes": os.path.getsize(out)})
    return frames


def vision_site(frames, prompt):
    """One call with every frame: the route parses them together and returns the report."""
    if not KEY and not SPARK_TOKEN:
        raise RuntimeError("no worker key or spark token (auth)")
    uris = ["data:image/jpeg;base64," + base64.b64encode(open(f["path"], "rb").read()).decode()
            for f in frames]
    headers = {"x-video-worker-key": KEY}
    if SPARK_TOKEN:
        headers["x-spark-service"] = SPARK_TOKEN
    r = _post(SITE + "/api/spark?service=spark-one", {"frames": uris, "prompt": prompt}, headers=headers)
    if r.get("status") != "ok":
        raise RuntimeError("held: " + json.dumps(r.get("attempts") or r)[:200])
    return r


def analyse(path, frames_wanted=6, backend="site", workdir=None):
    own = workdir is None
    workdir = workdir or tempfile.mkdtemp(prefix="sparkone-")
    meta = probe(path)
    shots = scenes(path)
    frames = extract(path, frames_wanted, workdir, meta)

    report = {
        "kind": "spark-one/analysis/v1",
        "file": os.path.basename(path),
        "video": meta,
        "shots_s": shots,
        "frame_count": len(frames),
        "frame_times_s": [f["t_s"] for f in frames],
        "vision_backend": backend,
    }

    if backend == "none":
        report["vision"] = {"state": "skipped", "reason": "--backend none"}
    else:
        try:
            r = vision_site(frames, PROMPT)
            report["vision"] = {
                "state": "ok",
                "provider": r.get("provider"),
                "parsed_frames": r.get("parsed_frames"),
                "frames_sent": r.get("frames"),
            }
            report["analysis"] = r.get("report")
        except Exception as ex:
            report["vision"] = {"state": "unavailable",
                                "reason": "%s: %s" % (type(ex).__name__, str(ex)[:300])}

    report["limits"] = {
        "3d_camera": "not produced: reconstructing 3D camera motion and re-simulating it needs a "
                     "reconstruction model and a renderer, which no free tier provides",
        "angles": "described per frame by the vision model, not measured in 3D",
    }
    if own:
        report["_workdir"] = workdir
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--backend", default="site", choices=["site", "none"])
    ap.add_argument("--out", default="-")
    ap.add_argument("--upload-id", help="post the report to the site queue as this job id")
    args = ap.parse_args()

    rep = analyse(args.file, args.frames, args.backend)
    text = json.dumps(rep, ensure_ascii=False, indent=2)
    if args.out == "-":
        print(text)
    else:
        with open(args.out, "w") as fh:
            fh.write(text)
        print("wrote", args.out, len(text), "bytes")

    if args.upload_id:
        b64 = base64.b64encode(text.encode()).decode()
        print("upload:", _post(SITE + "/api/video-worker",
                               {"op": "result", "id": args.upload_id, "ok": True, "b64": b64},
                               headers={"x-video-worker-key": KEY}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
