#!/usr/bin/env python3
"""Spark's CPU provider: a real video from a still, with camera motion.

When no GPU is free — Kaggle queued, ZeroGPU quota spent, Colab out — the Spark
chain still has to hand the user a video instead of a hold. This does that with
nothing but an image model and ffmpeg:

    still  ->  1280x720 frame  ->  slow push-in / pan  ->  4 s mp4

It is honest about what it is: the metadata says `motion: "still+kenburns"`, not
text-to-video. A generated still with a cinematic move reads far better than a
mushy low-res diffusion clip, and it costs no GPU.

    python3 still_motion.py --prompt "a red kite over a green hill" --seconds 4 --out clip.mp4
    python3 still_motion.py --image still.jpg --seconds 4 --out clip.mp4 --move pan_right
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
UA = "SeoraSpark/1.0"

MOVES = {
    # zoompan expressions: z = zoom, x/y = the crop origin
    "push_in": "z='min(1+0.0012*on,1.18)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",
    "pull_out": "z='if(lte(on,1),1.18,max(1.18-0.0012*on,1.0))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",
    "pan_right": "z='1.12':x='(iw-iw/zoom)*on/N':y='ih/2-(ih/zoom/2)'",
    "pan_left": "z='1.12':x='(iw-iw/zoom)*(1-on/N)':y='ih/2-(ih/zoom/2)'",
    "tilt_up": "z='1.12':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*(1-on/N)'",
}


PROVIDERS = [
    # (name, url template, cooldown seconds when it throttles)
    ("pollinations-flux",
     "https://image.pollinations.ai/prompt/%s?width=%d&height=%d&nologo=true&model=flux&seed=%d", 20),
    ("pollinations-turbo",
     "https://image.pollinations.ai/prompt/%s?width=%d&height=%d&nologo=true&model=turbo&seed=%d", 40),
]
_COOLDOWN = {}


def _provider_ready(name, now):
    return _COOLDOWN.get(name, 0) <= now


def generate_still(prompt, width=1280, height=720, seed=None):
    """Keyless still with provider rotation and per-provider cooldowns.

    A throttled provider is skipped until its cooldown expires and the next one
    in the chain is tried straight away, so a second job does not sit behind the
    first job's rate limit. Only when every provider is cooling down does this
    raise, and the loop then releases the job and retries it shortly.
    """
    import time
    seed = seed if seed is not None else abs(hash(prompt)) % 100000
    last = None
    for attempt in range(4):
        ready = [p for p in PROVIDERS if _provider_ready(p[0], time.time())]
        if not ready:
            break
        for name, tmpl, cool in ready:
            url = tmpl % (urllib.parse.quote(prompt), width, height, seed + attempt)
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) < 5000:
                    raise RuntimeError("stub (%d bytes)" % len(data))
            except Exception as ex:
                last = "%s: %s" % (name, str(ex)[:120])
                _COOLDOWN[name] = time.time() + cool
                continue
            path = os.path.join(tempfile.mkdtemp(prefix="sparkstill-"), "still.jpg")
            with open(path, "wb") as fh:
                fh.write(data)
            return path
        time.sleep(min(15 * (attempt + 1), 30))
    raise RuntimeError("every image provider is cooling down (%s)" % (last or "none ready"))


def probe(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json",
                          "-show_format", "-show_streams", path],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
    return {"duration_s": round(float(j.get("format", {}).get("duration") or 0), 3),
            "width": v.get("width"), "height": v.get("height"),
            "fps": v.get("avg_frame_rate"), "codec": v.get("codec_name"),
            "bytes": os.path.getsize(path)}


def render(still, out, seconds=4, fps=24, move="push_in", max_bytes=700_000):
    frames = int(seconds * fps)
    expr = MOVES[move].replace("N", str(frames))
    # the free image tier stamps a watermark in the bottom-right corner: cut the
    # bottom 9% off first, then fill 16:9 from the middle so the stamp is gone
    vf = ("crop=iw:ih*0.91:0:0,"
          "scale=2560:1440:force_original_aspect_ratio=increase,crop=2560:1440,"
          "zoompan=%s:s=1280x720:fps=%d:d=%d" % (expr, fps, frames))
    for crf in (24, 28, 32, 36):
        subprocess.run([FFMPEG, "-y", "-loop", "1", "-i", still, "-vf", vf,
                        "-t", str(seconds), "-c:v", "libx264", "-crf", str(crf),
                        "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out],
                       check=True, capture_output=True)
        if os.path.getsize(out) <= max_bytes:
            break
    return probe(out)


def make(prompt=None, image=None, seconds=4, move="push_in", out="clip.mp4", fps=24):
    still = image or generate_still(prompt)
    info = render(still, out, seconds=seconds, fps=fps, move=move)
    return {"kind": "spark/still-motion/v1", "prompt": prompt, "move": move,
            "motion": "still+kenburns", "video": info,
            "note": "a generated still with camera motion, not text-to-video"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt")
    ap.add_argument("--image")
    ap.add_argument("--seconds", type=float, default=4)
    ap.add_argument("--move", default="push_in", choices=sorted(MOVES))
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--out", default="clip.mp4")
    args = ap.parse_args()
    if not args.prompt and not args.image:
        ap.error("give --prompt or --image")
    meta = make(args.prompt, args.image, args.seconds, args.move, args.out, args.fps)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
