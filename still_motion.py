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
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
UA = "SeoraSpark/1.0"

# Eased motion: zoompan's linear default starts and stops abruptly, which reads as
# a slideshow. These use a cosine ease (slow in, slow out) so the move feels shot
# rather than stepped. N is replaced with the frame count at render time.
EASE = "(0.5-0.5*cos(PI*on/N))"
MOVES = {
    "push_in":  "z='1+0.16*%s':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'" % EASE,
    "pull_out": "z='1.16-0.16*%s':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'" % EASE,
    "pan_right": "z='1.14':x='(iw-iw/zoom)*%s':y='ih/2-(ih/zoom/2)'" % EASE,
    "pan_left":  "z='1.14':x='(iw-iw/zoom)*(1-%s)':y='ih/2-(ih/zoom/2)'" % EASE,
    "tilt_up":   "z='1.14':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*(1-%s)'" % EASE,
    "drift":     "z='1+0.20*%s':x='(iw-iw/zoom)*(0.35+0.30*%s)':y='ih/2-(ih/zoom/2)'" % (EASE, EASE),
}


# The keyless image provider ignores Arabic: a prompt like «غروب على البحر
# وسفينة بعيدة» came back as a portrait of a woman, twice, on two different seeds.
# Until a real translator is wired into the chain, map the words that actually
# appear in video prompts to English. Unknown words are dropped, and if fewer than
# two words are recognised the original prompt is kept rather than guessing.
AR_EN = {
    "غروب": "sunset", "شروق": "sunrise", "بحر": "sea", "البحر": "sea", "محيط": "ocean",
    "سماء": "sky", "نجوم": "starry sky", "نجمة": "star", "قمر": "moon", "شمس": "sun",
    "جبل": "mountain", "جبال": "mountains", "صحرا": "desert", "صحراء": "desert",
    "نهر": "river", "شلال": "waterfall", "بحيرة": "lake", "غابة": "forest",
    "أشجار": "trees", "اشجار": "trees", "شجر": "trees", "ورق": "leaves",
    "مدينة": "city", "شارع": "street", "بيت": "house", "منزل": "home",
    "سفينة": "ship", "قارب": "boat", "طريق": "road", "جسر": "bridge",
    "ليل": "night", "نهار": "day", "صباح": "morning", "مساء": "evening",
    "مطر": "rain", "ثلج": "snow", "سحاب": "clouds", "ضباب": "fog", "نار": "fire",
    "قطة": "cat", "كلب": "dog", "طير": "bird", "حصان": "horse", "سمك": "fish",
    "طفل": "child", "رجل": "man", "ست": "woman", "امرأة": "woman", "وجه": "face",
    "بعيدة": "distant", "كبير": "big", "صغير": "small", "جميل": "beautiful",
    "أخضر": "green", "اخضر": "green", "أزرق": "blue", "ازرق": "blue", "أحمر": "red",
    "احمر": "red", "أبيض": "white", "ابيض": "white", "أسود": "black", "اسود": "black",
    "ذهبي": "golden", "برتقالي": "orange", "وردي": "pink", "بنفسجي": "purple",
}
ARABIC = re.compile(r"[\u0600-\u06FF]")


def to_english(prompt):
    """Best-effort English prompt for providers that cannot read Arabic."""
    if not prompt or not ARABIC.search(prompt):
        return prompt
    words = [w for w in re.split(r"[^\u0600-\u06FFa-zA-Z0-9]+", prompt) if w]
    out = []
    for w in words:
        e = AR_EN.get(w) or AR_EN.get(w.replace("أ", "ا"))
        if e:
            out.append(e)
    if len(out) < 2:
        return prompt
    seen, uniq = set(), []
    for w in out:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    return " ".join(uniq) + ", cinematic, high detail"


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


def render(still, out, seconds=4, fps=24, move="drift", max_bytes=700_000, size="1280x720"):
    """Still -> real camera move -> mp4.

    What is generated: the image. What is not: the motion. The motion is a real,
    eased camera move over that image (zoom and pan computed per frame), plus
    grain and a vignette so it does not read as a frozen picture. It is not
    model-generated video, and the metadata says so.
    """
    frames = int(seconds * fps)
    expr = MOVES[move].replace("N", str(frames))
    w, h = (int(x) for x in size.split("x"))
    sw, sh = w * 2, h * 2
    # the free image tier stamps a watermark bottom-right: cut the bottom 9%,
    # then fill the frame from the middle so the stamp is out of shot
    vf = ("crop=iw:ih*0.91:0:0,"
          "scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,"
          "zoompan=%s:s=%dx%d:fps=%d:d=%d,"
          "noise=alls=5:allf=t+u,vignette=PI/5,format=yuv420p"
          % (sw, sh, sw, sh, expr, w, h, fps, frames))
    for crf in (23, 26, 29, 33, 36):
        subprocess.run([FFMPEG, "-y", "-loop", "1", "-i", still, "-vf", vf,
                        "-t", str(seconds), "-c:v", "libx264", "-crf", str(crf),
                        "-preset", "medium", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out],
                       check=True, capture_output=True)
        if os.path.getsize(out) <= max_bytes:
            break
    return probe(out)



# ---------------------------------------------------------------- depth dolly
# A still plus a camera move reads as a slideshow. A real depth pass lets the
# near and far parts of the picture move by different amounts, which is what
# the eye reads as parallax. Depth-Anything-V2-Small runs on CPU in seconds,
# so no GPU and no third-party quota is involved.
DEPTH_MODEL_URL = ("https://huggingface.co/onnx-community/depth-anything-v2-small/"
                   "resolve/main/onnx/model.onnx")
DEPTH_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "spark-depth")


def _ensure_deps():
    """onnxruntime, numpy and pillow are not on the runner by default."""
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        from PIL import Image  # noqa: F401
        return True
    except Exception:
        pass
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                        "onnxruntime", "numpy", "pillow"],
                       check=True, capture_output=True, timeout=600)
    except Exception:
        return False
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        from PIL import Image  # noqa: F401
        return True
    except Exception:
        return False


def _depth_model():
    os.makedirs(DEPTH_CACHE, exist_ok=True)
    path = os.path.join(DEPTH_CACHE, "model.onnx")
    if os.path.exists(path) and os.path.getsize(path) > 50_000_000:
        return path
    try:
        req = urllib.request.Request(DEPTH_MODEL_URL, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=45) as r:
            data = r.read()
    except Exception as ex:
        raise RuntimeError("D2-model:%s" % (str(ex)[:80],))
    if len(data) < 50_000_000:
        raise RuntimeError("depth model download too small (%d bytes)" % len(data))
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
    return path


def _warm_depth():
    """Do the heavy setup once, when the loop imports this module.

    The job path must never pay for a pip install or a 99 MB download: a job
    that waits minutes reads to the user as a broken video. If anything here
    fails the depth path simply stays off for this block and every job uses the
    kenburns renderer as before.
    """
    if os.environ.get("SPARK_NO_DEPTH") == "1":
        return False
    global DEPTH_ERR
    try:
        if not _ensure_deps():
            DEPTH_ERR = "deps"
            return False
        _depth_model()
        return True
    except Exception as ex:
        DEPTH_ERR = "%s: %s" % (type(ex).__name__, str(ex)[:90])
        print("[depth] warmup failed: %r" % (ex,), file=sys.stderr)
        return False


DEPTH_ERR = ""
DEPTH_READY = _warm_depth()


def _depth_map(still, width, height):
    """Relative depth for one still, normalised 0..1 and smoothed."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    img = Image.open(still).convert("RGB").resize((width, height), Image.LANCZOS)
    try:
        sess = ort.InferenceSession(_depth_model(), providers=["CPUExecutionProvider"])
    except RuntimeError:
        raise
    except Exception as ex:
        raise RuntimeError("D3-session:%s" % (str(ex)[:80],))
    inp = sess.get_inputs()[0]
    size = 518
    ratio = size / min(img.size)
    nw = int(round(img.size[0] * ratio / 14) * 14)
    nh = int(round(img.size[1] * ratio / 14) * 14)
    small = img.resize((nw, nh), Image.BICUBIC)
    a = np.asarray(small, dtype=np.float32) / 255.0
    a = (a - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32)
    x = a.transpose(2, 0, 1)[None].astype(np.float32)
    try:
        out = sess.run(None, {inp.name: x})[0]
    except Exception as ex:
        raise RuntimeError("D4-infer:%s" % (str(ex)[:80],))
    d = out[0][0] if out[0].ndim == 3 else out[0]
    d = (d - d.min()) / max(1e-6, float(d.max() - d.min()))
    dep = Image.fromarray((d * 255).astype(np.uint8)).resize((width, height), Image.BILINEAR)
    dep = np.asarray(dep, dtype=np.float32) / 255.0
    k = 5
    pad = np.pad(dep, k // 2, mode="edge")
    dep = sum(pad[i:i + height, j:j + width] for i in range(k) for j in range(k)) / (k * k)
    return img, dep


def render_depth_dolly(still, out, seconds=4, fps=24, max_bytes=700_000, size="1280x720",
                       amplitude=46.0, vertical=16.0, push=0.05):
    """Still -> depth-displaced dolly -> mp4. Returns None if depth is unavailable."""
    if not _ensure_deps():
        raise RuntimeError("D1-deps")
    import numpy as np

    w, h = (int(v) for v in size.split("x"))
    frames = int(seconds * fps)
    img, dep = _depth_map(still, w, h)
    src = np.asarray(img, dtype=np.uint8)
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]

    tmp_out = out + ".depth.mp4"
    proc = subprocess.Popen(
        [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "%dx%d" % (w, h), "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp_out],
        stdin=subprocess.PIPE)
    try:
        for i in range(frames):
            p = i / max(1, frames - 1)
            phase = 0.5 - 0.5 * float(np.cos(np.pi * p))       # eased 0 -> 1
            sx = (dep - 0.5) * amplitude * (phase - 0.5) * 2.0
            sy = (dep - 0.5) * vertical * (phase - 0.5) * 2.0
            ix = np.clip((xs + sx).astype(np.int32), 0, w - 1)
            iy = np.clip((ys + sy).astype(np.int32), 0, h - 1)
            frame = src[iy, ix]
            z = 1.0 + push * phase
            if z > 1.0:
                from PIL import Image
                frame = np.asarray(Image.fromarray(frame).resize((w, h), Image.BILINEAR))
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed on depth dolly")
    except Exception as ex:
        print("[depth] render failed: %r" % (ex,), file=sys.stderr)
        try:
            proc.kill()
        except Exception:
            pass
        for f in (tmp_out,):
            try:
                os.remove(f)
            except OSError:
                pass
        return None

    # first pass is already in tmp_out; shrink it until it fits the byte budget
    os.replace(tmp_out, out)
    for crf in (26, 29, 33, 36, 40):
        if os.path.getsize(out) <= max_bytes:
            break
        redo = out + ".re.mp4"
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", out,
                        "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", redo],
                       check=True, capture_output=True)
        os.replace(redo, out)
    return probe(out)

def make(prompt=None, image=None, seconds=4, move="drift", out="clip.mp4", fps=24,
         depth=True):
    still = image or generate_still(to_english(prompt))
    depth_err = None
    if depth and DEPTH_READY and os.environ.get("SPARK_NO_DEPTH") != "1":
        try:
            info = render_depth_dolly(still, out, seconds=seconds, fps=fps)
        except Exception as ex:
            info = None
            depth_err = "%s: %s" % (type(ex).__name__, str(ex)[:200])
        if not info and not depth_err:
            depth_err = "depth renderer returned None (deps, model download or ffmpeg failed)"
        if info:
            return {"kind": "spark/still-motion/v3", "prompt": prompt, "move": "depth_dolly",
                    "motion": "still+depth-dolly", "video": info,
                    "depth": "depth-anything-v2-small-onnx",
                    "note": "الصورة مولّدة بالذكاء الاصطناعي، والحركة مبنية على خريطة عمق حقيقية "
                            "للمشهد (الأجسام القريبة بتتحرك أكتر من البعيدة) — مش فيديو مولّد"}
    info = render(still, out, seconds=seconds, fps=fps, move=move)
    meta = {"kind": "spark/still-motion/v2", "prompt": prompt, "move": move,
            "motion": "still+camera-move", "video": info,
            "note": "الصورة مولّدة بالذكاء الاصطناعي، والحركة حركة كاميرا حقيقية عليها — مش فيديو مولّد"}
    if depth_err or not DEPTH_READY:
        meta["depth_error"] = depth_err or DEPTH_ERR
        meta["motion"] = "still+camera-move[" + (depth_err or DEPTH_ERR or "off")[:80] + "]"
        meta["motion"] = "still+camera-move[" + depth_err.replace("RuntimeError: ", "")[:70] + "]"
    return meta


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
