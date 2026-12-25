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
          "noise=alls=5:allf=t+u,vignette=PI/9,format=yuv420p"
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


def make(prompt=None, image=None, seconds=4, move="drift", out="clip.mp4", fps=24):
    still = image or generate_still(to_english(prompt))
    info = render(still, out, seconds=seconds, fps=fps, move=move)
    return {"kind": "spark/still-motion/v2", "prompt": prompt, "move": move,
            "motion": "still+camera-move", "video": info,
            "note": "الصورة مولّدة بالذكاء الاصطناعي، والحركة حركة كاميرا حقيقية عليها — مش فيديو مولّد"}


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
