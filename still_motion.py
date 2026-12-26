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



CHORDS = [
    # A minor, F major, C major, G major - a slow four-chord loop that fits any
    # clip length because it just wraps.
    (220.00, 261.63, 329.63),
    (174.61, 220.00, 261.63),
    (261.63, 329.63, 392.00),
    (196.00, 246.94, 293.66),
]


def build_bed(seconds, out, rate=44100, chord_s=2.0, level=0.26):
    """A quiet instrumental bed, synthesised here in plain Python.

    Nothing is downloaded and nothing is licensed. Four chords, two seconds
    each, each note a slightly detuned pair of sines with a soft second
    harmonic, crossfaded so the changes breathe; a whisper of filtered noise for
    air; then fade in and out. It reads as ambient music rather than a hum, and
    it costs well under a second of CPU even for a 12 s clip.

    Written as 16-bit WAV and encoded to AAC by the mux step.
    """
    import math
    import wave

    d = max(1.0, float(seconds))
    n = int(rate * d)
    fade_in, fade_out = 0.45, max(0.5, d * 0.18)
    cross = 0.40
    two_pi = 2.0 * math.pi

    # per-chord gain envelope: raised cosine in, raised cosine out, overlapping
    seg = []
    for ci in range(len(CHORDS)):
        start = ci * chord_s
        if start >= d:
            break
        length = min(chord_s + cross, d - start)
        if length <= 0:
            break
        seg.append((start, length, CHORDS[ci]))

    def gain(t, start, length):
        if t < start or t > start + length:
            return 0.0
        x = t - start
        if x < cross:
            return 0.5 - 0.5 * math.cos(math.pi * x / cross)
        if x > length - cross:
            return 0.5 - 0.5 * math.cos(math.pi * (length - x) / cross)
        return 1.0

    left = [0.0] * n
    right = [0.0] * n
    detune = 0.0035
    for start, length, notes in seg:
        i0 = int(start * rate)
        i1 = min(n, int((start + length) * rate))
        for i in range(i0, i1):
            t = i / rate
            g = gain(t, start, length)
            if g <= 0.0:
                continue
            l = r = 0.0
            for k, f in enumerate(notes):
                phase = two_pi * f * t
                # detuned pair: same note, two slightly different pitches, one
                # per channel, which is what makes it sound wide instead of dead
                # the octave doubling is what carries on a phone speaker: a pad
                # that only sits at 220-330 Hz disappears below the handset's cutoff
                l += (math.sin(phase * (1.0 + detune)) + 0.35 * math.sin(2.0 * phase)
                      + 0.10 * math.sin(3.0 * phase))
                r += (math.sin(phase * (1.0 - detune)) + 0.35 * math.sin(2.0 * phase)
                      + 0.10 * math.sin(3.0 * phase))
                del k
            left[i] += g * l / 3.0
            right[i] += g * r / 3.0

    # air: one-pole lowpassed white noise, very quiet, decorrelated per channel
    seed = 12345
    lp_l = lp_r = 0.0
    a = 0.35
    for i in range(n):
        seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
        w = (seed / 0x7FFFFFFF) * 2.0 - 1.0
        lp_l += a * (w - lp_l)
        seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
        w = (seed / 0x7FFFFFFF) * 2.0 - 1.0
        lp_r += a * (w - lp_r)
        left[i] += 0.10 * lp_l
        right[i] += 0.10 * lp_r

    # fades, peak normalise, to 16-bit
    peak = max(1e-9, max(max(abs(x) for x in left), max(abs(x) for x in right)))
    scale = level / peak
    frames = bytearray()
    for i in range(n):
        t = i / rate
        f = 1.0
        if t < fade_in:
            f = t / fade_in
        if t > d - fade_out:
            f = min(f, max(0.0, (d - t) / fade_out))
        l = int(max(-1.0, min(1.0, left[i] * scale * f)) * 32767)
        r = int(max(-1.0, min(1.0, right[i] * scale * f)) * 32767)
        frames += int(l).to_bytes(2, "little", signed=True)
        frames += int(r).to_bytes(2, "little", signed=True)

    with wave.open(out, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return out


def mux_audio(video, bed, out):
    """One finished file: the picture untouched, the bed added as track 2."""
    subprocess.run([FFMPEG, "-y", "-i", video, "-i", bed,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest",
                    "-movflags", "+faststart", out],
                   check=True, capture_output=True)
    return out


def render(still, out, seconds=4, fps=24, move="drift", max_bytes=700_000, size="1280x720",
           music=False):
    """Still -> real camera move -> mp4.

    What is generated: the image. What is not: the motion. The motion is a real,
    eased camera move over that image (zoom and pan computed per frame), plus
    grain and a vignette so it does not read as a frozen picture. It is not
    model-generated video, and the metadata says so.

    With music=True the same pass ends in a muxed bed, still one file. The video
    budget shrinks by the bed's size first, so the finished mp4 stays inside the
    same byte ceiling the site accepts.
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
    budget = max_bytes
    if music:
        # AAC at 96k plus container overhead, with a little slack
        budget = max_bytes - int(96_000 / 8 * float(seconds)) - 12_000
    for crf in (23, 26, 29, 33, 36):
        subprocess.run([FFMPEG, "-y", "-loop", "1", "-i", still, "-vf", vf,
                        "-t", str(seconds), "-c:v", "libx264", "-crf", str(crf),
                        "-preset", "medium", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out],
                       check=True, capture_output=True)
        if os.path.getsize(out) <= budget:
            break
    if music:
        bed = out + ".bed.wav"
        muxed = out + ".mux.mp4"
        build_bed(seconds, bed)
        mux_audio(out, bed, muxed)
        os.replace(muxed, out)
        try:
            os.remove(bed)
        except OSError:
            pass
    return probe(out)


def make(prompt=None, image=None, seconds=4, move="drift", out="clip.mp4", fps=24,
         music=False):
    still = image or generate_still(to_english(prompt))
    info = render(still, out, seconds=seconds, fps=fps, move=move, music=music)
    note = "الصورة مولّدة بالذكاء الاصطناعي، والحركة حركة كاميرا حقيقية عليها — مش فيديو مولّد"
    if music:
        note += "، وموسيقى خلفية مولّدة"
    return {"kind": "spark/still-motion/v3", "prompt": prompt, "move": move,
            "motion": "still+camera-move", "music": bool(music), "video": info,
            "note": note}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt")
    ap.add_argument("--image")
    ap.add_argument("--seconds", type=float, default=4)
    ap.add_argument("--move", default="push_in", choices=sorted(MOVES))
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--out", default="clip.mp4")
    ap.add_argument("--music", action="store_true")
    args = ap.parse_args()
    if not args.prompt and not args.image:
        ap.error("give --prompt or --image")
    meta = make(args.prompt, args.image, args.seconds, args.move, args.out, args.fps,
                music=args.music)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
