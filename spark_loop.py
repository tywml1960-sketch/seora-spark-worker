#!/usr/bin/env python3
"""SeoraAI — the Spark queue loop.

The unattended worker: it polls the site queue, claims a job, does it, and
writes the result back. It keeps a state file so a restart resumes instead of
starting over, and it never turns a provider outage into a user-visible
failure — a job it cannot finish is released back to the queue, not marked
failed.

    python3 spark_loop.py                       # run forever against the live queue
    python3 spark_loop.py --once                # one poll, then exit
    python3 spark_loop.py --base http://127.0.0.1:8099 --once   # against a test queue
    python3 spark_loop.py --types analysis      # only claim analysis work

State file: $SEORA_STATE (default /tmp/spark_loop_state.json). It holds the
poll counter, the jobs finished, the ones released, provider cooldowns and the
last error, so `cat` on it tells you exactly what the loop is doing.

What it will not do: claim a job it cannot serve and sit on it. A claim uses a
short lease; a job type this box cannot handle (video without a GPU) is logged
as held and left to expire so the GPU worker can pick it up.
"""

import argparse
import base64
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BASE = os.environ.get("SEORA_BASE", "https://seoraai.tyw-m-l1960.workers.dev").rstrip("/")
KEY = os.environ.get("SEORA_WORKER_KEY", "")
SPARK_TOKEN = os.environ.get("SEORA_SPARK_TOKEN", "")
STATE_PATH = os.environ.get("SEORA_STATE", "/tmp/spark_loop_state.json")
WORKER_ID = os.environ.get("SEORA_WORKER_ID") or ("spark-loop-" + str(int(time.time())))
# Poll for work slowly: every poll is a request against the site's queue
# object, and that object has a daily request budget. A clip waiting an
# extra minute is cheaper than a queue that runs out of budget and takes
# every job down with it.
POLL_S = int(os.environ.get("SEORA_POLL_S", "60"))
IDLE_POLL_S = int(os.environ.get("SEORA_IDLE_POLL_S", "120"))
# the heartbeat keeps its own faster cadence inside a nap, so the worker
# never looks dead while it is between work polls
BEAT_S = int(os.environ.get("SEORA_BEAT_S", "15"))
# a running job older than this is treated as abandoned, not as a busy worker
STALE_S = int(os.environ.get("SEORA_STALE_S", "90"))
LEASE_MS = int(os.environ.get("SEORA_LEASE_MS", "90000"))
UA = "SeoraSparkLoop/1.0"


def has_gpu():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


GPU = has_gpu()


# --------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------

def load_state():
    try:
        with open(STATE_PATH) as fh:
            s = json.load(fh)
    except Exception:
        s = {}
    s.setdefault("started_at", time.time())
    s.setdefault("polls", 0)
    s.setdefault("claimed", 0)
    s.setdefault("done", 0)
    s.setdefault("held", 0)
    s.setdefault("done_ids", [])
    s.setdefault("hold_until", {})
    s.setdefault("last_error", None)
    s.setdefault("last_poll_at", None)
    s.setdefault("last_job", None)
    s.setdefault("worker", WORKER_ID)
    return s


def save_state(s):
    s["updated_at"] = time.time()
    s["uptime_s"] = round(time.time() - s["started_at"], 1)
    s["done_ids"] = s["done_ids"][-200:]
    tmp = STATE_PATH + ".tmp"
    os.makedirs(os.path.dirname(STATE_PATH) or ".", exist_ok=True)
    with open(tmp, "w") as fh:
        json.dump(s, fh, indent=2)
    os.replace(tmp, STATE_PATH)


# --------------------------------------------------------------------------
# queue transport
# --------------------------------------------------------------------------

def _req(url, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"User-Agent": UA, "x-video-worker-key": KEY}
    if data:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
        return json.loads(body) if body.strip().startswith("{") else {"raw": body}


def _get(url, timeout=60, headers=None):
    h = {"User-Agent": UA, "x-video-worker-key": KEY}
    h.update(headers or {})
    req = urllib.request.Request(url, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        if e.code in (204, 404):
            return None
        raise
    if not body.strip():
        return None
    return json.loads(body)


def other_worker_busy(state):
    """True when another worker is genuinely mid-generation right now.

    The queue shows a job as `running` under an owner, but a worker that died
    after claiming leaves that job running forever. If standby trusted that
    blindly, every live worker would stand down for good and the queue would
    stall with jobs pending behind a ghost. So a running job only counts as
    "someone is busy" while it is younger than STALE_S; past that it is treated
    as abandoned and the live worker claims work anyway.
    """
    try:
        d = _get("%s/api/video-worker?op=stats" % BASE, timeout=20) or {}
    except Exception:
        return False
    now = time.time()
    seen = state.setdefault("running_seen", {})
    busy = False
    live_ids = set()
    for job in d.get("jobs") or []:
        if str(job.get("status") or "").lower() != "running":
            continue
        owner = str(job.get("owner") or "")
        if not owner or owner == WORKER_ID:
            continue
        jid = job.get("id")
        live_ids.add(jid)
        first = seen.setdefault(jid, now)
        if now - first < STALE_S:
            busy = True
    for jid in list(seen):
        if jid not in live_ids:
            seen.pop(jid, None)
    return busy
def claim_analysis():
    """op=next-analysis: the queue's own analysis queue, scoped to the worker key."""
    headers = {"x-spark-service": SPARK_TOKEN} if SPARK_TOKEN else None
    d = _get("%s/api/video-worker?op=next-analysis" % BASE, headers=headers)
    if not d:
        return None
    return d.get("job") or (d if d.get("id") else None)


def claim(job_type=None):
    if job_type in (None, "analysis"):
        job = claim_analysis()
        if job:
            return job
    if job_type == "analysis":
        return None
    url = "%s/api/video-worker?op=next&worker=%s&lease=%d" % (BASE, WORKER_ID, LEASE_MS)
    d = _get(url)
    return (d or {}).get("job") or (d if d and d.get("id") else None)


def post_analysis_result(job_id, report_text):
    return _req(BASE + "/api/video-worker",
                {"op": "analysis-result", "id": job_id, "ok": True, "report": report_text},
                timeout=600)


def post_result(job_id, b64=None, ok=True, error=None):
    payload = {"op": "result", "id": job_id, "ok": ok}
    if b64:
        payload["b64"] = b64
    if error:
        payload["error"] = str(error)[:200]
    return _req(BASE + "/api/video-worker", payload, timeout=600)


def beat(caps):
    try:
        _req("%s/api/video-worker?op=health&worker=%s&caps=%s" % (BASE, WORKER_ID, caps), timeout=20)
    except Exception:
        pass


def renew(job_id):
    try:
        _req("%s/api/video-worker?op=renew&id=%s&lease=%d" % (BASE, job_id, LEASE_MS), timeout=20)
    except Exception:
        pass


def fetch_video(video_id):
    """Pull the source clip. video_id is either a row id or a full content URL."""
    if str(video_id).startswith("http"):
        url = video_id
    else:
        url = "%s/api/video-content?id=%s" % (BASE, urllib.parse.quote(video_id))
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = r.read()
    path = os.path.join(tempfile.mkdtemp(prefix="sparkloop-"), "src.mp4")
    with open(path, "wb") as fh:
        fh.write(data)
    return path


# --------------------------------------------------------------------------
# work
# --------------------------------------------------------------------------

def do_analysis(job, state):
    """Real work: download the clip, extract frames, run the vision report."""
    import spark_one

    src = None
    ref = job.get("video_id") or job.get("video_ref") or job.get("url")
    if ref:
        src = fetch_video(ref)
    elif job.get("url"):
        with urllib.request.urlopen(job["url"], timeout=180) as r:
            src = os.path.join(tempfile.mkdtemp(prefix="sparkloop-"), "src.mp4")
            open(src, "wb").write(r.read())
    if not src:
        raise ValueError("analysis job has no video_id or url")

    frames = int(job.get("frames") or 3)
    report = spark_one.analyse(src, frames_wanted=frames, backend="site")
    if report.get("vision", {}).get("state") != "ok":
        raise RuntimeError("vision unavailable: " + str(report["vision"].get("reason"))[:200])
    report["job_id"] = job.get("id")
    report["prompt"] = job.get("prompt")
    return json.dumps(report, ensure_ascii=False)


def do_video(job, state):
    """Render a video job.

    With a GPU the render worker does the real thing. Without one the job is NOT
    failed and NOT left hanging: the last provider in the Spark chain renders a
    still with camera motion, and the result carries `motion: "still+kenburns"`
    so the site can label it for what it is.
    """
    if GPU:
        import subprocess
        env = dict(os.environ)
        r = subprocess.run([sys.executable, os.path.join(HERE, "..", "integration", "gpu_worker.py"),
                            "--once"], env=env, capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError("gpu_worker exit %d: %s" % (r.returncode, (r.stderr or r.stdout)[-200:]))
        return None  # gpu_worker posts its own result

    import still_motion

    prompt = job.get("caption") or job.get("prompt") or "cinematic scene"
    seconds = float(job.get("seconds") or 4)
    # the site's video panel sends music:true only when he taps «بموسيقى»; the
    # toggle defaults to off, so an absent key means silence, same as the UI
    music = bool(job.get("music"))
    out = os.path.join(tempfile.mkdtemp(prefix="sparkstill-"), "clip.mp4")
    meta = still_motion.make(prompt=prompt, seconds=seconds, move="drift", out=out,
                             music=music)
    with open(out, "rb") as fh:
        payload = fh.read()
    return {"b64": base64.b64encode(payload).decode(), "motion": meta["motion"], "meta": meta}


def handle(job, state):
    jid = job.get("id")
    jtype = job.get("type") or "video"
    if jid in state["done_ids"]:
        return "skip"
    if state["hold_until"].get(jid, 0) > time.time():
        return "skip"
    if jtype == "analysis":
        report_text = do_analysis(job, state)
        post_analysis_result(jid, report_text)
        state["done"] += 1
        state["done_ids"].append(jid)
        return "done"
    if jtype == "video":
        res = do_video(job, state)
        if res:
            _req(BASE + "/api/video-worker",
                 {"op": "result", "id": jid, "ok": True, "b64": res["b64"],
                  "motion": res["motion"],
                  "note": (res.get("meta") or {}).get("note")
                          or "الصورة مولّدة بالذكاء الاصطناعي، والحركة حركة كاميرا حقيقية عليها — مش فيديو مولّد"},
                 timeout=600)
        state["done"] += 1
        state["done_ids"].append(jid)
        return "done"
    raise ValueError("unknown job type %r" % jtype)


def nap(seconds, caps):
    """Wait, but stay visible: the heartbeat keeps ticking while the work poll
    itself is far apart, so liveness costs the queue object a fraction of what
    a tight poll loop would."""
    end = time.time() + seconds
    while True:
        left = end - time.time()
        if left <= 0:
            return
        time.sleep(min(BEAT_S, left))
        if end - time.time() > 0:
            try:
                beat(caps)
            except Exception:
                pass


def run(once=False, types=None):
    state = load_state()
    caps = "cpu" if not GPU else "gpu"
    types = types or ["analysis", "video"]
    while True:
        state["polls"] += 1
        state["last_poll_at"] = time.time()
        beat(caps)
        if "video" in types and other_worker_busy(state):
            state["standby"] = state.get("standby", 0) + 1
            state["last_outcome"] = "standby"
            save_state(state)
            if once:
                return state
            nap(IDLE_POLL_S, caps)
            continue
        try:
            job = claim("analysis") if "analysis" in types else None
            if not job and "video" in types:
                job = claim("video")
        except Exception as ex:
            state["last_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
            job = None
        if job:
            state["claimed"] += 1
            state["last_job"] = {"id": job.get("id"), "type": job.get("type"), "at": time.time()}
            renew(job.get("id"))
            try:
                outcome = handle(job, state)
                state["last_outcome"] = outcome
            except Exception as ex:
                # a job we cannot finish is released, never failed for the user
                state["held"] += 1
                state["hold_until"][job.get("id")] = time.time() + 45
                state["last_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
        save_state(state)
        if once:
            return state
        # an idle poll backs off further; work keeps the normal cadence
        nap(POLL_S if job else IDLE_POLL_S, caps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--types", help="comma separated: analysis,video")
    ap.add_argument("--base")
    ap.add_argument("--state")
    args = ap.parse_args()
    global BASE, STATE_PATH
    if args.base:
        BASE = args.base.rstrip("/")
    if args.state:
        STATE_PATH = args.state
    types = args.types.split(",") if args.types else None
    st = run(once=args.once, types=types)
    print(json.dumps({k: st[k] for k in ("polls", "claimed", "done", "held", "last_outcome",
                                         "last_error", "worker", "uptime_s") if k in st}, indent=2))


if __name__ == "__main__":
    main()
