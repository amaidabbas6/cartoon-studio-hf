"""Cartoon Studio HF - remake a short video with new characters, using free
open video models on Hugging Face.
Run:  start.bat   (or .venv\\Scripts\\python app.py)  then open http://127.0.0.1:5001
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser

from flask import Flask, abort, jsonify, redirect, render_template, request, send_from_directory
from PIL import Image, ImageOps
from werkzeug.utils import secure_filename

from composer import compose
from hf import ENGINES, HFError, generate as hf_generate, last_frame
from remake import analyse

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output")
REMAKES = os.path.join(ROOT, "remakes")
CONFIG = os.path.join(ROOT, "config.json")
CHARACTERS = os.path.join(ROOT, "characters.json")
for d in (OUT, REMAKES):
    os.makedirs(d, exist_ok=True)

app = Flask(__name__)
JOBS = {}


def load_config():
    cfg = {"hf_token": os.environ.get("HF_TOKEN", "")}
    if os.path.exists(CONFIG):
        with open(CONFIG, encoding="utf-8") as f:
            cfg.update({k: v for k, v in json.load(f).items() if v})
    return cfg


def job_logger(job):
    def log(msg, replace=False):
        if replace and job["log"] and job["log"][-1].startswith("  ..."):
            job["log"][-1] = msg
        else:
            job["log"].append(msg)
    return log


@app.get("/")
def home():
    return redirect("/remake")


@app.get("/api/settings")
def settings_get():
    return jsonify(has_token=bool(load_config().get("hf_token")))


@app.post("/api/settings")
def settings_save():
    token = ((request.json or {}).get("hf_token") or "").strip()
    cfg = _read_json(CONFIG, {})
    cfg["hf_token"] = token
    _write_json(CONFIG, cfg)
    return jsonify(ok=True, has_token=bool(token))


@app.get("/api/status/<job_id>")
def status(job_id):
    return jsonify(JOBS.get(job_id) or {"status": "missing"})


@app.get("/output/<path:name>")
def output_file(name):
    return send_from_directory(OUT, name)


# ====================================================================== Remake a video
def _rdir(rid):
    if not re.fullmatch(r"[0-9a-f]{10}", rid or ""):
        abort(404)
    return os.path.join(REMAKES, rid)


def _read_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


@app.get("/remake")
def remake_page():
    return render_template("remake.html")


def run_analyse_job(job_id, src, folder, name):
    job = JOBS[job_id]

    def log(msg, pct=None):
        job["progress"], job["pct"] = msg, pct
        job["log"].append(msg)

    try:
        analyse(src, folder, name, log=log)
        job["result"] = os.path.basename(folder)
        job["status"] = "done"
    except Exception as e:  # report every failure to the UI
        traceback.print_exc()
        shutil.rmtree(folder, ignore_errors=True)
        job["status"] = "error"
        job["error"] = f"Couldn't study this video: {e}"


@app.post("/api/remake/analyze")
def remake_analyze():
    f = request.files.get("video")
    if not f or not f.filename:
        return jsonify(error="Choose a video file first."), 400
    rid = uuid.uuid4().hex[:10]
    folder = _rdir(rid)
    os.makedirs(folder)
    ext = os.path.splitext(f.filename)[1].lower()
    ext = ext if re.fullmatch(r"\.[a-z0-9]{2,4}", ext) else ".mp4"
    src = os.path.join(folder, "original" + ext)
    f.save(src)
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {"status": "running", "log": [], "progress": "Starting", "pct": 0, "result": None}
    threading.Thread(target=run_analyse_job, args=(job_id, src, folder, f.filename), daemon=True).start()
    return jsonify(job_id=job_id)


@app.get("/api/remake/list")
def remake_list():
    items = []
    for rid in os.listdir(REMAKES):
        a = _read_json(os.path.join(REMAKES, rid, "analysis.json"), None)
        if a:
            st = _read_json(os.path.join(REMAKES, rid, "state.json"), {}) or {}
            items.append({"id": rid, "name": a.get("name", rid), "created": a.get("created", ""),
                          "duration": a.get("duration"), "step": st.get("step", 1)})
    return jsonify(sorted(items, key=lambda x: x["created"], reverse=True))


@app.get("/api/remake/<rid>")
def remake_get(rid):
    folder = _rdir(rid)
    a = _read_json(os.path.join(folder, "analysis.json"), None)
    if not a:
        return jsonify(error="Not found"), 404
    return jsonify(analysis=a, state=_read_json(os.path.join(folder, "state.json"), None))


@app.post("/api/remake/<rid>/state")
def remake_save_state(rid):
    folder = _rdir(rid)
    if not os.path.isdir(folder):
        return jsonify(error="Not found"), 404
    _write_json(os.path.join(folder, "state.json"), request.json or {})
    return jsonify(ok=True)


@app.post("/api/remake/<rid>/delete")
def remake_delete(rid):
    shutil.rmtree(_rdir(rid), ignore_errors=True)
    return jsonify(ok=True)


@app.get("/api/characters")
def characters_get():
    return jsonify(_read_json(CHARACTERS, {}))


@app.post("/api/characters")
def characters_save():
    body = request.json or {}
    name = (body.get("name") or "").strip()
    if not name:
        return jsonify(error="Give the character set a name."), 400
    sets = _read_json(CHARACTERS, {})
    sets[name] = body.get("data") or {}
    _write_json(CHARACTERS, sets)
    return jsonify(sets)


# ====================================================================== Hugging Face clips
# Everything made with Hugging Face for a remake lives in remakes/<id>/hf/:
#   picture1.png, picture2.png    the user's first and last frame pictures
#   clip0.mp4, clip1.mp4 ...      the generated clips, in order
#   made.json                     when each clip was made, and from which start frame
def _hfdir(rid):
    folder = os.path.join(_rdir(rid), "hf")
    os.makedirs(folder, exist_ok=True)
    return folder


def _made(rid):
    folder = _hfdir(rid)
    meta = _read_json(os.path.join(folder, "made.json"), {})
    pics = {n: int(os.path.getmtime(p)) for n in ("1", "2")
            if os.path.exists(p := os.path.join(folder, f"picture{n}.png"))}
    clips = {k: v for k, v in meta.items() if os.path.exists(os.path.join(folder, f"clip{k}.mp4"))}
    return {"pictures": pics, "clips": clips}


@app.get("/api/engines")
def engines():
    return jsonify({k: {"label": v["label"], "max": v["max"], "end_frame": v["end_frame"]}
                    for k, v in ENGINES.items()})


@app.get("/api/remake/<rid>/made")
def remake_made(rid):
    return jsonify(_made(rid))


@app.post("/api/remake/<rid>/picture/<n>")
def remake_picture(rid, n):
    if n not in ("1", "2"):
        abort(404)
    f = request.files.get("picture")
    if not f or not f.filename:
        return jsonify(error="Choose a picture first."), 400
    try:
        with Image.open(f.stream) as im:
            ImageOps.exif_transpose(im).convert("RGB").save(os.path.join(_hfdir(rid), f"picture{n}.png"))
    except Exception:
        return jsonify(error="That file isn't a picture the app can read (use PNG, JPG or WEBP)."), 400
    return jsonify(_made(rid))


HF_RUNNING = set()   # remakes with a clip being made right now (one at a time each)


def run_hf_job(job_id, rid, i, opts):
    job = JOBS[job_id]
    log = job_logger(job)

    def step(msg):
        job["progress"] = msg
        log(msg)

    try:
        folder = _hfdir(rid)
        meta = _read_json(os.path.join(folder, "made.json"), {})
        if i == 0:
            start, base = os.path.join(folder, "picture1.png"), None
            if not os.path.exists(start):
                raise HFError("Add picture 1 first (on the Picture 1 card).")
        else:
            prev = os.path.join(folder, f"clip{i - 1}.mp4")
            if not os.path.exists(prev):
                raise HFError(f"Make clip {i} first: this clip starts where clip {i} ends.")
            step(f"Taking the last frame of clip {i}")
            start = last_frame(prev, os.path.join(folder, f"clip{i - 1}_last.png"))
            base = meta.get(str(i - 1), {}).get("t")
        end = os.path.join(folder, "picture2.png") if opts.get("use_end") else None
        if end and not os.path.exists(end):
            end = None
        tmp = os.path.join(folder, f"clip{i}.new.mp4")
        hf_generate(opts["engine"], start, end, opts.get("prompt", ""), opts.get("negative", ""),
                    opts.get("seconds", 5), opts.get("shape", "16:9"), tmp,
                    token=load_config().get("hf_token"), log=step)
        os.replace(tmp, os.path.join(folder, f"clip{i}.mp4"))
        meta = _read_json(os.path.join(folder, "made.json"), {})
        meta[str(i)] = {"t": int(time.time()), "base": base, "engine": opts["engine"], "ended": bool(end)}
        _write_json(os.path.join(folder, "made.json"), meta)
        job["result"] = _made(rid)
        job["status"] = "done"
        log("Clip ready")
    except HFError as e:
        job["status"], job["error"] = "error", str(e)
    except Exception as e:  # report every failure to the UI
        traceback.print_exc()
        job["status"], job["error"] = "error", f"Something went wrong: {e}"
    finally:
        HF_RUNNING.discard(rid)


@app.post("/api/remake/<rid>/hfclip/<int:i>")
def remake_hfclip(rid, i):
    _rdir(rid)
    opts = request.json or {}
    if opts.get("engine") not in ENGINES:
        return jsonify(error="Choose a video model first."), 400
    if rid in HF_RUNNING:
        return jsonify(error="A clip is already being made. Wait for it to finish."), 409
    HF_RUNNING.add(rid)
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {"status": "running", "log": [], "progress": "Starting", "result": None, "started": time.time()}
    threading.Thread(target=run_hf_job, args=(job_id, rid, i, opts), daemon=True).start()
    return jsonify(job_id=job_id)


def run_remake_job(job_id, rid, opts, clips, music):
    job = JOBS[job_id]
    log = job_logger(job)
    try:
        folder = _rdir(rid)
        a = _read_json(os.path.join(folder, "analysis.json"), {})
        lay = a.get("layout", {"type": "letterbox", "top": 0.25, "bottom": 0.75})
        layout, center_y, caption_y = opts.get("layout", "same"), None, None
        if layout == "same":
            layout = "fill" if lay["type"] == "fill" else "letterbox"
            center_y = (lay["top"] + lay["bottom"]) / 2
            if lay.get("caption"):
                caption_y = (lay["caption"]["top"] + lay["caption"]["bottom"]) / 2
        sound, volume = opts.get("sound", "none"), float(opts.get("music_volume", 1.0))
        if sound == "original":
            music = os.path.join(folder, a.get("files", {}).get("sound", "sound.m4a"))
            if not os.path.exists(music):
                raise ValueError("The original video has no sound to reuse.")
        elif sound != "music":
            music = None
        job["progress"] = "Composing final video"
        log(f"Composing your remake from {len(clips)} clip(s)")
        name = time.strftime("remake_%Y%m%d_%H%M%S") + ".mp4"
        compose(clips, os.path.join(OUT, name), caption=opts.get("caption", ""), layout=layout,
                keep_clip_audio=bool(opts.get("keep_audio")), music=music, music_volume=volume,
                caption_size=int(opts.get("caption_size") or 52),
                caption_color=opts.get("caption_color") or "#FFFFFF", log=log, center_y=center_y,
                caption_center_y=caption_y,
                target_duration=a.get("duration") if opts.get("match_length") else None)
        job["result"] = f"/output/{name}"
        job["status"] = "done"
        log(f"Done! Saved to output\\{name}")
    except Exception as e:  # report every failure to the UI
        traceback.print_exc()
        job["status"] = "error"
        log(f"ERROR: {e}")


@app.post("/api/remake/<rid>/compose")
def remake_compose(rid):
    folder = _rdir(rid)
    opts = json.loads(request.form.get("options") or "{}")
    job_id = uuid.uuid4().hex[:10]
    work = os.path.join(folder, "clips_" + job_id)
    os.makedirs(work, exist_ok=True)
    clips, music = [], None
    for key in sorted((k for k in request.files if k.startswith("clip")), key=lambda k: int(k[4:] or 0)):
        f = request.files[key]
        if f and f.filename:
            p = os.path.join(work, key + "_" + secure_filename(f.filename))
            f.save(p)
            clips.append(p)
    if request.files.get("music") and request.files["music"].filename:
        music = os.path.join(work, "music_" + secure_filename(request.files["music"].filename))
        request.files["music"].save(music)
    if not clips:
        return jsonify(error="Add at least one clip first."), 400
    JOBS[job_id] = {"status": "running", "log": [], "progress": "Starting", "clips": [], "result": None}
    threading.Thread(target=run_remake_job, args=(job_id, rid, opts, clips, music), daemon=True).start()
    return jsonify(job_id=job_id)


@app.post("/api/reveal")
def reveal():
    """Open the output folder in Explorer with the finished video selected."""
    name = os.path.basename((request.json or {}).get("path") or "")
    path = os.path.join(OUT, name)
    if name and os.path.isfile(path) and os.name == "nt":
        subprocess.Popen(["explorer", "/select,", path])
    elif os.name == "nt":
        os.startfile(OUT)
    return jsonify(ok=True)


@app.get("/remakes/<path:name>")
def remake_file(name):
    return send_from_directory(REMAKES, name)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
    if os.environ.get("NO_BROWSER") != "1" and "--no-browser" not in sys.argv:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}/remake")).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
