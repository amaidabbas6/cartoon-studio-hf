"""Free video generation with open models hosted on Hugging Face Spaces.

The Spaces run on Hugging Face's shared free GPUs (ZeroGPU). Anyone can use them,
with a daily time allowance; signing in with a free Hugging Face token gives a
bigger allowance. Spaces belong to their authors and can change or go offline,
so each engine below keeps everything about its Space in one place.
"""
import os
import re
import shutil
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageOps

ENGINES = {
    "ltx": {
        "label": "LTX-2.3: sharp, up to 10 s, can end on picture 2",
        "space": "linoyts/LTX-2-3-First-Last-Frame",
        "max": 10.0,
        "end_frame": True,
        "sizes": {"16:9": (1024, 576), "9:16": (576, 1024), "1:1": (768, 768)},
    },
    "wan": {
        "label": "Wan 2.2 Fast: up to 5 s, starts from a picture",
        "space": "zerogpu-aoti/wan2-2-fp8da-aoti-faster",
        "max": 5.0,
        "end_frame": False,
        "sizes": {"16:9": (832, 468), "9:16": (468, 832), "1:1": (640, 640)},
    },
}


class HFError(Exception):
    """A failure explained in plain words for the page."""


def fit_picture(src, dest, size):
    """Crop the picture to the clip's shape (from the centre) and resize it."""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        ImageOps.fit(im, size, Image.LANCZOS).save(dest, quality=95)
    return dest


def last_frame(video, dest):
    """Save the very last frame of a clip, so the next clip can start from it."""
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-v", "error", "-sseof", "-0.25", "-i", video, "-update", "1", "-q:v", "1",
                    "-y", dest], check=True, capture_output=True)
    if not os.path.exists(dest):
        raise HFError("Couldn't read the last frame of the previous clip.")
    return dest


def explain(err):
    """Turn a Space error into something the user can act on."""
    text = str(err)
    low = text.lower()
    m = re.search(r"\((\d+)s requested vs\.? (\d+)s left\)(?:.*?try again in (\d+):(\d+))?", low, re.S)
    if m:
        need, left = int(m.group(1)), int(m.group(2))
        wait = ""
        if m.group(3):
            h, mins = int(m.group(3)), int(m.group(4))
            wait = f" It refills in about {h} hour{'s' if h != 1 else ''}" if h else f" It refills in about {mins} minutes"
            wait += "."
        return (f"Not enough free GPU time on Hugging Face: this clip needs about {need} s of GPU time and you "
                f"have {left} s left.{wait} Shorter clips need less (choose more clips, or Wan 2.2). A free "
                "Hugging Face token in Settings gives you much more time each day.")
    if "quota" in low or "gpu time" in low or "exceeded" in low:
        return ("Not enough free GPU time left on Hugging Face for this clip right now. It refills over the "
                "next hours. Shorter clips need less, so you can also choose more clips. Adding your free "
                "Hugging Face token in Settings gives you more time.")
    if any(w in low for w in ("sleeping", "paused", "does not exist", "could not fetch config", "404",
                              "runtime_error", "build error")):
        return "This model's Space on Hugging Face isn't running right now. Try the other model, or try again later."
    if "timed out" in low or "timeout" in low:
        return "Hugging Face took too long to answer (the free queue may be busy). Try again in a few minutes."
    if "connect" in low or "network" in low or "getaddrinfo" in low:
        return "Couldn't reach Hugging Face. Check your internet connection."
    return "Hugging Face couldn't make this clip: " + text[:300]


def generate(engine, start, end, prompt, negative, seconds, shape, out, token=None, log=print):
    """Make one clip and save it to `out`. `end` is used only by engines that support it."""
    eng = ENGINES[engine]
    size = eng["sizes"].get(shape, eng["sizes"]["16:9"])
    seconds = max(1.0, min(float(seconds), eng["max"]))
    work = os.path.dirname(out)
    first = fit_picture(start, os.path.join(work, "_in_first.jpg"), size)
    last = fit_picture(end, os.path.join(work, "_in_last.jpg"), size) if end and eng["end_frame"] else None

    log(f"Connecting to {eng['space']}")
    try:
        return _run(client_for(eng["space"], token), engine, eng, size, first, last, prompt, negative,
                    seconds, out, log)
    finally:
        for f in (first, last):
            if f and os.path.exists(f):
                os.remove(f)


def client_for(space, token):
    from gradio_client import Client
    try:
        return Client(space, token=token or None, verbose=False)
    except Exception as e:
        print("Hugging Face error:", repr(e))
        raise HFError(explain(e)) from e


def _run(client, engine, eng, size, first, last, prompt, negative, seconds, out, log):
    from gradio_client import handle_file
    try:
        log("Waiting for a free GPU and making the clip (usually 30 s to 2 min)")
        if engine == "ltx":
            w, h = size
            result = client.predict(handle_file(first), handle_file(last) if last else None, None, prompt,
                                    seconds, False, 10, True, h, w, api_name="/generate_video")
        else:
            result = client.predict(handle_file(first), prompt, 6, negative or "blurry, distorted, low quality",
                                    seconds, 1, 1, 42, True, api_name="/generate_video")
    except Exception as e:  # anything from the Space or the network
        print("Hugging Face error:", repr(e))
        raise HFError(explain(e)) from e

    path = result[0] if isinstance(result, (list, tuple)) else result
    if isinstance(path, dict):
        path = path.get("video") or path.get("path")
    if not path or not os.path.exists(path):
        raise HFError("Hugging Face answered, but no video came back. Try again.")
    shutil.copy(path, out)
    return out
