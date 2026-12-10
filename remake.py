"""Remake a video: measure an existing short so it can be rebuilt with new characters.

Everything here is free and offline (ffmpeg + Pillow). For one original video it finds:
  * length, size, whether it has sound
  * the layout: picture band (black bars or full screen) and where the caption sits
  * shots (hard cuts) and the moments with the most movement
  * a suggested list of "beats" (time ranges to describe)
and saves clean reference pictures (first/last frame without bars or caption),
a timeline of key frames, a frame sheet for AI chatbots, the caption crop and the sound.
"""
import json
import math
import os
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageChops, ImageDraw, ImageStat

from composer import FFMPEG, TEXT_FONTS, _font, probe, run

AW = 180            # width of the low-res copy used for measuring
DARK = 28           # pixel value at or below which a pixel counts as "black bar"
SHEET_MAX = 12      # frames on the frame sheet


def _grab(src, t, path):
    """Save the frame at time t (seconds) as an image."""
    run([FFMPEG, "-y", "-ss", f"{max(0.0, t):.3f}", "-i", src, "-frames:v", "1", "-q:v", "2", path])
    if not os.path.exists(path):
        raise RuntimeError(f"Could not read a frame at {t:.1f}s")


def _grab_last(src, path):
    run([FFMPEG, "-y", "-sseof", "-0.6", "-i", src, "-update", "1", "-q:v", "2", path])
    if not os.path.exists(path):
        raise RuntimeError("Could not read the last frame")


def _decode_gray(src, w, h, fps):
    """Small grey frames of the whole video, for measuring layout and movement."""
    p = subprocess.Popen([FFMPEG, "-v", "error", "-i", src, "-vf",
                          f"fps={fps},scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size, frames = w * h, []
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        frames.append(Image.frombytes("L", (w, h), buf))
    p.wait()
    return frames


# ------------------------------------------------------------------ layout
def _detect_layout(frames, h):
    """Find the picture band (rows that are not black bars) and the caption rows."""
    sample = frames[::max(1, len(frames) // 24)]
    lut = [0] * (DARK + 1) + [255] * (255 - DARK)
    acc = [0.0] * h
    for f in sample:
        col = f.point(lut).resize((1, h), Image.BOX)
        for i, v in enumerate(getattr(col, "get_flattened_data", col.getdata)()):
            acc[i] += v
    frac = [a / (255 * len(sample)) for a in acc]  # share of non-black pixels per row

    best, start, end, gap = (0, 0), None, None, 0
    for i, v in enumerate(frac + [0.0] * 4):  # sentinel rows close the last run
        if v > 0.5:
            start = i if start is None else start
            end, gap = i, 0
        elif start is not None:
            gap += 1
            if gap > 2:
                if end + 1 - start > best[1] - best[0]:
                    best = (start, end + 1)
                start, gap = None, 0
    top, bottom = best
    if not (0.15 * h <= bottom - top <= 0.9 * h):
        return {"type": "fill", "top": 0.0, "bottom": 1.0, "caption": None}, frac

    def text_rows(lo, hi):
        rows = [i for i in range(lo, hi) if frac[i] > 0.01]
        return (min(rows), max(rows) + 1) if rows else None

    caption = None
    above, below = text_rows(0, max(0, top - 2)), text_rows(min(h, bottom + 2), h)
    if above:
        caption = {"pos": "above", "top": above[0] / h, "bottom": above[1] / h}
    elif below:
        caption = {"pos": "below", "top": below[0] / h, "bottom": below[1] / h}
    return {"type": "letterbox", "top": top / h, "bottom": bottom / h, "caption": caption}, frac


# ------------------------------------------------------------------ timing
def _find_cuts(diffs, fps, dur):
    """Hard cuts = one-frame spikes in picture change."""
    if not diffs:
        return []
    med, cuts = statistics.median(diffs), []
    for i, d in enumerate(diffs):
        prev = diffs[i - 1] if i else 0
        nxt = diffs[i + 1] if i + 1 < len(diffs) else 0
        if d > max(22.0, 5 * med) and d > 2 * max(prev, nxt, 1.0):
            t = (i + 1) / fps
            if 0.3 < t < dur - 0.3 and (not cuts or t - cuts[-1] >= 0.5):
                cuts.append(round(t, 2))
    return cuts


def _action_moments(diffs, fps, cuts):
    """Times with clearly more movement than the rest of the video (max 4)."""
    if len(diffs) < 3:
        return []
    cut_idx = {round(c * fps) - 1 for c in cuts}
    med = statistics.median(diffs)
    d = [med if i in cut_idx else v for i, v in enumerate(diffs)]
    w = max(1, round(fps / 2))
    energy = [sum(d[max(0, i - w):i + w + 1]) / len(d[max(0, i - w):i + w + 1]) for i in range(len(d))]
    mean, std = statistics.mean(energy), statistics.pstdev(energy)
    dur = len(diffs) / fps
    peaks = [i for i in range(1, len(energy) - 1)
             if energy[i] >= energy[i - 1] and energy[i] >= energy[i + 1]
             and energy[i] > mean + 0.75 * std and energy[i] > 1.5]
    chosen = []
    for i in sorted(peaks, key=lambda i: -energy[i]):
        t = (i + 0.5) / fps
        if 0.7 < t < dur - 0.7 and all(abs(t - c) >= 2.0 for c in chosen):
            chosen.append(t)
        if len(chosen) == 4:
            break
    return sorted(round(t, 1) for t in chosen)


def _beats(dur, cuts, moments):
    """Time ranges to describe: split at cuts and just before big movements,
    then cut anything longer than 5 s into ~4 s pieces."""
    kept = []
    for p in sorted(cuts) + sorted(max(0.5, m - 0.5) for m in moments):
        if 1.0 < p < dur - 1.0 and all(abs(p - k) >= 1.5 for k in kept):
            kept.append(p)
    bounds = [0.0] + sorted(kept) + [dur]
    out = []
    for a, b in zip(bounds, bounds[1:]):
        n = max(1, math.ceil((b - a) / 4.0)) if b - a > 5.0 else 1
        for k in range(n):
            out.append({"start": round(a + (b - a) * k / n, 1), "end": round(a + (b - a) * (k + 1) / n, 1)})
    return out


# ------------------------------------------------------------------ pictures
def _clean_crop(path, layout, out, max_w=None):
    """Cut away black bars and caption so only the picture is left."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    top, bottom = int(layout["top"] * h), int(layout["bottom"] * h)
    if layout["type"] == "letterbox":
        top, bottom = top + 2, bottom - 2
    im = im.crop((0, top, w, max(top + 2, bottom)))
    if max_w and im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    im.save(out, quality=92)
    return im


def _frame_sheet(images, times, out):
    """One picture with numbered, timestamped frames: easy to give to an AI chatbot."""
    portrait = images[0].height > images[0].width
    cols, tw = (4, 240) if portrait else (3, 360)
    thumbs = [im.resize((tw, round(im.height * tw / im.width))) for im in images]
    th, pad = thumbs[0].height, 6
    rows = math.ceil(len(thumbs) / cols)
    sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + pad) + pad), (20, 20, 20))
    d, font = ImageDraw.Draw(sheet), _font(TEXT_FONTS, 22)
    for i, (im, t) in enumerate(zip(thumbs, times)):
        x, y = pad + (i % cols) * (tw + pad), pad + (i // cols) * (th + pad)
        sheet.paste(im.resize((tw, th)), (x, y))
        label = f"{i + 1}  {t:.1f}s"
        d.rectangle([x, y, x + d.textlength(label, font=font) + 12, y + 30], fill=(0, 0, 0))
        d.text((x + 6, y + 3), label, font=font, fill=(255, 220, 80))
    sheet.save(out, quality=88)


# ------------------------------------------------------------------ main
def analyse(src, folder, name="", log=print):
    """Measure the video at `src` and write everything into `folder` (incl. analysis.json)."""
    os.makedirs(folder, exist_ok=True)
    _, _, dur, has_audio = probe(src)
    if dur <= 0.3:
        raise ValueError("Could not read this video (is it a normal mp4/mov file?)")

    log("Reading the video", 5)
    first = os.path.join(folder, "_first.jpg")
    _grab(src, 0, first)
    w0, h0 = Image.open(first).size        # real display size (after phone rotation)
    ah = max(2, round(AW * h0 / w0 / 2) * 2)
    fps = 10.0 if dur <= 90 else max(2.0, 900 / dur)
    log("Finding the layout, cuts and big movements", 15)
    frames = _decode_gray(src, AW, ah, fps)
    if len(frames) < 2:
        raise ValueError("The video is too short or could not be decoded")
    dur = min(dur, len(frames) / fps)   # the picture can end before the sound does

    layout, _ = _detect_layout(frames, ah)
    band = (0, int(layout["top"] * ah), AW, max(int(layout["top"] * ah) + 2, int(layout["bottom"] * ah)))
    small = [f.crop(band) for f in frames]
    diffs = [ImageStat.Stat(ImageChops.difference(a, b)).mean[0] for a, b in zip(small, small[1:])]
    cuts = _find_cuts(diffs, fps, dur)
    moments = _action_moments(diffs, fps, cuts)
    edges = [0.0] + cuts + [round(dur, 2)]
    shots = [{"start": round(a, 1), "end": round(b, 1)} for a, b in zip(edges, edges[1:])]

    # key frames: evenly spread, plus the start of every shot
    n = min(16, max(6, round(dur / 1.2)))
    times = [round(min(dur - 0.15, dur * i / (n - 1)), 2) for i in range(n)]
    times = sorted(set(times + [min(dur - 0.15, c + 0.1) for c in cuts]))
    times = [t for i, t in enumerate(times) if i == 0 or t - times[i - 1] >= 0.3]

    log(f"Saving {len(times)} key moments", 45)
    raw = [os.path.join(folder, f"_kf{i:02d}.jpg") for i in range(len(times))]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda a: _grab(src, *a), zip(times, raw)))
    keyframes, crops = [], []
    for i, (t, r) in enumerate(zip(times, raw)):
        crops.append(_clean_crop(r, layout, os.path.join(folder, f"kf{i:02d}.jpg"), max_w=720))
        keyframes.append({"t": t, "file": f"kf{i:02d}.jpg"})
        os.remove(r)

    log("Saving clean first and last frames", 70)
    _clean_crop(first, layout, os.path.join(folder, "start.jpg"))
    last = os.path.join(folder, "_last.jpg")
    _grab_last(src, last)
    _clean_crop(last, layout, os.path.join(folder, "end.jpg"))

    log("Making the frame sheet", 80)
    pick = sorted(set(round(i * (len(crops) - 1) / max(1, min(SHEET_MAX, len(crops)) - 1))
                      for i in range(min(SHEET_MAX, len(crops)))))
    _frame_sheet([crops[i] for i in pick], [times[i] for i in pick], os.path.join(folder, "sheet.jpg"))

    files = {"start": "start.jpg", "end": "end.jpg", "sheet": "sheet.jpg"}
    if layout["caption"]:
        mid = os.path.join(folder, "_mid.jpg")
        _grab(src, dur / 2, mid)
        im = Image.open(mid).convert("RGB")
        c = layout["caption"]
        top, bottom = max(0, int(c["top"] * im.height) - 12), min(im.height, int(c["bottom"] * im.height) + 12)
        im.crop((0, top, im.width, bottom)).save(os.path.join(folder, "caption.jpg"), quality=92)
        files["caption"] = "caption.jpg"
        os.remove(mid)
    if has_audio:
        log("Saving the sound", 90)
        try:
            run([FFMPEG, "-y", "-i", src, "-vn", "-c:a", "aac", "-b:a", "192k",
                 os.path.join(folder, "sound.m4a")])
            files["sound"] = "sound.m4a"
        except RuntimeError:
            has_audio = False
    for tmp in (first, last):
        os.remove(tmp)

    result = {
        "id": os.path.basename(folder), "name": name, "created": time.strftime("%Y-%m-%d %H:%M"),
        "duration": round(dur, 2), "width": w0, "height": h0, "has_audio": has_audio,
        "layout": layout, "shots": shots, "cuts": cuts, "action_moments": moments,
        "beats": _beats(dur, cuts, moments), "keyframes": keyframes,
        "files": files, "original": next(f for f in os.listdir(folder) if f.startswith("original.")),
    }
    with open(os.path.join(folder, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":  # quick test:  python remake.py video.mp4 out_folder
    import shutil
    import sys
    os.makedirs(sys.argv[2], exist_ok=True)
    ext = os.path.splitext(sys.argv[1])[1].lower() or ".mp4"
    shutil.copy(sys.argv[1], os.path.join(sys.argv[2], "original" + ext))
    res = analyse(os.path.join(sys.argv[2], "original" + ext), sys.argv[2], os.path.basename(sys.argv[1]))
    print(json.dumps({k: v for k, v in res.items() if k != "keyframes"}, indent=2))
