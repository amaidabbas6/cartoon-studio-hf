"""Turns generated clips into a finished vertical (9:16) short:
clip(s) centred on a black 1080x1920 canvas, caption with emoji on top,
optional background music - the same layout as the reference video."""
import os
import re
import shutil
import subprocess
import tempfile

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1080, 1920, 30
FONT_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
TEXT_FONTS = ["segoeuib.ttf", "arialbd.ttf", "seguisb.ttf", "arial.ttf"]
EMOJI_FONT = "seguiemj.ttf"


def run(cmd, log=None):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        tail = "\n".join(p.stderr.strip().splitlines()[-15:])
        raise RuntimeError(f"ffmpeg failed:\n{tail}")
    return p


def probe(path):
    """Return (width, height, duration, has_audio) using ffmpeg's banner."""
    p = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    info = p.stderr
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", info)
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    w, h = (int(m.group(1)), int(m.group(2))) if m else (1280, 720)
    dur = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)) if d else 0.0
    return w, h, dur, "Audio:" in info


# ---------------------------------------------------------------- caption
def _font(names, size):
    for n in names:
        p = os.path.join(FONT_DIR, n)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def _is_emoji(ch):
    o = ord(ch)
    return o >= 0x2300 or o in (0x200D, 0xFE0F, 0x00A9, 0x00AE, 0x203C, 0x2049, 0x2122)


def _runs(text):
    """Split text into [(is_emoji, chunk)] so each part uses the right font."""
    out = []
    for ch in text:
        e = _is_emoji(ch)
        if out and out[-1][0] == e:
            out[-1][1] += ch
        else:
            out.append([e, ch])
    return out


def _measure(draw, text, tf, ef):
    return sum(draw.textlength(c, font=ef if e else tf) for e, c in _runs(text))


def _greedy(draw, para, tf, ef, max_w):
    lines, cur = [], ""
    for word in para.split(" "):
        test = (cur + " " + word).strip()
        if cur and _measure(draw, test, tf, ef) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = test
    lines.append(cur)
    return lines


def _wrap(draw, text, tf, ef, max_w):
    """Wrap each paragraph into as few lines as fit, with the lines about equally long
    (like TikTok captions) instead of one long line and a short leftover."""
    lines = []
    for para in text.split("\n"):
        best = _greedy(draw, para, tf, ef, max_w)
        if len(best) > 1:
            lo, hi = 0.0, float(max_w)
            for _ in range(12):  # narrowest width that still needs no extra line
                mid = (lo + hi) / 2
                if len(_greedy(draw, para, tf, ef, mid)) <= len(best):
                    hi = mid
                else:
                    lo = mid
            best = _greedy(draw, para, tf, ef, hi)
        lines += best
    return lines


def render_caption(text, video_top, path, size=58, color="#FFFFFF", shadow=True, center_y=None):
    """Transparent 1080x1920 PNG with the caption just above the video, or centred on
    `center_y` (share of the height) when given."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not text.strip():
        img.save(path)
        return
    d = ImageDraw.Draw(img)
    tf, ef = _font(TEXT_FONTS, size), _font([EMOJI_FONT], size)
    lines = _wrap(d, text, tf, ef, W - 140)
    lh = int(size * 1.22)
    if center_y is None:
        y = max(40, video_top - 30 - lh * len(lines)) + size  # baseline of first line
    else:
        y = max(40, round(float(center_y) * H - lh * len(lines) / 2)) + size
    for line in lines:
        x = (W - _measure(d, line, tf, ef)) / 2
        for e, chunk in _runs(line):
            f = ef if e else tf
            if e:
                d.text((x, y), chunk, font=f, embedded_color=True, anchor="ls")
            else:
                if shadow:
                    d.text((x + 3, y + 3), chunk, font=f, fill=(0, 0, 0, 170), anchor="ls")
                d.text((x, y), chunk, font=f, fill=color, anchor="ls")
            x += d.textlength(chunk, font=f)
        y += lh
    img.save(path)


# ---------------------------------------------------------------- video
def _normalise(src, dst, layout, video_h, keep_audio, log, video_top=None):
    """Scale one clip onto the 1080x1920 canvas with a uniform audio track."""
    w, h, dur, has_audio = probe(src)
    if layout == "fill":  # crop to fill the whole vertical frame
        vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    else:  # letterbox, like the reference video
        y = "(oh-ih)/2" if video_top is None else f"{video_top}+({video_h}-ih)/2"
        vf = f"scale={W}:{video_h}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:{y}:black"
    vf += f",setsar=1,fps={FPS},format=yuv420p"
    cmd = [FFMPEG, "-y", "-i", src]
    if keep_audio and has_audio:
        amap = ["-map", "0:v:0", "-map", "0:a:0"]
    else:
        cmd += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=44100:cl=stereo"]
        amap = ["-map", "0:v:0", "-map", "1:a:0"]
    cmd += ["-vf", vf, *amap, "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "160k", "-shortest", dst]
    log(f"  preparing clip {os.path.basename(src)} ({w}x{h}, {dur:.1f}s)")
    run(cmd)


def compose(clips, output, caption="", layout="letterbox", keep_clip_audio=True,
            music=None, music_volume=0.6, caption_size=58, caption_color="#FFFFFF",
            log=print, center_y=None, target_duration=None, caption_center_y=None):
    """center_y: where the clip's middle sits, as a share of the height (letterbox only;
    None = centred). caption_center_y: same for the caption (None = just above the clip).
    target_duration: speed the video up/down to this length (seconds)."""
    if not clips:
        raise ValueError("No clips to compose")
    w, h, _, _ = probe(clips[0])
    video_h = min(H, round(W * h / w / 2) * 2)  # height of the clip on the canvas
    if layout == "letterbox":
        cy = 0.5 if center_y is None else float(center_y)
        video_top = min(H - video_h, max(0, round(cy * H - video_h / 2)))
    else:
        video_top = 260

    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for i, c in enumerate(clips):
            p = os.path.join(tmp, f"part{i}.mp4")
            _normalise(c, p, layout, video_h, keep_clip_audio, log,
                       video_top if layout == "letterbox" else None)
            parts.append(p)
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w", encoding="utf-8") as f:
            f.writelines(f"file '{p.replace(os.sep, '/')}'\n" for p in parts)
        joined = os.path.join(tmp, "joined.mp4")
        log("  joining clips")
        run([FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", joined])

        cap = os.path.join(tmp, "caption.png")
        render_caption(caption, video_top, cap, caption_size, caption_color, center_y=caption_center_y)

        cmd = [FFMPEG, "-y", "-i", joined, "-i", cap]
        speed = 1.0  # >1 = slower/longer
        if target_duration:
            now = probe(joined)[2]
            if now > 0:
                speed = min(2.0, max(0.5, float(target_duration) / now))
                if abs(speed - 1) < 0.01:
                    speed = 1.0
                else:
                    log(f"  matching length: {now:.1f}s -> {now * speed:.1f}s")
        if speed != 1.0:
            fc = (f"[0:v]setpts={speed:.5f}*PTS,fps={FPS}[vs];[vs][1:v]overlay=0:0,format=yuv420p[v];"
                  f"[0:a]atempo={1 / speed:.5f}[ca]")
        else:
            fc = "[0:v][1:v]overlay=0:0,format=yuv420p[v];[0:a]anull[ca]"
        if music:
            cmd += ["-stream_loop", "-1", "-i", music]
            fc += (f";[2:a]volume={music_volume}[m];"
                   f"[ca][m]amix=inputs=2:duration=first:normalize=0[a]")
            amap = "[a]"
        else:
            amap = "[ca]"
        log("  adding caption" + (" and music" if music else ""))
        final = os.path.join(tmp, "final.mp4")
        run(cmd + ["-filter_complex", fc, "-map", "[v]", "-map", amap,
                   "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                   "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                   "-shortest", final])
        shutil.move(final, output)  # appears in the gallery only when complete
    return output
