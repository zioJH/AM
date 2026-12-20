"""
Demo video: the final model's prediction drawn on top of unseen test videos.

Needs the raw videos (not in the repository):
    data/raw_videos/hyunmoon.mp4, data/raw_videos/royallife.mp4   (test A)
    data/raw_videos/test_b/me_<class>_<nn>.mp4                     (test B)
and the per-window predictions written by p6_sequence.py
(model prediction + CPR order smoothing, with the video frame of every window).

Run:  python scripts/make_demo_video.py      ->  data/output/demo.mp4
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RESULTS, TARGET_FPS  # noqa: E402

W, H, FPS = 1280, 720, 30
VID = ROOT / "data" / "raw_videos"
OUT = ROOT / "data" / "output" / "demo.mp4"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
NAMES = {"aed_pad": "AED 패드 부착", "check_response": "반응 확인",
         "compression": "가슴 압박", "rescue_breath": "인공호흡"}

# (title, video file, start s, end s, clip name in the windows csv, split)
CLIPS = [
    ("테스트 A · 영상 1", "royallife.mp4", 18.2, 20.4, "royallife_check_response_01", "test"),
    ("테스트 A · 영상 1", "royallife.mp4", 24.2, 26.6, "royallife_check_response_02", "test"),
    ("테스트 A · 영상 1", "royallife.mp4", 91.0, 99.0, "royallife_compression_01", "test"),
    ("테스트 A · 영상 1", "royallife.mp4", 117.8, 120.6, "royallife_rescue_breath_01", "test"),
    ("테스트 A · 영상 1", "royallife.mp4", 178.0, 180.6, "royallife_aed_pad_02", "test"),
    ("테스트 A · 영상 2", "hyunmoon.mp4", 149.5, 157.8, "hyunmoon_aed_pad_01", "test"),
    ("테스트 A · 영상 2", "hyunmoon.mp4", 34.5, 41.5, "hyunmoon_check_response_01", "test"),
] + [
    ("테스트 B · 직접 촬영", f"test_b/me_{c}_{n:02d}.mp4", None, None, f"me_{c}_{n:02d}", "test_b")
    for n in (1, 2, 3) for c in ["check_response", "compression", "rescue_breath", "aed_pad"]
]


def font(size):
    return ImageFont.truetype(FONT, size)


def card(lines, seconds):
    img = Image.new("RGB", (W, H), (24, 28, 36))
    d = ImageDraw.Draw(img)
    y = H // 2 - len(lines) * 34
    for text, size in lines:
        w = d.textlength(text, font=font(size))
        d.text(((W - w) / 2, y), text, font=font(size), fill=(240, 240, 240))
        y += size + 22
    frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return [frame] * int(seconds * FPS)


def label_bar(title, pred, conf, true, state, raw=None, raw_conf=0.0):
    """state: 'ok' | 'wrong' | 'none' (no person found / no window)."""
    img = Image.new("RGBA", (W, 150), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    color = {"ok": (46, 160, 90, 225), "wrong": (205, 55, 55, 225), "none": (90, 90, 90, 225)}[state]
    d.rounded_rectangle([24, 20, 700, 104], radius=14, fill=color)
    changed = bool(raw) and raw != pred and state != "none"
    if state == "none":
        text = "사람 인식 안 됨"
    elif changed:
        text = f"예측: {NAMES[pred]}  (순서 보정)"
    else:
        text = f"예측: {NAMES[pred]}  {conf:.0%}"
    d.text((44, 34), text, font=font(40), fill="white")
    if changed:
        d.rounded_rectangle([24, 110, 600, 146], radius=10, fill=(0, 0, 0, 170))
        d.text((38, 113), f"창 하나만 보면: {NAMES[raw]} {raw_conf:.0%}", font=font(24), fill=(235, 235, 235))
    d.rounded_rectangle([W - 430, 20, W - 24, 104], radius=14, fill=(0, 0, 0, 170))
    d.text((W - 410, 28), title, font=font(22), fill=(200, 200, 200))
    d.text((W - 410, 60), f"정답: {NAMES[true]}", font=font(28), fill="white")
    return np.array(img)


def blend(frame, rgba):
    h = rgba.shape[0]
    a = rgba[:, :, 3:4].astype(np.float32) / 255
    top = frame[:h].astype(np.float32)
    frame[:h] = (top * (1 - a) + cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR) * a).astype(np.uint8)
    return frame


def clip_frames(title, file, t0, t1, clip, split, windows):
    rows = windows[windows["clip"] == clip].reset_index(drop=True)
    true = clip.split("_", 1)[1].rsplit("_", 1)[0]
    cap = cv2.VideoCapture(str(VID / file))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if t0 is not None:
        cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
        first, n_frames = int(round(t0 * fps)), int((t1 - t0) * fps)
    else:
        first, n_frames = 0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    half = 15 * fps / TARGET_FPS                    # window centre = start + 0.5 s
    centres = rows["start_frame"].values + half if len(rows) else np.zeros(0)
    bars, out = {}, []
    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        f = first + i
        k = int(np.abs(centres - f).argmin()) if len(rows) else None
        if k is None or abs(centres[k] - f) > fps * 0.5:      # no window covers this frame
            key = ("none", "", 0, "", 0)
        else:
            r = rows.iloc[k]
            key = ("ok" if r["smooth_name"] == true else "wrong", r["smooth_name"],
                   round(float(r[f"p_{r['smooth_name']}"]), 2), r["pred_name"], round(float(r["confidence"]), 2))
        if key not in bars:
            bars[key] = label_bar(title, key[1] or true, key[2], true, key[0], key[3], key[4])
        frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        out.append(blend(frame, bars[key]))
    cap.release()
    return out


def main():
    windows = pd.concat([pd.read_csv(RESULTS / "final_test_sequence.csv"),
                         pd.read_csv(RESULTS / "final_test_b_sequence.csv")])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(OUT)],
                          stdin=subprocess.PIPE)
    frames = card([("CPR 단계 인식 데모", 54),
                   ("반응 확인 · 가슴 압박 · 인공호흡 · AED 패드 부착", 30),
                   ("초록 = 맞음   빨강 = 틀림   회색 = 사람 인식 안 됨", 26)], 4)
    for f in frames:
        ff.stdin.write(f.tobytes())
    for c in CLIPS:
        for f in clip_frames(*c, windows):
            ff.stdin.write(f.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
