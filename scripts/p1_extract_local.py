"""
p1 (local videos): extract 3D keypoints from my own test B videos.

Same MediaPipe settings as p1_create_raw_keypoints.py (model_complexity=int(os.environ.get("MP_COMPLEXITY", 2)),
pose_world_landmarks, y flipped), so test B is extracted exactly like the
training data. Each video holds one CPR step; the label is in the file name.

Put videos in   data/raw_videos/test_b/me_<class>_<nn>.mp4
                (e.g. me_compression_01.mp4; 01 front, 02 diagonal, 03 side)
Run:            python scripts/p1_extract_local.py
Out:            data/test_b_keypoints/<class>/me_<class>_<nn>.npz
"""
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "data" / "raw_videos" / "test_b"
OUT_DIR = ROOT / "data" / "test_b_keypoints"
CLASSES = ["aed_pad", "check_response", "compression", "rescue_breath"]


def extract(video_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows, idx = [], 0
    with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=int(os.environ.get("MP_COMPLEXITY", 2)), smooth_landmarks=True,
                                enable_segmentation=False, min_detection_confidence=0.5,
                                min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    rows.append([idx, i, lm.x, -lm.y, lm.z, lm.visibility])
            idx += 1
    cap.release()
    return np.array(rows, dtype=float), fps, idx


def main():
    videos = sorted(VIDEO_DIR.glob("*.mp4")) + sorted(VIDEO_DIR.glob("*.MP4")) + sorted(VIDEO_DIR.glob("*.mov"))
    if not videos:
        sys.exit(f"No videos in {VIDEO_DIR}")
    for v in videos:
        label = next((c for c in CLASSES if re.search(rf"_{c}_\d+$", v.stem)), None)
        if label is None:
            print(f"skip (name must be me_<class>_<nn>): {v.name}")
            continue
        data, fps, n = extract(v)
        detected = len(np.unique(data[:, 0])) if len(data) else 0
        out = OUT_DIR / label / f"{v.stem}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, data=data, fps=fps)
        print(f"{v.name}: {n} frames at {fps:.1f} fps, person found in {detected} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
