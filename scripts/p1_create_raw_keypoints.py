# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose

def create_pose_model():
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

def download_youtube(url, name):
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    if os.path.exists(filepath):
        return filepath
    streams = [s for s in YouTube(url).streams.filter(file_extension='mp4')
               if s.resolution and "avc1" in str(s.video_codec) and int(s.resolution[:-1]) <= 720]
    best = max(streams, key=lambda s: int(s.resolution[:-1]))
    best.download(output_path=RAW_VIDEO_DIR, filename=f"{name}.mp4")
    print(f"Downloaded → {filepath}")
    return filepath


def extract_3d_keypoints(video_path, start_sec, end_sec, roi, dir_path=RAW_KEYPOINT_DIR, name="Data"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    start, end = int(round(start_sec * fps)), int(round(end_sec * fps))
    pose_rows = []

    for _ in range(start):
        cap.grab()

    with create_pose_model() as pose_model:
        for frame_idx in range(start, end):
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            x0, y0, x1, y1 = roi
            frame = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)].copy()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose_model.process(rgb)

            if res.pose_world_landmarks:
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    pose_rows.append({
                        "frame": frame_idx,
                        "landmark": i,
                        "x": lm.x,
                        "y": -lm.y,      # flip for unity-like coords
                        "z": lm.z,
                        "visibility": lm.visibility,
                    })
    cap.release()

    df = pd.DataFrame(pose_rows)
    os.makedirs(dir_path, exist_ok=True)
    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy(), fps=fps)
    print(f"Saved 3D keypoints → {out_path}")

url_list = [
    ("alsok", "https://www.youtube.com/watch?v=jqnxtvliTCg", "train", [
        ("check_response", 34.6, 41),
    ]),
    ("atsugi", "https://www.youtube.com/watch?v=sFMWK-fVUDg", "train", [
        ("check_response", 23, 28.8),
        ("compression", 134.5, 140),
        ("aed_pad", 142, 155.5),
    ]),
    ("bcyk", "https://www.youtube.com/watch?v=eKf78ypsHT4", "train", [
        ("rescue_breath", 265.8, 271.2),
        ("rescue_breath", 291, 295.5),
    ]),
    ("canredcross", "https://www.youtube.com/watch?v=rCN5DU897r4", "train", [
        ("check_response", 19.2, 20.9),
        ("compression", 66, 72.5),
        ("compression", 73.5, 82.5),
    ]),
    ("dutch", "https://www.youtube.com/watch?v=0qSCduaIC9I", "train", [
        ("compression", 86.3, 91.2),
    ]),
    ("hyunmoon", "https://www.youtube.com/watch?v=cf8Mm1Dyi7U", "test", [
        ("check_response", 34.5, 41.5),
        ("compression", 99.5, 115.3),
        ("aed_pad", 149.5, 157.8),
        ("rescue_breath", 235, 238.6),
    ]),
    ("jla", "https://www.youtube.com/watch?v=EwdyAk-0Z9c", "train", [
        ("aed_pad", 118, 125.5, (0.1, 0.2, 0.46, 0.98)),
    ]),
    ("kcoast", "https://www.youtube.com/watch?v=77YoQFffKcs", "train", [
        ("check_response", 11, 12.8),
        ("compression", 38, 52.5),
        ("rescue_breath", 54, 60.4),
        ("aed_pad", 71, 87, (0.54, 0.25, 0.85, 1.0)),
        ("compression", 107, 119.5),
    ]),
    ("kdca", "https://www.youtube.com/watch?v=q7J2T6MFA9g", "train", [
        ("compression", 189.2, 192.8),
        ("aed_pad", 232.2, 236.6, (0.18, 0.3, 0.46, 0.95)),
        ("compression", 308.6, 313.4, (0.25, 0.3, 0.6, 1.0)),
    ]),
    ("klifesave", "https://www.youtube.com/watch?v=erdZSV6G5X4", "train", [
        ("check_response", 12, 14.6),
        ("compression", 41, 58.5),
        ("rescue_breath", 60, 66.2),
        ("aed_pad", 84, 100),
        ("aed_pad", 100, 114),
    ]),
    ("kyoto", "https://www.youtube.com/watch?v=4mtGj914shk", "train", [
        ("aed_pad", 74, 89, (0.15, 0.2, 0.44, 0.85)),
    ]),
    ("miramar", "https://www.youtube.com/watch?v=bVY2h1CK1wU", "train", [
        ("check_response", 40, 49),
        ("compression", 66, 77.5),
        ("compression", 90, 101.5),
        ("rescue_breath", 104.6, 111.5, (0.38, 0.4, 0.9, 1.0)),
        ("aed_pad", 117, 124, (0.62, 0.3, 0.95, 1.0)),
    ]),
    ("miramar2", "https://www.youtube.com/watch?v=iFDSIGUvLFM", "train", [
        ("check_response", 14, 18.5),
        ("compression", 35, 46.9),
        ("rescue_breath", 52.5, 58.5),
    ]),
    ("naver", "https://www.youtube.com/watch?v=93x6B9-tWrU", "train", [
        ("compression", 35.3, 38.6),
        ("aed_pad", 49.5, 53.4, (0.55, 0.2, 0.88, 1.0)),
        ("compression", 209.5, 212.7, (0.48, 0.1, 0.9, 1.0)),
    ]),
    ("news13", "https://www.youtube.com/watch?v=XnikwSWaEm8", "train", [
        ("compression", 182, 197, (0.15, 0.1, 0.6, 1.0)),
        ("rescue_breath", 218, 227.5, (0.1, 0.3, 0.6, 1.0)),
        ("aed_pad", 239, 254, (0.1, 0.15, 0.66, 1.0)),
        ("aed_pad", 258, 275, (0.1, 0.15, 0.66, 1.0)),
    ]),
    ("nremt", "https://www.youtube.com/watch?v=25qQr40H1pU", "train", [
        ("check_response", 18, 21.3),
        ("compression", 33, 46.8),
        ("rescue_breath", 48.5, 53),
        ("rescue_breath", 70, 72.7),
        ("compression", 74, 80.5),
        ("aed_pad", 98, 111.5, (0.12, 0.05, 0.45, 0.95)),
    ]),
    ("osaka", "https://www.youtube.com/watch?v=aAIBO-D7EHw", "train", [
        ("check_response", 36.5, 45.3),
        ("compression", 244.5, 260.5),
        ("rescue_breath", 262, 268.8),
        ("aed_pad", 313.5, 318.8),
    ]),
    ("protraining", "https://www.youtube.com/watch?v=T7U_yMPjMmI", "train", [
        ("check_response", 35.2, 39.1),
        ("rescue_breath", 84, 89),
        ("compression", 91, 105.5),
        ("rescue_breath", 107.5, 113.1),
        ("compression", 115, 119.8),
    ]),
    ("royallife", "https://www.youtube.com/watch?v=RMd7OB_WTeU", "test", [
        ("check_response", 18.2, 20.4),
        ("check_response", 24.2, 26.6),
        ("compression", 91, 111),
        ("rescue_breath", 117.8, 120.6),
        ("compression", 133, 146.5),
        ("rescue_breath", 156, 161.9),
        ("aed_pad", 165, 169.9),
        ("aed_pad", 178, 180.6),
    ]),
    ("seattle", "https://www.youtube.com/watch?v=pofzcQ8bmDE", "train", [
        ("check_response", 33.5, 38.5),
        ("compression", 51, 71),
        ("rescue_breath", 76, 81),
        ("compression", 83, 92.5),
        ("aed_pad", 99, 116),
    ]),
    ("tokyofd", "https://www.youtube.com/watch?v=FGYZ8jAsd8c", "train", [
        ("compression", 8.5, 11.1),
        ("aed_pad", 124.2, 128),
        ("aed_pad", 136, 138.4),
    ]),
    ("usw", "https://www.youtube.com/watch?v=AZnzFOmNTLA", "train", [
        ("compression", 143.3, 148.6),
        ("compression", 168.3, 171),
        ("compression", 184, 192.5),
    ]),
]

def main():
    for video_id, url, split, segments in url_list:
        numbers = {}
        for class_name, start_sec, end_sec, *roi in segments:
            numbers[class_name] = numbers.get(class_name, 0) + 1
            name = f"{video_id}_{class_name}_{numbers[class_name]:02d}"
            dir_path = os.path.join(RAW_KEYPOINT_DIR if split == "train" else RAW_TEST_DIR, class_name)
            if os.path.exists(f"{dir_path}/{name}.npz"):
                continue
            video_path = download_youtube(url, video_id)
            extract_3d_keypoints(video_path, start_sec, end_sec, roi[0] if roi else (0, 0, 1, 1), dir_path, name)

if __name__ == "__main__":
    main()
