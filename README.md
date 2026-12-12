# CPR Step Recognition from 3D Pose Keypoints

**AI/ML Final Project** · JEON JIHYE (20221684)

This project classifies **which CPR step a person is doing** from MediaPipe 3D pose keypoints, using a baseline MLP.

| Class | Description |
|---|---|
| `check_response` | Tapping the shoulders and checking for a response |
| `compression` | Chest compressions |
| `rescue_breath` | Head tilt / chin lift and rescue breaths |
| `aed_pad` | Placing AED pads on the chest |

- **Data:** 20 public CPR training videos on YouTube, used for training and validation. Two other channels, `royallife` and `hyunmoon`, are held out as the **test set**.
- **Input:** 30-frame windows of 33 MediaPipe `pose_world_landmarks` (x, y, z), so 30 × 99 values per window. Stride is 15.
- **Split:** by **source video**. Clips cut from the same YouTube video never appear in both train and validation.

---

## 1. Environment

- **Python 3.12.9**, tested on Windows 11 with CPU only.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Folder structure

```
final_project_github/
├── README.md
├── requirements.txt
├── scripts/
│   ├── p1_create_raw_keypoints.py   # YouTube download + MediaPipe 3D keypoints (needs raw videos)
│   ├── p1_2_post_processing.py      # foot-height correction + low-pass filter (writes data/processed/)
│   ├── p2_create_dataset.py         # 30-frame windows, train/val split by source video
│   ├── p3_train_mlp.py              # train baseline MLP -> checkpoints/best_mlp.pth
│   ├── p4_predict.py                # demo: predict one clip + 3D viser viewer + Unity CSV
│   └── p5_evaluate.py               # test-set accuracy, confusion matrix, classification report
├── utils/viser_test.py              # 3D skeleton viewer
├── data/
│   ├── raw_keypoints/<class>/*.npz  # train/val keypoints (60 clips)
│   ├── test_keypoints/<class>/*.npz # held-out test keypoints (12 clips)
│   └── dataset/labels.json
├── checkpoints/best_mlp.pth         # trained model (1.5 MB)
└── results/                         # accuracy, confusion matrix, curves
```

The raw videos (`data/raw_videos/`) are **not included**. They are copyrighted YouTube content and show people's faces. The extracted keypoints are included, so everything from step 2 onward can be reproduced.

## 3. Training

Run these from the project root:

```bash
python scripts/p2_create_dataset.py    # -> data/dataset/X_train.npy, y_train.npy, X_val.npy, y_val.npy, labels.json
python scripts/p3_train_mlp.py         # -> checkpoints/best_mlp.pth, results/training_log.csv, training_curves.png
python scripts/p5_evaluate.py          # -> results/confusion_matrix.png, classification_report.txt, test_accuracy.txt
```

Optional: run `python scripts/p1_2_post_processing.py` to regenerate the post-processed (enhanced) motions and analysis plots in `data/processed/`.

## 4. Demo

```bash
# Default input is data/test_keypoints/compression/hyunmoon_compression_01.npz
python scripts/p4_predict.py

# Any other clip
python scripts/p4_predict.py --input data/test_keypoints/rescue_breath/royallife_rescue_breath_01.npz

# Print the prediction only (no 3D viewer)
python scripts/p4_predict.py --no-viser
```

The demo prints the class probabilities averaged over all windows. It also saves a Unity-compatible CSV to `data/output/` and opens a **viser** 3D viewer (http://localhost:8080) that shows the skeleton with the predicted label.

## 5. Results (baseline MLP)

Model: `Flatten → Linear(2970,128) → ReLU → Linear(128,64) → ReLU → Linear(64,4)`. Trained for 30 epochs with Adam (lr 1e-3) and batch size 16.

| Split | Windows | Accuracy |
|---|---|---|
| Train | 900 | 100.0 % |
| Validation (best, epoch 14) | 160 | **73.1 %** |
| **Test** (held-out channels), window-level | 143 | **53.8 %** |
| **Test**, clip-level (12 clips) | 12 | **58.3 %** (7 / 12) |

![confusion matrix](results/confusion_matrix.png)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| aed_pad | 0.568 | 1.000 | 0.725 |
| check_response | 0.000 | 0.000 | 0.000 |
| compression | 0.729 | 0.422 | 0.534 |
| rescue_breath | 1.000 | 1.000 | 1.000 |

**Observations**
- `rescue_breath` and `aed_pad` are recognized well.
- `check_response` is never predicted correctly, and many `compression` windows are confused with `check_response` and `aed_pad`. All three poses have the rescuer kneeling with their hands near the patient's chest or shoulders. A single 1-second window of raw joint positions does not show the rhythm that makes compression distinctive (about 2 Hz up-and-down motion).
- Train accuracy reaches 100 % while validation loss rises, so the model is **overfitting** the small dataset.

**Next steps**
- Add motion features: wrist vertical velocity and its frequency, and elbow angle.
- Resample all clips to 30 fps. The source videos are 24, 25, 30 or 60 fps.
- Use the post-processed (enhanced) keypoints as input.
- Add dropout and data augmentation.
- Try a temporal model (1D-CNN or LSTM).
