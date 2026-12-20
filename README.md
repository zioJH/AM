# CPR Step Recognition from 3D Pose Keypoints

**AI/ML Final Project** · JEON JIHYE (20221684)

This project recognises **which CPR step a rescuer is performing** in every 1-second window of MediaPipe 3D pose keypoints.

| Class | What the rescuer does |
|---|---|
| `check_response` | taps the patient's shoulders and checks for a response |
| `compression` | chest compressions (hands on the chest, about 100-120 per minute) |
| `rescue_breath` | head tilt / chin lift and leans down to give breaths |
| `aed_pad` | places AED pads on the chest |

**Main finding.** The provided MLP and plain temporal models (1D-CNN, LSTM) classified by **pose only**: when the motion inside a window was removed, their accuracy did not change. As a result they confused `check_response` with `compression`, two steps with almost the same pose. Adding **motion channels** to a 1D-CNN made the model actually use motion, and it became the best model. In that model, removing motion drops CV balanced accuracy from 0.73 to 0.59.

---

## 1. Environment

- Python 3.12.9 (CPU only)

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Data

| Split | Source | Videos | Clips | Used for |
|---|---|---|---|---|
| train | 20 public CPR training videos (YouTube, cited in `scripts/p1_create_raw_keypoints.py`) | 20 | 66 | training + leave-one-video-out CV |
| test A | 2 other YouTube channels (`royallife`, `hyunmoon`) | 2 | 12 | final check only |
| test B | filmed by me (front / diagonal / side) | - | - | final check only (`data/test_b_keypoints`, if present) |

- Only keypoints (`.npz`) are in this repository. Raw videos are excluded because they are copyrighted YouTube content and show faces.
- Every clip of a video stays in one split. Test videos are never used for training, validation or model selection.

## 3. Rerun order

Steps 1 and 2 need the raw videos. Everything from step 3 on runs from the keypoints in this repository.

```bash
# 1) (needs videos) keypoints from YouTube clips / from my test B videos
python scripts/p1_create_raw_keypoints.py
python scripts/p1_extract_local.py          # data/raw_videos/test_b/me_<class>_<nn>.mp4

# 2) (optional) Assignment 02 post-processing for Unity playback
python scripts/p1_2_post_processing.py

# 3) experiment chain E0-E12, leave-one-video-out CV (about 1.5-2 h on a 2-core CPU)
python scripts/run_experiments.py
python scripts/make_figures.py

# 4) dataset -> training -> test evaluation for the baseline MLP and the final model
python scripts/p2_create_dataset.py
python scripts/p3_train.py
python scripts/p5_evaluate.py
python scripts/p6_sequence.py               # E13: CPR order smoothing -> results/fig_sequence.png
```

- `results/final_config.json` names the final model, chosen by the rule written in it (highest CV balanced accuracy).
- Trained weights are already in `checkpoints/`. To skip training, run only `p2` and `p5`.

## 4. Demo

```bash
python scripts/p4_predict.py --input data/test_keypoints/compression/hyunmoon_compression_01.npz
python scripts/p4_predict.py --input data/test_keypoints/check_response/hyunmoon_check_response_01.npz   # a failure case
python scripts/p4_predict.py --input <file> --viser      # 3D skeleton viewer (http://localhost:8080)
```

The demo does three things:
- Prints the predicted step and its confidence every 0.5 s. Windows below 0.6 confidence are shown as `uncertain`.
- Prints the clip-level answer.
- Saves `data/output/<clip>_labels.csv` (per-frame label for Unity or a video overlay) and `<clip>_timeline.png`.

## 5. Method

**Input pipeline (final model).** `scripts/common.py` applies these steps in order:
1. 4 Hz low-pass filter
2. Resample to 30 fps
3. Cut 30-frame windows (1 s) with stride 15
4. Keep 9 upper-body joints
5. Normalise: hip origin, torso length 1, shoulders facing the x axis
6. Add motion channels: displacement from the window's mean pose, × 9

Training adds left/right mirror augmentation and class-balanced sampling.

| | Baseline (provided) | Final (E9) |
|---|---|---|
| Input tensor | `(B, 30, 33, 3)` raw keypoints | `(B, 30, 18, 3)` = 9 joints pose + 9 joints motion |
| Model | MLP: Flatten → 2970 → 128 → 64 → 4 | 1D-CNN over time: Conv1d(54→64, k5) → Conv1d(64→64, k5) → MaxPool → Conv1d(64→128, k3) → global average pool → Dropout 0.3 → Linear(128→4) |
| Parameters | 388,804 | 63,620 |
| Training | Adam lr 1e-3, batch 16, 30 epochs | same |
| Output | `(B, 4)` logits → softmax | same |

## 6. Results

### Experiment chain (leave-one-video-out CV on 20 training videos, mean of 3 seeds)

| Exp | Change (one per step) | CV balanced acc | CV, motion removed | CV recall check | Test A acc |
|---|---|---|---|---|---|
| E0 | provided MLP, raw input | 0.646 | 0.644 | 0.23 | 0.503 |
| E1 | + 4 Hz low-pass filter | 0.645 | 0.642 | 0.24 | 0.503 |
| E2 | + 30 fps | 0.638 | 0.634 | 0.24 | 0.481 |
| E3 | + upper body only | 0.637 | 0.632 | 0.20 | 0.831 |
| E4 | + normalisation | 0.630 | 0.631 | 0.30 | 0.835 |
| E5 | + mirror augmentation | 0.695 | 0.691 | 0.41 | 0.833 |
| E6 | + class-balanced sampling | 0.723 | 0.721 | 0.48 | 0.838 |
| E7 | MLP → 1D-CNN | 0.692 | 0.679 | 0.40 | 0.888 |
| E8 | MLP → LSTM | 0.676 | 0.675 | 0.42 | 0.696 |
| **E9** | **1D-CNN + motion channels** | **0.730** | **0.587** | **0.48** | **0.881** |
| E10 | E9 with 2 s windows | 0.672 | 0.481 | 0.26 | 0.914 |
| E11 | E9 + hand features (wrist distance, wrist height, 2 Hz rhythm) | 0.719 | 0.609 | 0.39 | 0.854 |
| E12 | E9 + missing-frame handling (gaps ≤ 0.5 s interpolated, longer gaps cut the clip) | 0.700 | 0.587 | 0.40 | 0.848 |

**Ablation (A1-A3):** E2-E4 lowered CV slightly when they were added one by one, so each step was removed again from the final model (E9):

| Removed from E9 | CV balanced acc | Change | CV recall check |
|---|---|---|---|
| nothing (E9) | 0.730 | | 0.48 |
| 30 fps resampling (A1) | 0.676 | −0.054 | 0.43 |
| upper body only (A2) | 0.668 | −0.062 | 0.34 |
| normalisation (A3) | 0.697 | −0.033 | 0.27 |

Every step is needed in the final model; the drops while adding them were an effect of the order.

E12 changes only 2 of 984 training windows (16 missing frames), so the E9 model is kept (CV rule) and missing frames are handled only when windows are built for prediction (`"inference"` in `results/final_config.json`).

**E13 · CPR order smoothing** (`scripts/p6_sequence.py`, no training): an HMM over the window probabilities of a whole session (stay 0.95 per window, check_response first, going back to check_response unlikely). The values come from the CPR procedure, not from test results.

| | Test A acc / balanced | Test B acc / balanced |
|---|---|---|
| E9 model | 0.875 / 0.760 | 0.478 / 0.301 (46 windows) |
| + missing-frame handling | 0.875 / 0.760 | 0.439 / 0.326 (57 windows) |
| + CPR order smoothing | **0.887 / 0.783** | 0.421 / 0.303 |

Skip test (sessions without the check_response clips): the smoothing does not invent a check_response step (test A: wrong check windows 4 → 3).

![experiments](results/fig_experiments.png)
![motion test](results/fig_motion_test.png)

### Final model vs baseline on test A (trained on all training videos, seed 0)

| Model | Window acc | Balanced acc | Clip acc (12 clips) | check_response recall |
|---|---|---|---|---|
| Baseline MLP (E0) | 0.503 | 0.590 | 7/12 | 0.00 |
| **Final 1D-CNN + motion (E9)** | **0.875** | **0.760** | **11/12** | **0.26** |

### Test B (my own videos, 12 clips: 4 steps × front / diagonal / side)

| Model | Window acc | Balanced acc | Clip acc | Windows |
|---|---|---|---|---|
| Baseline MLP (E0) | 0.283 | 0.202 | 3/11 | 46 |
| Final (E9) | 0.478 | 0.301 | 5/11 | 46 |
| Final (E9) + missing-frame handling | 0.439 | 0.326 | 4/11 | 57 |

- The camera stood on the floor close to me, so my head was often out of the frame. MediaPipe found a person in only 2-100 % of the frames; `me_check_response_02` gave no window at all.
- Most windows were predicted as `rescue_breath`. Unlike the training videos (camera higher and farther away), the low camera sees the rescuer bending over the patient.
- Test B was extracted in the workspace with `model_complexity=1`, because the heavy model (2) could not be downloaded there. `p1_extract_local.py` uses 2 by default; set `MP_COMPLEXITY=1` to reproduce my run.

![final confusion matrix](results/final_test_confusion_matrix.png)

**Remaining failure.** `hyunmoon_check_response_01`: every window is predicted as `compression` with about 0.99 confidence (see `results/final_test_timelines.png`).

## 7. Repository

```
scripts/common.py            data loading, preprocessing, MLP / 1D-CNN / LSTM, training
scripts/run_experiments.py   E0-E12 chain + motion test  -> results/experiments/
scripts/make_figures.py      report figures              -> results/fig_*.png
scripts/p1_*.py              keypoint extraction (YouTube, my videos), Assignment 02 post-processing
scripts/p2_create_dataset.py windows for baseline and final model
scripts/p3_train.py          trains baseline + final     -> checkpoints/
scripts/p4_predict.py        demo
scripts/p5_evaluate.py       test evaluation             -> results/
scripts/p6_sequence.py       E13 CPR order smoothing     -> results/final_*_sequence.csv
scripts/make_demo_video.py   demo MP4 (needs the raw videos, not in the repo)
data/raw_keypoints/          training keypoints (66 clips)
data/test_keypoints/         test A keypoints (12 clips)
data/test_b_keypoints/       test B keypoints (12 clips, my own videos)
checkpoints/                 baseline.pth, final.pth (+ config json)
```
