"""
Shared code: data loading, preprocessing, models, training, metrics.

Every experiment, the final training (p3), the test evaluation (p5) and the
demo (p4) use the functions in this file, so the same input pipeline is
applied everywhere.
"""
from pathlib import Path
import re

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TRAIN_DIR = DATA / "raw_keypoints"     # training videos (YouTube, 20 sources)
TEST_DIR = DATA / "test_keypoints"     # test A (2 unseen YouTube channels)
TEST_B_DIR = DATA / "test_b_keypoints" # test B (filmed by me), optional
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"

# Labels = folder names in alphabetical order (index = CrossEntropy target)
LABELS = ["aed_pad", "check_response", "compression", "rescue_breath"]
COLUMNS = ["frame", "landmark", "x", "y", "z", "visibility"]

TARGET_FPS = 30.0
STRIDE = 15
UPPER = [0, 11, 12, 13, 14, 15, 16, 23, 24]   # nose, shoulders, elbows, wrists, hips
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7]          # left/right swap inside UPPER
MIRROR33 = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9] + [j for a in range(11, 33, 2) for j in (a + 1, a)]  # all 33 joints
# Motion channels: displacement from the window's mean pose. In normalised
# coordinates it is about 9 times smaller than the pose itself (std 0.058 vs
# 0.517 on the training windows), so it is scaled up to the same size.
MOTION_SCALE = 9.0

EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 1e-3


# ---------------------------------------------------------------- data
class Segment:
    """One labelled clip (one .npz file = one CPR step cut from one video)."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.stem
        self.label = self.path.parent.name
        m = re.match(rf"^(.+)_{re.escape(self.label)}_\d+$", self.name)
        self.video_id = m.group(1) if m else self.name.split("_")[0]
        f = np.load(self.path, allow_pickle=True)
        data = np.asarray(f["data"], dtype=float)
        order = np.lexsort((data[:, 1], data[:, 0]))      # sort by frame, then landmark
        data = data[order]
        self.frames = np.unique(data[:, 0]).astype(int)   # video frames where a person was found
        n = len(self.frames)
        self.raw = data[:, 2:5].reshape(n, 33, 3)
        self.fps = float(f["fps"]) if "fps" in f.files else 30.0


def load_segments(folder):
    folder = Path(folder)
    return [Segment(p) for p in sorted(folder.glob("*/*.npz"))]


# ---------------------------------------------------------------- preprocessing
def lowpass(seq, fps, cutoff=4.0, order=4):
    """Zero-phase 4th-order Butterworth low-pass (Assignment 02 filter).
    4 Hz keeps chest compressions (about 2 Hz) and removes faster jitter."""
    b, a = butter(order, cutoff / (fps / 2), btype="low")
    if len(seq) <= 3 * max(len(a), len(b)):
        return seq
    return filtfilt(b, a, seq, axis=0)


def resample(seq, fps, target=TARGET_FPS):
    """Linear interpolation to 30 fps, so 30 frames always mean 1 second."""
    if abs(fps - target) < 1e-3:
        return seq
    n = int(round((len(seq) - 1) * target / fps)) + 1
    old, new = np.arange(len(seq)) / fps, np.arange(n) / target
    flat = seq.reshape(len(seq), -1)
    out = np.column_stack([np.interp(new, old, flat[:, k]) for k in range(flat.shape[1])])
    return out.reshape(n, *seq.shape[1:])


def normalize(clip, idx=(1, 2, 7, 8)):
    """clip: (T, 9, 3) in UPPER order.
    Hip centre (window mean) -> origin, torso length -> 1, and rotate around the
    vertical axis so the shoulder line points along x. Window means (not
    per-frame values) are used, so the motion inside the window is kept."""
    ls, rs, lh, rh = idx                     # (1, 2, 7, 8) in UPPER order, (11, 12, 23, 24) for 33 joints
    hip = clip[:, [lh, rh]].mean(axis=(0, 1))
    shoulder = clip[:, [ls, rs]].mean(axis=(0, 1))
    scale = np.linalg.norm(shoulder - hip) + 1e-6
    v = (clip[:, ls] - clip[:, rs]).mean(axis=0)
    angle = np.arctan2(v[2], v[0])
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return (clip - hip) @ rot.T / scale


def inference_config(cfg):
    """Model config + prediction-time options from results/final_config.json
    (E12: missing-frame handling is applied whenever windows are built for prediction)."""
    import json
    path = RESULTS / "final_config.json"
    extra = json.load(open(path, encoding="utf-8")).get("inference", {}) if path.exists() else {}
    return {**cfg, **extra}


MAX_GAP_S = 0.5     # E12: gaps up to 0.5 s are interpolated, longer gaps cut the clip


def split_runs(seg, max_gap_s=MAX_GAP_S):
    """E12 (missing frames): MediaPipe found no person in some frames.
    Before E12 these frames were simply dropped, so the frames on both sides
    were glued together and the motion inside a window was distorted.
    Now: a short gap (<= 0.5 s) is filled by linear interpolation, and a long
    gap splits the clip into separate runs; no window crosses a long gap.
    Returns [(first video frame, (T, 33, 3) sequence with no missing frame)]."""
    f, raw = seg.frames, seg.raw
    cut = np.where(np.diff(f) - 1 > max_gap_s * seg.fps)[0]
    runs = []
    for idx in np.split(np.arange(len(f)), cut + 1):
        ff = f[idx]
        full = np.arange(ff[0], ff[-1] + 1)
        flat = raw[idx].reshape(len(idx), -1)
        filled = np.column_stack([np.interp(full, ff, flat[:, k]) for k in range(flat.shape[1])])
        runs.append((int(ff[0]), filled.reshape(len(full), 33, 3)))
    return runs


def make_windows(seg, cfg, return_starts=False):
    """One segment -> array of windows (n, T, J, 3) following the config.
    return_starts=True also returns the video frame where each window starts."""
    fps = seg.fps
    L = cfg.get("seq_len", 30)
    if cfg.get("gaps"):
        runs = split_runs(seg)
    else:
        runs = [(None, seg.raw)]
    wins, starts = [], []
    for first, seq in runs:
        if cfg.get("post"):
            seq = lowpass(seq, fps)
        step = fps / TARGET_FPS if cfg.get("fps30") else 1.0   # source frames per sequence frame
        if cfg.get("fps30"):
            seq = resample(seq, fps)
        for st in range(0, len(seq) - L + 1, STRIDE):
            wins.append(seq[st:st + L])
            src = int(round(st * step))
            starts.append(first + src if first is not None else int(seg.frames[min(src, len(seg.frames) - 1)]))
    if not wins:                                     # clip shorter than one window
        J = 9 if cfg.get("upper") else 33
        J = J * 2 if cfg.get("motion") else J
        empty = np.zeros((0, L, J + (1 if cfg.get("hand") else 0), 3), np.float32)
        return (empty, np.zeros(0, int)) if return_starts else empty
    wins = np.stack(wins)
    if cfg.get("upper"):
        wins = wins[:, :, UPPER]
    if cfg.get("norm"):
        idx = (1, 2, 7, 8) if wins.shape[2] == 9 else (11, 12, 23, 24)
        wins = np.stack([normalize(w, idx) for w in wins])
    if cfg.get("motion"):
        disp = (wins - wins.mean(axis=1, keepdims=True)) * MOTION_SCALE
        wins = np.concatenate([wins, disp], axis=2)          # (n, T, 18, 3): pose + motion
    if cfg.get("hand"):
        wins = np.concatenate([wins, hand_features(wins)], axis=2)   # (n, T, 19, 3)
    wins = wins.astype(np.float32)
    return (wins, np.array(starts)) if return_starts else wins


def hand_features(wins):
    """E11: one extra 'joint' with three hand features that separate
    check_response from compression (wins in normalised UPPER order):
      [0] distance between the wrists (compression: hands together)
      [1] wrist height relative to the hips
      [2] rhythm: share of the wrists' vertical motion at about 2 Hz
          (compression = 100-120 per minute), same value for the whole window."""
    lw, rw = wins[:, :, 5], wins[:, :, 6]
    dist = np.linalg.norm(lw - rw, axis=-1)
    height = (lw[..., 1] + rw[..., 1]) / 2
    y = height - height.mean(axis=1, keepdims=True)
    P = np.abs(np.fft.rfft(y, axis=1)) ** 2
    f = np.fft.rfftfreq(wins.shape[1], 1 / TARGET_FPS)
    band = (f > 0.5) & (f <= 4.0)
    near2 = (f >= 1.5) & (f <= 2.5)
    rhythm = P[:, near2].sum(1) / (P[:, band].sum(1) + 1e-8)
    rhythm = np.repeat(rhythm[:, None], wins.shape[1], axis=1)
    return np.stack([dist, height, rhythm], axis=-1)[:, :, None, :]


def build_dataset(segments, cfg):
    X, y, g, seg_idx = [], [], [], []
    for i, seg in enumerate(segments):
        w = make_windows(seg, cfg)
        X.append(w)
        y += [LABELS.index(seg.label)] * len(w)
        g += [seg.video_id] * len(w)
        seg_idx += [i] * len(w)
    return (np.concatenate(X), np.array(y, np.int64), np.array(g), np.array(seg_idx))


def mirrored(X):
    """Left/right flip: negate x and swap left/right joints.
    Works for 9 (UPPER) or 33 joints, with motion channels (x2) and hand features (+1)."""
    J = X.shape[2]
    base = 33 if J in (33, 66) else 9
    m = MIRROR33 if base == 33 else MIRROR
    idx = list(m)
    if J >= 2 * base:
        idx += [base + i for i in m]
    if J == 2 * base + 1:
        idx += [2 * base]                    # hand features are left/right symmetric
    Y = X[:, :, idx].copy()
    Y[..., 0] *= -1
    if J == 19:
        Y[:, :, 18, 0] *= -1                 # wrist distance is not an x coordinate
    return Y


def static(X):
    """Motion test: replace every frame of a window by the window's mean pose.
    Motion channels (if any) become zero, exactly as they would for a still pose."""
    S = np.repeat(X.mean(axis=1, keepdims=True), X.shape[1], axis=1)
    if X.shape[2] in (18, 19):
        S[:, :, 9:18] = 0.0
    if X.shape[2] == 66:
        S[:, :, 33:] = 0.0
    if X.shape[2] == 19:
        S[:, :, 18, 2] = 0.0                 # no rhythm in a still pose
    return S


# ---------------------------------------------------------------- models
class ActionMLP(nn.Module):
    """Provided baseline: the whole window is flattened into one vector."""

    def __init__(self, input_size, num_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):            # x: (B, T, J, 3)
        return self.net(x)


class ActionCNN(nn.Module):
    """1D-CNN over time. Kernels slide along the frame axis, so the same
    local movement (e.g. one compression) is detected wherever it occurs in
    the window; global average pooling makes the result position-free."""

    def __init__(self, n_features, num_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(128, num_classes),
        )

    def forward(self, x):            # x: (B, T, J, 3) -> (B, J*3, T)
        x = x.flatten(2).transpose(1, 2)
        return self.net(x)


class ActionLSTM(nn.Module):
    """LSTM reads the window frame by frame and keeps a memory (cell state);
    the last hidden state summarises the whole movement."""

    def __init__(self, n_features, num_classes=4, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, num_classes))

    def forward(self, x):            # x: (B, T, J, 3) -> (B, T, J*3)
        out, _ = self.lstm(x.flatten(2))
        return self.head(out[:, -1])


def make_model(kind, sample_shape):
    T, J, C = sample_shape
    if kind == "mlp":
        return ActionMLP(T * J * C)
    if kind == "cnn":
        return ActionCNN(J * C)
    if kind == "lstm":
        return ActionLSTM(J * C)
    raise ValueError(kind)


# ---------------------------------------------------------------- training
def fit(X, y, cfg, seed):
    """Train one model with fixed epochs (no epoch selection on validation)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if cfg.get("mirror"):
        X, y = np.concatenate([X, mirrored(X)]), np.concatenate([y, y])
    model = make_model(cfg.get("model", "mlp"), X.shape[1:])
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    weight = torch.tensor(1.0 / np.bincount(y, minlength=len(LABELS))[y], dtype=torch.float)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(EPOCHS):
        model.train()
        if cfg.get("balance"):
            order = torch.multinomial(weight, len(y), replacement=True)
        else:
            order = torch.randperm(len(y))
        for batch in order.split(BATCH_SIZE):
            if len(batch) < 2:
                continue
            opt.zero_grad()
            loss_fn(model(Xt[batch]), yt[batch]).backward()
            opt.step()
    model.eval()
    return model


def predict_proba(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(np.ascontiguousarray(X))), 1).numpy()


def scores(pred, y):
    recall = [float((pred[y == i] == i).mean()) if (y == i).any() else float("nan")
              for i in range(len(LABELS))]
    out = {"acc": float((pred == y).mean()), "balanced": float(np.nanmean(recall))}
    for c, r in zip(LABELS, recall):
        out[f"recall_{c}"] = r
    return out
