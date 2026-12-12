import os
import numpy as np
import pandas as pd
from glob import glob
from scipy.signal import butter, filtfilt, detrend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser, POSE_CONNECTIONS

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
TEST_KEYPOINTS_DIR = os.path.join(ROOT, "data", "test_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)

GROUND_HZ = 0.5
CUTOFF_HZ = 4.0
ORDER = 4


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def load_fps(npz_path):
    f = np.load(npz_path, allow_pickle=True)
    return float(f["fps"]) if "fps" in f else 30.0


def lowpass(x, fps, cutoff, order):
    b, a = butter(order, cutoff, btype="low", fs=fps)
    pad = min(3 * max(len(a), len(b)), len(x) - 1)
    return filtfilt(b, a, x, axis=0, padlen=pad)


def estimate_ground(raw_seq, fps, hz=GROUND_HZ):
    foot_y = np.minimum(raw_seq[:, 31, 1], raw_seq[:, 32, 1])
    return lowpass(foot_y, fps, hz, order=2)


def create_enhanced_target(raw_seq, fps, ground_hz=GROUND_HZ, cutoff=CUTOFF_HZ):
    seq = raw_seq.copy()

    seq[:, :, 1] -= estimate_ground(raw_seq, fps, ground_hz)[:, None]


    return lowpass(seq, fps, cutoff, ORDER)


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

EXAMPLE = "klifesave_compression_01"
FAST = "miramar_compression_01"
FEET = [31, 32]
ARMS = [13, 14, 15, 16]
WRISTS = [15, 16]
BONES = [(11, 13), (12, 14), (13, 15), (14, 16), (23, 25), (24, 26), (25, 27), (26, 28)]


def jitter(seq, fps):
    acc = np.diff(seq[:, ARMS], n=2, axis=0) * fps ** 2
    return np.linalg.norm(acc, axis=2).mean()


def bone_cv(seq):
    out = []
    for a, b in BONES:
        length = np.linalg.norm(seq[:, a] - seq[:, b], axis=1)
        out.append(length.std() / length.mean())
    return np.mean(out)


def foot_error(seq):
    return 100 * np.abs(seq[:, FEET, 1].min(axis=1)).mean()


def compression_amplitude(seq, fps):
    x = detrend(seq[:, WRISTS, 1].mean(axis=1))
    spec, freq = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / fps)
    spec[(freq < 1.5) | (freq > 2.5)] = 0
    return np.sqrt(2) * np.fft.irfft(spec, n=len(x)).std()


def load_motions():
    motions = []
    for split, folder in (("train", RAW_KEYPOINTS_DIR), ("test", TEST_KEYPOINTS_DIR)):
        for path in sorted(glob(f"{folder}/**/*.npz", recursive=True)):
            data = np.load(path, allow_pickle=True)["data"]
            vis = data[np.isin(data[:, 1], [27, 28, 29, 30, 31, 32])][:, [0, 5]]
            per_frame = pd.DataFrame(vis, columns=["f", "v"]).groupby("f")["v"].mean()
            motions.append({"name": os.path.basename(path)[:-4], "class": os.path.basename(os.path.dirname(path)),
                            "split": split, "fps": load_fps(path), "raw": load_raw_keypoints(path),
                            "feet_hidden": bool((per_frame < 0.5).mean() > 0.5)})
    return motions


def shift(raw, ground):
    seq = raw.copy()
    seq[:, :, 1] -= np.reshape(ground, (-1, 1))
    return seq


def compare_methods(motions):
    rows = []
    for m in motions:
        raw, fps = m["raw"], m["fps"]
        foot = raw[:, FEET, 1].min(axis=1)
        provided = create_height_corrected_target(raw)
        methods = {
            "raw": raw,
            "A provided": provided,
            "B no clamp": shift(raw, foot),
            "C one value": shift(raw, np.median(foot)),
            "C slow 0.25 Hz": shift(raw, estimate_ground(raw, fps, 0.25)),
            "C slow 0.5 Hz": shift(raw, estimate_ground(raw, fps, 0.5)),
            "C slow 1 Hz": shift(raw, estimate_ground(raw, fps, 1.0)),
            "A + 4 Hz": lowpass(provided, fps, CUTOFF_HZ, ORDER),
            "D modified": create_enhanced_target(raw, fps),
        }
        for k, v in methods.items():
            rows.append([m["name"], m["class"], m["split"], m["feet_hidden"], k, jitter(v, fps), bone_cv(v), foot_error(v)])
    df = pd.DataFrame(rows, columns=["name", "class", "split", "feet_hidden", "method", "jitter", "bone_cv", "foot_error_cm"])
    raw_jitter = df[df["method"] == "raw"].set_index("name")["jitter"]
    df["jitter_ratio"] = df["jitter"] / df["name"].map(raw_jitter)
    df.to_csv(os.path.join(OUT_DIR, "compare_methods.csv"), index=False)

    cols = ["jitter", "bone_cv", "foot_error_cm"]
    print("\n[방법별 평균]")
    print(df.groupby(["split", "method"], sort=False)[cols].mean().round(3).to_string())
    g = df.groupby("method", sort=False)["jitter_ratio"]
    print("\n[raw 대비 떨림, 전체 구간]")
    print(pd.DataFrame({"median": g.median(), "worse": g.apply(lambda x: (x > 1.0001).sum()),
                        "better": g.apply(lambda x: (x < 0.9999).sum()), "n": g.size()}).round(3).to_string())
    main3 = df[df["method"].isin(["raw", "A provided", "A + 4 Hz", "D modified"])]
    print("\n[동작별]")
    print(main3.pivot_table(index="class", columns="method", values=["jitter", "bone_cv"]).round(3).to_string())
    print("\n[발이 가려졌는지]")
    print(main3.pivot_table(index="feet_hidden", columns="method", values="jitter").round(1).to_string(),
          df[df["method"] == "raw"]["feet_hidden"].value_counts().to_dict())
    d = df[df["method"] == "D modified"].sort_values("foot_error_cm", ascending=False)
    print("\n[발 오차] 평균", round(d["foot_error_cm"].mean(), 2), "\n", d[["name", "foot_error_cm"]].head(3).round(1).to_string(index=False))
    return df


def compare_cutoff(motions):
    rows = []
    for m in motions:
        if m["split"] != "train" or m["class"] != "compression":
            continue
        base = shift(m["raw"], estimate_ground(m["raw"], m["fps"]))
        for cutoff, order in [(2, 4), (3, 4), (4, 4), (6, 4), (8, 4), (4, 2), (4, 6)]:
            out = lowpass(base, m["fps"], cutoff, order)
            rows.append([m["name"], cutoff, order, 100 * (1 - jitter(out, m["fps"]) / jitter(base, m["fps"])),
                         100 * compression_amplitude(out, m["fps"]) / compression_amplitude(base, m["fps"])])
    df = pd.DataFrame(rows, columns=["name", "cutoff", "order", "jitter_reduction", "amplitude_kept"])
    df.to_csv(os.path.join(OUT_DIR, "compare_cutoff.csv"), index=False)
    g = df.groupby(["cutoff", "order"], sort=False)
    out = g[["jitter_reduction", "amplitude_kept"]].mean()
    out["amplitude_worst"] = g["amplitude_kept"].min()
    print("\n[차단 주파수, 차수] 압박 구간", df["name"].nunique(), "개 (%)")
    print(out.round(1).to_string())
    return df


TRIALS = [(0.5, 2.0), (0.5, 3.0), (1.0, 4.0), (0.5, 4.0)]


def try_values(motions):
    rows = []
    for number, (ground_hz, cutoff) in enumerate(TRIALS, 1):
        for m in motions:
            if m["split"] != "train":
                continue
            raw, fps = m["raw"], m["fps"]
            out = create_enhanced_target(raw, fps, ground_hz, cutoff)
            kept = np.nan
            if m["class"] == "compression":
                before = shift(raw, estimate_ground(raw, fps, ground_hz))
                kept = 100 * compression_amplitude(out, fps) / compression_amplitude(before, fps)
            rows.append([number, ground_hz, cutoff, m["name"], jitter(out, fps), bone_cv(out), foot_error(out), kept])
    df = pd.DataFrame(rows, columns=["trial", "ground_hz", "cutoff_hz", "name", "jitter", "bone_cv", "foot_error_cm", "amplitude_kept"])
    df.to_csv(os.path.join(OUT_DIR, "trials.csv"), index=False)
    g = df.groupby(["trial", "ground_hz", "cutoff_hz"])
    out = g[["jitter", "bone_cv", "foot_error_cm", "amplitude_kept"]].mean()
    out["amplitude_worst"] = g["amplitude_kept"].min()
    print("\n[값을 바꿔 가며 시도] train 평균")
    print(out.round(3).to_string())
    worst = df.loc[g["amplitude_kept"].idxmin(), ["trial", "name", "amplitude_kept"]]
    print(worst.round(1).to_string(index=False))

    m = next(x for x in motions if x["name"] == FAST)
    raw, fps = m["raw"], m["fps"]
    t = np.arange(len(raw)) / fps
    show = (t > 4) & (t < 7)
    fig, ax = plt.subplots(figsize=(5, 2.7))
    y = 100 * shift(raw, estimate_ground(raw, fps))[:, WRISTS, 1].mean(axis=1)
    ax.plot(t[show], y[show] - y[show].mean(), color="lightgray", linewidth=3, label="no filter")
    for cutoff in (2.0, 3.0, 4.0):
        y = 100 * create_enhanced_target(raw, fps, GROUND_HZ, cutoff)[:, WRISTS, 1].mean(axis=1)
        ax.plot(t[show], y[show] - y[show].mean(), linewidth=1.3, label=f"{cutoff:g} Hz")
    ax.set(xlabel="Time (s)", ylabel="Wrist height (cm)", title=f"{FAST} (fast compression)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    save(fig, "trials_wrist.png")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name), dpi=200)
    plt.close(fig)


def plot_graphs(methods, cutoff, m):
    c = cutoff[cutoff["order"] == 4].groupby("cutoff")[["amplitude_kept", "jitter_reduction"]].agg(["mean", "min"])
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(c.index, c["amplitude_kept"]["mean"], "o-", label="amplitude kept (mean)")
    ax.plot(c.index, c["amplitude_kept"]["min"], "o--", label="amplitude kept (worst)")
    ax.plot(c.index, c["jitter_reduction"]["mean"], "o-", label="jitter reduction")
    ax.axhline(95, color="gray", linestyle=":", linewidth=1)
    ax.set(xlabel="Cutoff (Hz)", ylabel="%", title="Cutoff frequency")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "cutoff.png")

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for k, n in (("A provided", "provided"), ("A + 4 Hz", "provided + 4 Hz"), ("D modified", "modified")):
        x = np.sort(methods[methods["method"] == k]["jitter_ratio"])
        ax.plot(range(1, len(x) + 1), x, ".-", label=n, markersize=4)
    ax.axhline(1, color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel="78 segments (sorted)", ylabel="jitter / raw jitter", title="Jitter compared with raw")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    save(fig, "jitter_ratio.png")

    raw, fps = m["raw"], m["fps"]
    t = np.arange(len(raw)) / fps
    show = (t > 5) & (t < 11)
    fig, ax = plt.subplots(figsize=(6, 2.1))
    ax.plot(t[show], 100 * raw[show][:, FEET, 1].min(axis=1), color="tab:orange", linewidth=1, label="provided (every frame)")
    ax.plot(t[show], 100 * estimate_ground(raw, fps)[show], color="tab:green", linewidth=2, label="modified (slower than 0.5 Hz)")
    ax.set(title="Ground height that is subtracted", xlabel="Time (s)", ylabel="cm")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "ground.png")


def draw_3d(ax, pts, color="tab:blue"):
    for a, b in POSE_CONNECTIONS:
        ax.plot(pts[[a, b], 0], pts[[a, b], 2], pts[[a, b], 1], color=color, linewidth=2)
    ax.scatter(pts[0, 0], pts[0, 2], pts[0, 1], color=color, s=25)
    ax.scatter(pts[FEET, 0], pts[FEET, 2], pts[FEET, 1], color="red", s=18)
    g = np.array([-0.5, 0.5])
    X, Z = np.meshgrid(g, g)
    ax.plot_surface(X, Z, np.zeros_like(X), color="gray", alpha=0.3)
    ax.set(xlim=(-0.5, 0.5), ylim=(-0.5, 0.5), zlim=(-0.5, 0.8))
    ax.set_box_aspect((1, 1, 1.3), zoom=1.12)
    ax.set_zlabel("y (m)", fontsize=8)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(labelsize=7)
    ax.view_init(elev=8, azim=-70)


def plot_before_after(m, seconds=3):
    raw, fps = m["raw"], m["fps"]
    n = min(int(seconds * fps), len(raw))
    s = (len(raw) - n) // 2
    data = {"raw": raw, "provided": create_height_corrected_target(raw), "modified": create_enhanced_target(raw, fps)}
    data = {k: v[s:s + n] for k, v in data.items()}

    fig, ax = plt.subplots(figsize=(6, 2.9))
    for k, v in data.items():
        y = 100 * v[:, WRISTS, 1].mean(axis=1)
        ax.plot(np.arange(n) / fps, y - y.mean(), label=k)
    ax.set(xlabel="Time (s)", ylabel="Wrist height (cm)", title=m["name"])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "wrist_height.png")

    fig = plt.figure(figsize=(3.2, 3.4))
    draw_3d(fig.add_subplot(111, projection="3d"), data["raw"][n // 2])
    fig.savefig(os.path.join(OUT_DIR, "raw_3d.png"), dpi=200)
    plt.close(fig)

    fig = plt.figure(figsize=(9, 3.6), dpi=100)
    axes = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
    fig.subplots_adjust(left=0, right=0.94, top=0.93, bottom=0.02, wspace=0.15)

    def draw(t):
        for ax, (k, v) in zip(axes, data.items()):
            ax.clear()
            draw_3d(ax, v[t])
            ax.set_title(k, fontsize=11)

    draw(n // 2)
    fig.savefig(os.path.join(OUT_DIR, "before_after.png"), dpi=200)
    FuncAnimation(fig, draw, frames=n).save(os.path.join(OUT_DIR, "before_after.gif"), writer=PillowWriter(fps=25))
    plt.close(fig)


def compare():
    motions = load_motions()
    print("\n비교한 구간", len(motions), "개")
    methods = compare_methods(motions)
    cutoff = compare_cutoff(motions)
    try_values(motions)
    example = next(m for m in motions if m["name"] == EXAMPLE)
    plot_graphs(methods, cutoff, example)
    plot_before_after(example)


def main():
    paths = sorted(glob(f"{RAW_KEYPOINTS_DIR}/**/*.npz", recursive=True))
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

        # ---------------------------------------
        # ---------------------------------------
        enhanced_seq = create_enhanced_target(raw_seq, load_fps(path))
        np.save(os.path.join(OUT_DIR, f"{base}_enhanced.npy"), enhanced_seq)
        export_unity_csv(enhanced_seq, os.path.join(OUT_DIR, f"{base}_enhanced.csv"))

    print("\nDone processing all keypoint files.")

    compare()

    # IF you want to visualize the output
    vis = PoseViser(fps=30)
    raw = np.load(os.path.join(OUT_DIR, f"{base}_enhanced.npy"))
    print(raw.shape)
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()
