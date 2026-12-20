"""
p4: demo. Predict the CPR step of one keypoint file with the final model.

Prints the predicted step for every 1-second window (every 0.5 s) with its
confidence, the clip-level answer (average of window probabilities), and
saves a per-frame label CSV (for Unity or a video overlay) and a timeline
plot. Windows below the confidence threshold are shown as "uncertain".

Run:  python scripts/p4_predict.py --input data/test_keypoints/compression/hyunmoon_compression_01.npz
      python scripts/p4_predict.py --input <file> --viser      (3D viewer, needs viser)
Out:  data/output/<clip>_labels.csv, data/output/<clip>_timeline.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from common import LABELS, STRIDE, Segment, inference_config, lowpass, make_windows, predict_proba, resample  # noqa: E402
from p5_evaluate import load_model  # noqa: E402

DEFAULT = ROOT / "data" / "test_keypoints" / "compression" / "hyunmoon_compression_01.npz"
THRESHOLD = 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT)
    ap.add_argument("--role", default="final", choices=["final", "baseline"])
    ap.add_argument("--viser", action="store_true")
    args = ap.parse_args()

    model, meta = load_model(args.role)
    cfg = inference_config(meta["config"])
    seg = Segment(args.input)
    W, starts = make_windows(seg, cfg, return_starts=True)
    if len(W) == 0:
        raise SystemExit("clip is shorter than one window")
    P = predict_proba(model, W)
    L = cfg.get("seq_len", 30)
    fps = seg.fps                                    # times below are in the source video
    span = int(round(L * (seg.fps / 30.0 if cfg.get("fps30") else 1.0)))   # window length in source frames
    first = int(seg.frames[0])

    print(f"\n{args.input.name}  ({meta['experiment']}, {len(W)} windows)")
    print(" time(s)  prediction        confidence")
    for i, p in enumerate(P):
        k = int(p.argmax())
        name = LABELS[k] if p[k] >= THRESHOLD else f"uncertain ({LABELS[k]})"
        print(f" {(starts[i] - first) / fps:6.1f}   {name:22s} {p[k]:.2f}")
    avg = P.mean(0)
    print("\nclip prediction:", LABELS[int(avg.argmax())], f"({avg.max():.2f})")
    if seg.label in LABELS:
        print("true label     :", seg.label)

    # per-frame labels: average the windows that cover each frame of the source video.
    # Frames no window covers (no person found for > 0.5 s) are labelled "no_person".
    n = int(max(starts) - first + span)
    acc, cnt = np.zeros((n, 4)), np.zeros(n)
    for st, p in zip(starts, P):
        acc[st - first:st - first + span] += p
        cnt[st - first:st - first + span] += 1
    frame_p = acc / np.maximum(cnt, 1)[:, None]
    out = ROOT / "data" / "output"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"frame": first + np.arange(n), "time_s": np.arange(n) / fps,
                  "label": [LABELS[k] if c > 0 else "no_person" for k, c in zip(frame_p.argmax(1), cnt)],
                  "confidence": frame_p.max(1),
                  **{f"p_{c}": frame_p[:, j] for j, c in enumerate(LABELS)}}).to_csv(out / f"{seg.name}_labels.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 2.6))
    t = np.arange(n) / fps
    for j, c in enumerate(LABELS):
        ax.plot(t, frame_p[:, j], label=c, lw=2 if c == seg.label else 1.2)
    ax.axhline(THRESHOLD, color="grey", ls="--", lw=1)
    ax.set_ylim(0, 1.05); ax.set_xlabel("time (s)"); ax.set_ylabel("probability")
    ax.set_title(f"{seg.name}: true = {seg.label}")
    ax.legend(fontsize=8, ncol=4, loc="lower right")
    fig.tight_layout(); fig.savefig(out / f"{seg.name}_timeline.png", dpi=130)
    print(f"saved data/output/{seg.name}_labels.csv and _timeline.png")

    if args.viser:
        from utils.viser_test import PoseViser
        seq = seg.raw
        if cfg.get("post"):
            seq = lowpass(seq, seg.fps)
        if cfg.get("fps30"):
            seq = resample(seq, seg.fps)
        vis = PoseViser(fps=30)
        vis.server.gui.add_text("Predicted step", initial_value=LABELS[int(avg.argmax())], disabled=True)
        vis.server.gui.add_number("Confidence", initial_value=float(avg.max()), disabled=True)
        vis.play_sequence(seq)


if __name__ == "__main__":
    main()
