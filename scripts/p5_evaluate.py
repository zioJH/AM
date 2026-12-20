"""
p5: evaluate the baseline and the final model on the test videos.

Test A = 2 YouTube channels never used for training or model selection.
Test B = clips filmed by me (data/test_b_keypoints), evaluated if present.

Run:  python scripts/p5_evaluate.py
Out:  results/<role>_<split>_confusion_matrix.png, *_report.txt,
      *_windows.csv (every window: true, predicted, confidence),
      results/final_<split>_timelines.png (where the model is wrong),
      results/test_summary.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CHECKPOINTS, DATA, LABELS, RESULTS, make_model, predict_proba, scores  # noqa: E402

SHORT = {"aed_pad": "aed", "check_response": "check", "compression": "compress", "rescue_breath": "breath"}


def load_model(role):
    with open(CHECKPOINTS / f"{role}.json", encoding="utf-8") as f:
        meta = json.load(f)
    model = make_model(meta["config"]["model"], tuple(meta["input_shape"]))
    model.load_state_dict(torch.load(CHECKPOINTS / f"{role}.pth", map_location="cpu", weights_only=True))
    model.eval()
    return model, meta


def timelines(df, path, title):
    clips = list(dict.fromkeys(df["clip"]))
    cols = 3
    rows = int(np.ceil(len(clips) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 2.1 * rows), squeeze=False)
    colors = {i: c for i, c in enumerate(["#1b9e77", "#d95f02", "#7570b3", "#e7298a"])}
    for ax, clip in zip(axes.flat, clips):
        d = df[df["clip"] == clip]
        t = np.arange(len(d)) * 0.5                       # window start in seconds (stride 15 @ 30 fps)
        ok = d["pred"].values == d["true"].values
        ax.bar(t, d["confidence"], width=0.45, color=[colors[p] for p in d["pred"]], edgecolor=["none" if o else "black" for o in ok],
               linewidth=1.2, hatch=None)
        for x, o in zip(t, ok):
            if not o:
                ax.text(x, 1.02, "x", ha="center", va="bottom", fontsize=9, color="red")
        ax.set_ylim(0, 1.15)
        ax.set_title(f"{clip}  (true: {d["true_name"].iloc[0]})", fontsize=9)
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(clips):]:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[i]) for i in range(4)]
    fig.legend(handles, LABELS, loc="upper right", ncol=4, fontsize=9)
    fig.suptitle(f"{title}: bar = predicted class (colour) and confidence, red x = wrong window", fontsize=10, x=0.01, ha="left")
    fig.supxlabel("time in clip (s)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {}
    splits = [s for s in ("test", "test_b") if (DATA / "dataset" / f"final_{s}.npz").exists()]
    for role in ("baseline", "final"):
        model, meta = load_model(role)
        for split in splits:
            d = np.load(DATA / "dataset" / f"{role}_{split}.npz")
            P = predict_proba(model, d["X"])
            pred, y = P.argmax(1), d["y"]
            df = pd.DataFrame({"clip": d["clip"], "true": y, "true_name": [LABELS[i] for i in y],
                               "pred": pred, "pred_name": [LABELS[i] for i in pred], "confidence": P.max(1)})
            df.to_csv(RESULTS / f"{role}_{split}_windows.csv", index=False)
            clip_true = df.groupby("clip", sort=False)["true"].first()
            clip_pred = pd.Series({c: P[(df["clip"] == c).values].mean(0).argmax() for c in clip_true.index})
            s = scores(pred, y)
            s["clip_acc"] = float((clip_pred == clip_true).mean())
            s["n_windows"], s["n_clips"] = int(len(y)), int(len(clip_true))
            s["experiment"] = meta["experiment"]
            summary[f"{role}_{split}"] = s
            cm = confusion_matrix(y, pred, labels=range(4))
            fig, ax = plt.subplots(figsize=(6, 5.2))
            ConfusionMatrixDisplay(cm, display_labels=[SHORT[c] for c in LABELS]).plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set_title(f"{role} ({meta['experiment']}) on {split}: acc {s['acc']:.2f}, balanced {s['balanced']:.2f}", fontsize=9)
            fig.tight_layout()
            fig.savefig(RESULTS / f"{role}_{split}_confusion_matrix.png", dpi=150)
            plt.close(fig)
            with open(RESULTS / f"{role}_{split}_report.txt", "w", encoding="utf-8") as f:
                f.write(classification_report(y, pred, labels=range(4), target_names=LABELS, digits=3, zero_division=0))
            if role == "final":
                timelines(df, RESULTS / f"final_{split}_timelines.png", f"final model on {split}")
            print(f"{role:8s} {split:6s} acc {s['acc']:.3f}  balanced {s['balanced']:.3f}  clips {s['clip_acc']:.3f}  "
                  f"check recall {s['recall_check_response']:.3f}")
    with open(RESULTS / "test_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
