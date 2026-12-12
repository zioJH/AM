"""
Evaluate the trained MLP on the held-out test videos (data/test_keypoints).

Test videos (royallife, hyunmoon) are never used for training or validation,
so this is the honest generalization score.

Outputs (results/):
  - test_accuracy.txt          window-level and video-level accuracy
  - classification_report.txt  precision / recall / F1 per class
  - confusion_matrix.png       window-level confusion matrix
  - test_predictions.csv       per-clip prediction (averaged over windows)

Usage:
  python scripts/p5_evaluate.py
"""

from pathlib import Path
import sys
import json
import csv

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p2_create_dataset import load_raw_keypoints, create_sequences  # noqa: E402
from p3_train_mlp import ActionMLP  # noqa: E402

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
TEST_DIR = ROOT / "data" / "test_keypoints"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix,
        ConfusionMatrixDisplay,
    )
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    model = ActionMLP(num_classes=len(labels))
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    )
    model.eval()

    y_true_win, y_pred_win = [], []
    rows = []

    for class_dir in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
        if class_dir.name not in labels:
            continue
        true_id = labels[class_dir.name]

        for path in sorted(class_dir.glob("*.npz")):
            motion = load_raw_keypoints(path)
            seqs = create_sequences(motion)
            if not seqs:
                print(f"Skipped (too short): {path.name}")
                continue

            X = torch.tensor(np.asarray(seqs, dtype=np.float32))
            with torch.no_grad():
                prob = torch.softmax(model(X), dim=1).numpy()

            win_pred = prob.argmax(axis=1)
            y_true_win.extend([true_id] * len(win_pred))
            y_pred_win.extend(win_pred.tolist())

            clip_pred = int(prob.mean(axis=0).argmax())
            rows.append([
                path.name, class_names[true_id], class_names[clip_pred],
                len(seqs), f"{prob.mean(axis=0)[clip_pred]:.3f}",
                "O" if clip_pred == true_id else "X",
            ])

    y_true_win = np.array(y_true_win)
    y_pred_win = np.array(y_pred_win)

    win_acc = accuracy_score(y_true_win, y_pred_win)
    clip_acc = np.mean([r[-1] == "O" for r in rows])

    report = classification_report(
        y_true_win, y_pred_win,
        labels=list(range(len(class_names))),
        target_names=class_names, digits=3, zero_division=0,
    )

    cm = confusion_matrix(
        y_true_win, y_pred_win, labels=list(range(len(class_names)))
    )
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title(f"Test confusion matrix (window acc = {win_acc:.1%})")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "confusion_matrix.png", dpi=150)

    with open(RESULT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    with open(RESULT_DIR / "test_accuracy.txt", "w", encoding="utf-8") as f:
        f.write(f"Test windows: {len(y_true_win)}\n")
        f.write(f"Window-level accuracy: {win_acc:.4f}\n")
        f.write(f"Test clips: {len(rows)}\n")
        f.write(f"Clip-level accuracy (avg prob over windows): {clip_acc:.4f}\n")

    with open(RESULT_DIR / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "true", "predicted", "windows", "confidence", "correct"])
        w.writerows(rows)

    print(report)
    print(f"Window-level accuracy: {win_acc:.3f}")
    print(f"Clip-level accuracy:   {clip_acc:.3f}")
    print(f"Saved results to {RESULT_DIR}")


if __name__ == "__main__":
    main()
