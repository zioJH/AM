"""
Figures for the report from results/experiments/*.csv.

Run:  python scripts/make_figures.py
Out:  results/fig_experiments.png  (E0 -> E9, CV balanced accuracy and test accuracy)
      results/fig_motion_test.png  (normal vs static input per model: does the model use motion?)
      results/fig_check_recall.png (check_response recall per experiment)
      results/fig_cv_confusion_<exp>.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABELS, RESULTS  # noqa: E402

EXP = RESULTS / "experiments"
BLUE, GREY, ORANGE = "#2563eb", "#9ca3af", "#ea580c"
SHORT = {"aed_pad": "aed", "check_response": "check", "compression": "compress", "rescue_breath": "breath"}


def main():
    runs = pd.read_csv(EXP / "runs.csv")
    order = list(dict.fromkeys(runs.exp))
    g = runs.groupby("exp", sort=False)
    m, s = g.mean(numeric_only=True).loc[order], g.std(numeric_only=True).loc[order]
    x = np.arange(len(order))
    labels = [e.replace(" ", "\n", 1) for e in order]

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.errorbar(x, m.cv_balanced, yerr=s.cv_balanced, fmt="-o", color=BLUE, lw=2.4, capsize=3, label="CV balanced accuracy (selection)")
    ax.plot(x, m.test_acc, "-o", color=GREY, lw=2, label="test A accuracy (report only)")
    ax.plot(x, m.test_balanced, "--o", color=GREY, lw=1.2, ms=4, label="test A balanced accuracy")
    ax.axhline(m.majority_test.iloc[0], color=ORANGE, ls=":", lw=1.2)
    ax.text(x[-1], m.majority_test.iloc[0] - 0.012, "test A: always 'compression'", ha="right", va="top", fontsize=8, color=ORANGE)
    for xi, v in zip(x, m.cv_balanced):
        ax.text(xi + 0.12, v - 0.035, f"{v:.3f}", ha="left", fontsize=8, color=BLUE)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0.35, 1.0)
    ax.grid(axis="y", color="#e5e7eb")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Experiment chain: one change per step (leave-one-video-out CV, 3 seeds)", fontsize=10)
    fig.tight_layout(); fig.savefig(RESULTS / "fig_experiments.png", dpi=150); plt.close(fig)

    # motion test: normal vs static for the models
    pick = [e for e in order if e.split()[0] in ("E6", "E7", "E8", "E9", "E10")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.38
    xx = np.arange(len(pick))
    ax.bar(xx - w / 2, m.loc[pick, "cv_balanced"], w, color=BLUE, label="normal input")
    ax.bar(xx + w / 2, m.loc[pick, "cv_static_balanced"], w, color=GREY, label="static input (mean pose, motion removed)")
    for xi, a, b in zip(xx, m.loc[pick, "cv_balanced"], m.loc[pick, "cv_static_balanced"]):
        ax.text(xi - w / 2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(xi + w / 2, b + 0.01, f"{b:.2f}", ha="center", fontsize=8)
        ax.text(xi, max(a, b) + 0.07, f"drop {a - b:+.2f}", ha="center", fontsize=8, color=ORANGE)
    ax.set_xticks(xx, [p.replace(" ", "\n", 1) for p in pick], fontsize=8)
    ax.set_ylim(0, 1.0); ax.set_ylabel("CV balanced accuracy")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Motion test: a large drop means the model really uses motion", fontsize=10)
    fig.tight_layout(); fig.savefig(RESULTS / "fig_motion_test.png", dpi=150); plt.close(fig)

    # check_response recall
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(x, m.cv_recall_check_response, "-o", color=BLUE, lw=2, label="CV recall of check_response")
    ax.plot(x, m.test_recall_check_response, "-o", color=GREY, lw=2, label="test A recall of check_response")
    ax.set_xticks(x, labels, fontsize=8); ax.set_ylim(0, 1); ax.grid(axis="y", color="#e5e7eb")
    ax.legend(fontsize=8); ax.set_title("The hardest label: check_response", fontsize=10)
    fig.tight_layout(); fig.savefig(RESULTS / "fig_check_recall.png", dpi=150); plt.close(fig)

    cms = pd.read_csv(EXP / "confusion.csv")
    for e in [o for o in order if o.split()[0] in ("E0", "E6", "E7", "E8", "E9", "E10")]:
        d = cms[(cms.exp == e) & (cms.split == "cv")]
        mat = d.groupby("true", sort=False)[[f"pred_{c}" for c in LABELS]].mean().loc[LABELS].to_numpy()
        norm = mat / mat.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(4.6, 4.0))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=10, color="white" if norm[i, j] > 0.55 else "black")
        ax.set_xticks(range(4), [SHORT[c] for c in LABELS], fontsize=9)
        ax.set_yticks(range(4), [SHORT[c] for c in LABELS], fontsize=9)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{e}: CV (row-normalised, 3 seeds)", fontsize=9)
        fig.tight_layout(); fig.savefig(RESULTS / f"fig_cv_confusion_{e.split()[0]}.png", dpi=150); plt.close(fig)
    print("figures saved in results/")


if __name__ == "__main__":
    main()
