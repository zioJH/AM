"""
p6 (E13, after the written exam): CPR order smoothing on top of the final model.

CPR follows an order: check_response comes first, then compression,
rescue breaths and the AED alternate. A single 1-second window cannot know
this, so the window probabilities are combined over the whole session with
a hidden Markov model (Viterbi):
  * every 0.5 s window most likely stays in the same step (0.95),
  * after check_response the session moves on to compression / breath / AED,
  * going BACK to check_response once the session has moved on is unlikely.
The transition values come from the CPR procedure, not from test results.

Sessions:
  test A  clips of each test video joined in their real time order
  test B  my clips joined in CPR order per camera angle (01 front, 02, 03),
          as one practice session would be filmed
Skip test: the same sessions WITHOUT the check_response clips. A good prior
must not invent a check_response step that never happened.

Run:  python scripts/p6_sequence.py
Out:  results/final_<split>_sequence.csv, results/sequence_summary.json,
      results/fig_sequence.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABELS, RESULTS, TEST_B_DIR, TEST_DIR, inference_config, load_segments, make_windows, predict_proba, scores  # noqa: E402
from p5_evaluate import load_model  # noqa: E402

A, C, K, R = 0, 1, 2, 3          # aed_pad, check_response, compression, rescue_breath
STAY = 0.95
# from \\ to       aed    check  compr  breath
MOVE = np.array([[0.0,   0.005, 0.03,  0.015],   # aed_pad
                 [0.01,  0.0,   0.03,  0.01],    # check_response -> move on
                 [0.02,  0.005, 0.0,   0.025],   # compression
                 [0.015, 0.005, 0.03,  0.0]])    # rescue_breath
TRANS = MOVE + np.eye(4) * STAY
TRANS /= TRANS.sum(1, keepdims=True)
START = np.array([0.15, 0.55, 0.15, 0.15])       # a session usually starts with check_response

# real time order of the test A clips (start times in p1_create_raw_keypoints.py)
ORDER_A = {
    "hyunmoon": ["check_response_01", "compression_01", "aed_pad_01", "rescue_breath_01"],
    "royallife": ["check_response_01", "check_response_02", "compression_01", "rescue_breath_01",
                  "compression_02", "rescue_breath_02", "aed_pad_01", "aed_pad_02"],
}
ORDER_B = {f"me_angle{n}": [f"{c}_{n}" for c in ("check_response", "compression", "rescue_breath", "aed_pad")]
           for n in ("01", "02", "03")}


def viterbi(P):
    """P: (n, 4) window probabilities -> most likely step sequence."""
    lp, lt = np.log(P + 1e-9), np.log(TRANS)
    n = len(P)
    score = np.log(START) + lp[0]
    back = np.zeros((n, 4), int)
    for t in range(1, n):
        cand = score[:, None] + lt
        back[t] = cand.argmax(0)
        score = cand.max(0) + lp[t]
    path = [int(score.argmax())]
    for t in range(n - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return np.array(path[::-1])


def session_rows(model, cfg, segs, order, prefix_of):
    by_name = {s.name: s for s in segs}
    rows = []
    for session, clips in order.items():
        for c in clips:
            seg = by_name.get(f"{prefix_of(session)}_{c}")
            if seg is None:
                continue
            X, starts = make_windows(seg, cfg, return_starts=True)
            if len(X) == 0:
                continue
            P = predict_proba(model, X)
            for i in range(len(X)):
                rows.append({"session": session, "clip": seg.name, "true": LABELS.index(seg.label),
                             "start_frame": int(starts[i]), **{f"p_{l}": P[i, j] for j, l in enumerate(LABELS)}})
    return pd.DataFrame(rows)


def smooth(df):
    out = []
    for _, g in df.groupby("session", sort=False):
        P = g[[f"p_{l}" for l in LABELS]].values
        g = g.copy()
        g["pred"] = P.argmax(1)
        g["smooth"] = viterbi(P)
        out.append(g)
    df = pd.concat(out)
    df["pred_name"] = [LABELS[i] for i in df["pred"]]
    df["smooth_name"] = [LABELS[i] for i in df["smooth"]]
    df["confidence"] = df[[f"p_{l}" for l in LABELS]].max(axis=1)
    return df


def main():
    model, meta = load_model("final")
    cfg = inference_config(meta["config"])
    summary, figs = {"experiment": meta["experiment"], "stay": STAY}, []
    splits = [("test", TEST_DIR, ORDER_A, lambda s: s)]
    if TEST_B_DIR.exists():
        splits.append(("test_b", TEST_B_DIR, ORDER_B, lambda s: "me"))
    for split, folder, order, prefix in splits:
        segs = load_segments(folder)
        df = smooth(session_rows(model, cfg, segs, order, prefix))
        df.to_csv(RESULTS / f"final_{split}_sequence.csv", index=False)
        y = df["true"].values
        raw, sm = scores(df["pred"].values, y), scores(df["smooth"].values, y)
        # skip test: drop check_response clips, count invented check_response windows
        skip = smooth(df[df["true"] != C].drop(columns=["pred", "smooth", "pred_name", "smooth_name", "confidence"]))
        summary[split] = {
            "windows": int(len(df)),
            "raw": {k: round(v, 3) for k, v in raw.items()},
            "smoothed": {k: round(v, 3) for k, v in sm.items()},
            "skip_test_windows": int(len(skip)),
            "skip_test_check_raw": int((skip["pred"] == C).sum()),
            "skip_test_check_smoothed": int((skip["smooth"] == C).sum()),
            "skip_test_acc_raw": round(float((skip["pred"] == skip["true"]).mean()), 3),
            "skip_test_acc_smoothed": round(float((skip["smooth"] == skip["true"]).mean()), 3),
        }
        print(f"{split:6s} windows {len(df):3d}  acc {raw['acc']:.3f} -> {sm['acc']:.3f}  "
              f"balanced {raw['balanced']:.3f} -> {sm['balanced']:.3f}  "
              f"check recall {raw['recall_check_response']:.3f} -> {sm['recall_check_response']:.3f}  | "
              f"skip test: check windows {summary[split]['skip_test_check_raw']} -> {summary[split]['skip_test_check_smoothed']}")
        figs.append((split, df))
    with open(RESULTS / "sequence_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # figure: true / raw / smoothed colour strips per session
    colors = np.array([[0.11, 0.62, 0.47], [0.85, 0.37, 0.01], [0.46, 0.44, 0.70], [0.91, 0.16, 0.54]])
    sessions = [(split, s, g) for split, df in figs for s, g in df.groupby("session", sort=False)]
    fig, axes = plt.subplots(len(sessions), 1, figsize=(12, 1.25 * len(sessions) + 0.6))
    for ax, (split, s, g) in zip(np.atleast_1d(axes), sessions):
        strip = np.stack([colors[g["true"]], colors[g["pred"]], colors[g["smooth"]]])
        ax.imshow(strip, aspect="auto", interpolation="nearest")
        ax.set_yticks([0, 1, 2], ["true", "model", "+order"], fontsize=8)
        ax.set_xticks([])
        ax.set_title(f"{split} · {s}  (0.5 s per column)", fontsize=9, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[i]) for i in range(4)]
    fig.legend(handles, LABELS, loc="upper right", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(RESULTS / "fig_sequence.png", dpi=150)
    print("-> results/sequence_summary.json, results/fig_sequence.png")


if __name__ == "__main__":
    main()
