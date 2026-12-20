"""
Experiment chain E0 -> E12 (each experiment changes ONE thing).

  E0  baseline       provided MLP, raw keypoints, 30 frames (as given)
  E1  + post         4 Hz low-pass filter from Assignment 02 (jitter)
  E2  + 30 fps       resample every clip to 30 fps (window = always 1 s)
  E3  + upper body   9 upper-body joints (feet hidden in most clips)
  E4  + normalize    hip origin, torso length 1, shoulders facing x
  E5  + mirror       left/right flipped copies (training only)
  E6  + balance      class-balanced sampling          -> best MLP input
  E7  1D-CNN         same input as E6, temporal convolution model
  E8  LSTM           same input as E6, recurrent model
  E9  + motion      1D-CNN + motion channels (displacement from the window's
                    mean pose, scaled to the size of the pose)
  E10 2 s window    E9 with 60-frame windows (more repetitions visible)
  E11 + hand        E9 + hand features: wrist distance, wrist height, 2 Hz rhythm
                    (added after the written exam, targets check vs compression)
  E12 + gaps        E9 + missing-frame handling: gaps <= 0.5 s interpolated,
                    longer gaps cut the clip (no window across a gap)
  A1-A3 ablation    E9 with 30 fps / upper body / normalisation removed again
                    (run: python scripts/run_experiments.py A1 A2 A3)

Evaluation: leave-one-video-out cross-validation over the 20 training
videos (selection is made ONLY on this), 3 seeds. Test A is evaluated by
training on all training videos and is only reported, never used to choose.
Motion test: the same trained fold models are also evaluated on "static"
windows (every frame replaced by the mean pose). If the score barely
changes, the model is not using motion.

Run:   python scripts/run_experiments.py            (all, about 1.5-2 h on a 2-core CPU)
       python scripts/run_experiments.py E7 E8      (only some)
Out:   results/experiments/*.csv
"""
import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (LABELS, RESULTS, TEST_DIR, TRAIN_DIR, build_dataset, fit,  # noqa: E402
                    load_segments, predict_proba, scores, static)

SEEDS = [0, 1, 2]
BASE = {"model": "mlp", "seq_len": 30}
E6 = {**BASE, "post": True, "fps30": True, "upper": True, "norm": True, "mirror": True, "balance": True}
EXPERIMENTS = {
    "E0 baseline":   {**BASE},
    "E1 +post":      {**BASE, "post": True},
    "E2 +30fps":     {**BASE, "post": True, "fps30": True},
    "E3 +upper":     {**BASE, "post": True, "fps30": True, "upper": True},
    "E4 +normalize": {**BASE, "post": True, "fps30": True, "upper": True, "norm": True},
    "E5 +mirror":    {**BASE, "post": True, "fps30": True, "upper": True, "norm": True, "mirror": True},
    "E6 +balance":   E6,
    "E7 1D-CNN":     {**E6, "model": "cnn"},
    "E8 LSTM":       {**E6, "model": "lstm"},
    "E9 +motion":    {**E6, "model": "cnn", "motion": True},
    "E10 2s window": {**E6, "model": "cnn", "motion": True, "seq_len": 60},
    "E11 +hand":     {**E6, "model": "cnn", "motion": True, "hand": True},
    "E12 +gaps":     {**E6, "model": "cnn", "motion": True, "gaps": True},
    # ablation: the final model (E9) with ONE preprocessing step removed. E2-E4 lowered CV
    # when they were added one by one, so this checks whether each is still needed at the end.
    "A1 -30fps":     {**E6, "model": "cnn", "motion": True, "fps30": False},
    "A2 -upper":     {**E6, "model": "cnn", "motion": True, "upper": False},
    "A3 -norm":      {**E6, "model": "cnn", "motion": True, "norm": False},
}
OUT = RESULTS / "experiments"


def run(job):
    name, seed = job
    torch.set_num_threads(1)
    cfg = EXPERIMENTS[name]
    train, test = load_segments(TRAIN_DIR), load_segments(TEST_DIR)
    X, y, g, _ = build_dataset(train, cfg)
    Xt, yt, _, _ = build_dataset(test, cfg)
    P = np.zeros((len(y), len(LABELS)))
    S = np.zeros_like(P)
    for video in np.unique(g):                       # leave this video out
        out = g == video
        model = fit(X[~out], y[~out], cfg, seed)
        P[out] = predict_proba(model, X[out])
        S[out] = predict_proba(model, static(X[out]))
    model = fit(X, y, cfg, seed)
    Pt = predict_proba(model, Xt)
    St = predict_proba(model, static(Xt))
    row = {"exp": name, "seed": seed, "n_cv": len(y), "n_test": len(yt),
           "majority_cv": float(np.bincount(y).max() / len(y)),
           "majority_test": float((yt == np.bincount(y).argmax()).mean())}
    for tag, p, t in (("cv", P, y), ("cv_static", S, y), ("test", Pt, yt), ("test_static", St, yt)):
        for k, v in scores(p.argmax(1), t).items():
            row[f"{tag}_{k}"] = v
    cm_cv = np.zeros((4, 4)); np.add.at(cm_cv, (y, P.argmax(1)), 1)
    cm_t = np.zeros((4, 4)); np.add.at(cm_t, (yt, Pt.argmax(1)), 1)
    print(f"{name:15s} seed {seed}: cv bal {row['cv_balanced']:.3f}  static {row['cv_static_balanced']:.3f}  "
          f"test acc {row['test_acc']:.3f}", flush=True)
    return row, cm_cv, cm_t


def main():
    names = [n for n in EXPERIMENTS if not sys.argv[1:] or n.split()[0] in sys.argv[1:]]
    jobs = [(n, s) for n in names for s in SEEDS]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2))) as pool:
        results = list(pool.map(run, jobs))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame([r[0] for r in results])
    cms = []
    for (name, seed), (_, cm_cv, cm_t) in zip(jobs, results):
        for split, cm in (("cv", cm_cv), ("test", cm_t)):
            for i, lab in enumerate(LABELS):
                cms.append({"exp": name, "seed": seed, "split": split, "true": lab,
                            **{f"pred_{c}": cm[i, j] for j, c in enumerate(LABELS)}})
    cms = pd.DataFrame(cms)
    path, cpath = OUT / "runs.csv", OUT / "confusion.csv"
    if path.exists():                                 # keep earlier experiments, replace re-run ones
        old = pd.read_csv(path)
        rows = pd.concat([old[~old.exp.isin(names)], rows])
        oldc = pd.read_csv(cpath)
        cms = pd.concat([oldc[~oldc.exp.isin(names)], cms])
    order = {n: i for i, n in enumerate(EXPERIMENTS)}
    rows = rows.sort_values(["exp", "seed"], key=lambda s: s.map(order) if s.name == "exp" else s)
    rows.to_csv(path, index=False)
    cms.to_csv(cpath, index=False)
    summary = rows.groupby("exp", sort=False).agg(
        cv_balanced=("cv_balanced", "mean"), cv_balanced_std=("cv_balanced", "std"),
        cv_static_balanced=("cv_static_balanced", "mean"),
        cv_recall_check=("cv_recall_check_response", "mean"),
        test_acc=("test_acc", "mean"), test_balanced=("test_balanced", "mean"),
        test_recall_check=("test_recall_check_response", "mean"),
        majority_test=("majority_test", "mean"))
    summary.round(3).to_csv(OUT / "summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
