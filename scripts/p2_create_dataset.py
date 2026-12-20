"""
p2: keypoints -> windows (X) and labels (y) for the baseline and the final model.

Input pipeline of each model is defined in run_experiments.EXPERIMENTS, and
results/final_config.json names which experiment is the final model.

Run:  python scripts/p2_create_dataset.py
Out:  data/dataset/{baseline,final}_{train,test}.npz, data/dataset/labels.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, LABELS, RESULTS, TEST_B_DIR, TEST_DIR, TRAIN_DIR, build_dataset, inference_config, load_segments  # noqa: E402
from run_experiments import EXPERIMENTS  # noqa: E402

OUT = DATA / "dataset"


def final_config():
    with open(RESULTS / "final_config.json", encoding="utf-8") as f:
        return json.load(f)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "labels.json", "w", encoding="utf-8") as f:
        json.dump({c: i for i, c in enumerate(LABELS)}, f, indent=2)
    conf = final_config()
    splits = {"train": TRAIN_DIR, "test": TEST_DIR}
    if TEST_B_DIR.exists() and any(TEST_B_DIR.glob("*/*.npz")):
        splits["test_b"] = TEST_B_DIR
    for role in ("baseline", "final"):
        cfg = EXPERIMENTS[conf[role]]
        for split, folder in splits.items():
            segs = load_segments(folder)
            use = inference_config(cfg) if (role == "final" and split != "train") else cfg
            X, y, g, s = build_dataset(segs, use)
            names = np.array([segs[i].name for i in s])
            np.savez_compressed(OUT / f"{role}_{split}.npz", X=X, y=y, video=g, clip=names)
            print(f"{role:8s} {split:6s} ({conf[role]}): X {X.shape}, classes {np.bincount(y, minlength=4)}")


if __name__ == "__main__":
    main()
