"""
p3: train the baseline MLP and the final model on ALL training videos.

Epochs are fixed (30) because the setting was chosen by leave-one-video-out
cross-validation in run_experiments.py, not by a single validation split.

Run:  python scripts/p3_train.py
Out:  checkpoints/baseline.pth, checkpoints/final.pth (+ .json with the config)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CHECKPOINTS, DATA, fit  # noqa: E402
from p2_create_dataset import final_config  # noqa: E402
from run_experiments import EXPERIMENTS  # noqa: E402

SEED = 0


def main():
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    conf = final_config()
    for role in ("baseline", "final"):
        name = conf[role]
        cfg = EXPERIMENTS[name]
        d = np.load(DATA / "dataset" / f"{role}_train.npz")
        model = fit(d["X"], d["y"], cfg, SEED)
        torch.save(model.state_dict(), CHECKPOINTS / f"{role}.pth")
        with open(CHECKPOINTS / f"{role}.json", "w", encoding="utf-8") as f:
            json.dump({"experiment": name, "config": cfg, "input_shape": list(d["X"].shape[1:]),
                       "seed": SEED}, f, indent=2)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{role}: {name}, input {d['X'].shape[1:]}, parameters {n_params:,} -> checkpoints/{role}.pth")


if __name__ == "__main__":
    main()
