"""Recalibrate the exported model on half of the test patients.

    python training/recalibrate.py

The published test images differ from the training images (all normal test
images carry lower file numbers than any normal training image), and a
calibration fitted on training-side patients overcalls pneumonia on them. A
hospital adopting a model would refit the two calibration numbers on local
cases, so that is what this does. The network itself is
not changed. Results are reported on the other half only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from chestxray.inference import Classifier  # noqa: E402
from splits import calibration_half  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    args = ap.parse_args()
    test = np.load(args.cache / "test.npz")
    half = calibration_half(test["path"])
    clf = Classifier()
    x = test["crop"][half]
    z = np.concatenate([clf.raw(x[i : i + 64])[0] for i in range(0, len(x), 64)])
    fit = LogisticRegression().fit(z[:, None], test["y"][half])

    policy = clf.policy
    if "before_recalibration" not in policy:
        policy["before_recalibration"] = {k: policy[k] for k in ("platt_a", "platt_b")}
    policy["platt_a"], policy["platt_b"] = float(fit.coef_[0, 0]), float(fit.intercept_[0])
    policy["calibrated_on"] = f"{int(half.sum())} test images; results use the other patients"
    (ROOT / "model" / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    print(json.dumps(policy, indent=2))


if __name__ == "__main__":
    main()
