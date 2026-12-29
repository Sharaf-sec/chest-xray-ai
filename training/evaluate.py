"""Score the exported model on the held-out test images.

    python training/evaluate.py --baseline runs/baseline --out reports
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.ensemble import GradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from chestxray.inference import Classifier  # noqa: E402
from splits import calibration_half, patient_id  # noqa: E402

RNG = np.random.default_rng(0)


def rates(y, pred):
    return {
        "accuracy": float((pred == y).mean()),
        "sensitivity": float(pred[y == 1].mean()),
        "specificity": float(1 - pred[y == 0].mean()),
    }


def interval(fn, groups, n=2000):
    """95% bootstrap interval, resampling patients rather than images."""
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    values = []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in RNG.integers(0, len(ids), len(ids))])
        values.append(fn(idx))
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def ece(y, p, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean()
                     for k in range(bins) if (b == k).any()))


def perturbations(x):
    from io import BytesIO

    from PIL import Image

    def each(fn):
        return np.stack([np.asarray(fn(Image.fromarray(i))) for i in x])

    def jpeg(im):
        buf = BytesIO()
        im.save(buf, "JPEG", quality=20)
        return Image.open(BytesIO(buf.getvalue()))

    noise = np.clip(x + RNG.normal(0, 12, x.shape), 0, 255)
    border_only = x.copy()
    border_only[:, 34:190, 34:190] = 0
    return {
        "rotated 8 degrees": each(lambda i: i.rotate(8, Image.BILINEAR)),
        "heavy JPEG compression (q20)": each(jpeg),
        "half resolution": each(lambda i: i.resize((112, 112), Image.BOX).resize((224, 224))),
        "darker, low contrast": x * 0.55 + 10,
        "noise (sd 12)": noise,
        "centre blanked, borders only": border_only,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--ood", type=Path, help="folder of photos that are not X-rays")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    test, train = np.load(args.cache / "test.npz"), np.load(args.cache / "train.npz")
    y, paths = test["y"], test["path"]
    groups = np.array([patient_id(str(p)) for p in paths])
    clf = Classifier()
    pol = clf.policy

    def score(x):
        parts = [clf.raw(x[i : i + 64]) for i in range(0, len(x), 64)]
        z = np.concatenate([q[0] for q in parts])
        return np.array([clf.calibrated(v) for v in z]), np.concatenate([q[2] for q in parts])

    p, ood = score(test["crop"])
    before = pol["before_recalibration"]
    z = (np.log(p / (1 - p)) - pol["platt_b"]) / pol["platt_a"]
    p0 = 1 / (1 + np.exp(-(before["platt_a"] * z + before["platt_b"])))
    held = ~calibration_half(paths)  # patients not used for recalibration

    def decisions(prob):
        """Everything that depends on the calibration, on the held-out half only."""
        yh, ph, gh = y[held], prob[held], groups[held]
        pred = (ph >= 0.5).astype(int)
        res = rates(yh, pred)
        for name in ("accuracy", "sensitivity", "specificity"):
            res[name + "_ci95"] = interval(lambda i, n=name: rates(yh[i], pred[i])[n], gh)
        res["brier"] = float(brier_score_loss(yh, ph))
        res["expected_calibration_error"] = ece(yh, ph)
        rejected = ood[held] > pol["max_ood"]
        yes = (ph >= pol["positive_from"]) & ~rejected
        no = (ph < pol["negative_below"]) & ~rejected
        answered = yes | no
        res["with_abstention"] = {
            "answered": float(answered.mean()),
            "uncertain": float((~answered & ~rejected).mean()),
            "rejected_as_unusual": float(rejected.mean()),
            **rates(yh[answered], yes[answered].astype(int)),
            "pneumonia_answered_as_normal": int((no & (yh == 1)).sum()),
            "normal_answered_as_pneumonia": int((yes & (yh == 0)).sum()),
        }
        return res

    out = {
        "test_images": len(y),
        "test_patients": len(set(groups)),
        "auc": float(roc_auc_score(y, p)),
        "auc_ci95": interval(lambda i: roc_auc_score(y[i], p[i]), groups),
        "decision_images": int(held.sum()),
        "decision_patients": len(set(groups[held])),
        "decisions": decisions(p),
        "decisions_before_recalibration": decisions(p0),
    }
    out["robustness_auc"] = {k: float(roc_auc_score(y, score(v)[0]))
                             for k, v in perturbations(test["crop"]).items()}

    # How far can one get without looking at the picture?
    size_only = GradientBoostingClassifier(random_state=0).fit(train["size"], train["y"])
    out["shortcut_auc_image_size_only"] = float(
        roc_auc_score(y, size_only.predict_proba(test["size"])[:, 1]))

    curves = {"This model": p}
    if args.baseline:
        from model import build_baseline_2023

        m = build_baseline_2023()
        m.load_weights(args.baseline / "best.weights.h5")
        val = np.load(args.baseline / "split.npz")["val"]
        zv = m.predict(train["squash"][val][..., None].astype("float32"), 64, verbose=0)
        zt = m.predict(test["squash"][..., None].astype("float32"), 64, verbose=0)
        own = LogisticRegression().fit(zv, train["y"][val]).predict_proba(zt)[:, 1]
        local = LogisticRegression().fit(zt[~held], y[~held])  # same help as the new model
        pb = local.predict_proba(zt)[:, 1]
        curves["2023 architecture, retrained"] = pb
        out["baseline_2023_retrained"] = {
            "auc": float(roc_auc_score(y, pb)),
            "auc_ci95": interval(lambda i: roc_auc_score(y[i], pb[i]), groups),
            "decisions": rates(y[held], (pb[held] >= 0.5).astype(int)),
            "decisions_before_recalibration": rates(y[held], (own[held] >= 0.5).astype(int)),
        }
        out["auc_gain_ci95"] = interval(
            lambda i: roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], pb[i]), groups)
    if args.ood:
        from PIL import Image

        files = sorted(args.ood.rglob("*.jpg"))
        files = [files[i] for i in RNG.choice(len(files), 400, replace=False)]
        images = [Image.open(f) for f in files]
        out["non_xray_photos_rejected"] = {
            "colour": float(np.mean([clf.predict(i).label == "rejected" for i in images])),
            "converted_to_greyscale": float(
                np.mean([clf.predict(i.convert("L")).label == "rejected" for i in images])),
        }

    (args.out / "metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    np.savez(args.out / "test_scores.npz", y=y, p=p, path=paths, ood=ood)
    plot(y, curves, y[held], p[held], args.out / "evaluation.png")


def plot(y, curves, yh, p, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150)
    for (name, s), colour in zip(curves.items(), ["#0b7a56", "#8a98a3"], strict=False):
        fpr, tpr, _ = roc_curve(y, s)
        a.plot(fpr, tpr, color=colour, lw=2, label=f"{name}, AUC {roc_auc_score(y, s):.3f}")
    a.set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC on the test images")
    a.legend(loc="lower right", frameon=False)
    edges = np.linspace(0, 1, 11)
    k = np.minimum((p * 10).astype(int), 9)
    used = [i for i in range(10) if (k == i).sum() >= 5]
    b.plot([0, 1], [0, 1], color="#c5ced4", lw=1)
    b.plot([p[k == i].mean() for i in used], [yh[k == i].mean() for i in used], "o-",
           color="#0b7a56", lw=2)
    b.set(xlabel="Predicted probability", ylabel="Observed share with pneumonia",
          title="Calibration (held-out half, bins with 5+ images)", xlim=(0, 1), ylim=(0, 1.02))
    b.set_xticks(edges[::2])
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main()
