"""Train the classifier (or the 2023 baseline) and save the best weights.

    python training/train.py --seed 0 --out runs/seed0
    python training/train.py --baseline --out runs/baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).parent)]
from model import build_baseline_2023, build_model  # noqa: E402
from splits import train_val_indices  # noqa: E402

BATCH = 32


def dataset(x, y, augment=None, seed=0):
    ds = tf.data.Dataset.from_tensor_slices((x[..., None], y.astype("float32")[:, None]))
    if augment is not None:
        ds = ds.shuffle(len(x), seed=seed)
    ds = ds.batch(BATCH).map(lambda a, b: (tf.cast(a, tf.float32), b))
    if augment is not None:
        ds = ds.map(lambda a, b: (augment(a, training=True), b), num_parallel_calls=2)
    return ds.prefetch(2)


class ClinicalAugment(layers.Layer):
    """Small position and exposure changes on 70% of the images.

    The rest stay untouched on purpose: when every training image was warped,
    the scores shifted on real, unwarped ones. No horizontal flip, because it
    would move the heart to the wrong side.
    """

    def __init__(self):
        super().__init__()
        self.geometry = keras.Sequential([
            layers.RandomRotation(10 / 360, fill_mode="nearest"),
            layers.RandomTranslation(0.06, 0.06, fill_mode="nearest"),
            layers.RandomZoom((-0.15, 0.1), fill_mode="nearest"),
        ])

    def call(self, x, training=True):
        n = tf.shape(x)[0]
        gamma = tf.exp(tf.random.uniform((n, 1, 1, 1), -0.35, 0.35))
        warped = 255.0 * tf.pow(self.geometry(x, training=training) / 255.0, gamma)
        return tf.where(tf.random.uniform((n, 1, 1, 1)) < 0.7, warped, x)


def augmentation(baseline: bool):
    if baseline:  # the settings of the 2023 notebook
        return keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(30 / 360, fill_mode="nearest"),
            layers.RandomTranslation(0.1, 0.1, fill_mode="nearest"),
            layers.RandomZoom(0.2, fill_mode="nearest"),
        ])
    return ClinicalAugment()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--baseline", action="store_true")
    args = ap.parse_args()
    keras.utils.set_random_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    d = np.load(args.cache / "train.npz")
    x, y = d["squash" if args.baseline else "crop"], d["y"]
    tr, va = train_val_indices(d["path"], d["sha"], y)  # same split for every run
    np.savez(args.out / "split.npz", train=tr, val=va)
    train = dataset(x[tr], y[tr], augmentation(args.baseline), args.seed)
    val = dataset(x[va], y[va])
    loss = keras.losses.BinaryCrossentropy(from_logits=True)
    metrics = [
        keras.metrics.BinaryAccuracy(threshold=0.0, name="acc"),
        keras.metrics.AUC(from_logits=True, name="auc"),
    ]
    best = str(args.out / "best.weights.h5")
    save = keras.callbacks.ModelCheckpoint(
        best, monitor="val_loss", save_best_only=True, save_weights_only=True
    )
    history = []

    if args.baseline:
        model = build_baseline_2023()
        model.compile(keras.optimizers.RMSprop(1e-3), loss, metrics=metrics)
        lr = keras.callbacks.ReduceLROnPlateau(
            monitor="val_acc", mode="max", factor=0.3, patience=2, min_lr=1e-6
        )
        h = model.fit(train, validation_data=val, epochs=args.epochs or 12,
                      callbacks=[save, lr], verbose=2)
        history.append(h.history)
    else:
        n0, n1 = np.bincount(y[tr])
        weights = {0: len(tr) / (2 * n0), 1: len(tr) / (2 * n1)}
        model = build_model()
        backbone = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
        # 1) head only
        backbone.trainable = False
        model.compile(keras.optimizers.Adam(3e-3), loss, metrics=metrics)
        model.fit(train, epochs=1, class_weight=weights, verbose=2)
        # 2) everything except the batch-norm statistics
        backbone.trainable = True
        for layer in backbone.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        epochs = args.epochs or 7
        steps = epochs * int(np.ceil(len(tr) / BATCH))
        schedule = keras.optimizers.schedules.CosineDecay(
            1e-5, steps, warmup_target=2e-4, warmup_steps=steps // 10
        )
        # Validation and checkpoints use the averaged weights, which are much steadier.
        optimizer = keras.optimizers.AdamW(
            schedule, weight_decay=1e-4, use_ema=True, ema_momentum=0.99
        )
        model.compile(optimizer, loss, metrics=metrics)
        h = model.fit(train, validation_data=val, epochs=epochs, class_weight=weights,
                      callbacks=[keras.callbacks.SwapEMAWeights(swap_on_epoch=True), save],
                      verbose=2)
        history.append(h.history)

    clean = [{k: [float(v) for v in vs] for k, vs in h.items()} for h in history]
    (args.out / "history.json").write_text(json.dumps(clean, indent=1))


if __name__ == "__main__":
    main()
