"""Model definitions."""
from __future__ import annotations

import keras
from keras import layers

from chestxray.preprocess import SIZE


@keras.saving.register_keras_serializable("chestxray")
class Standardize(layers.Layer):
    """Per-image zero mean / unit variance, then to the backbone's range.

    Overall brightness and contrast differ between the two classes in this
    dataset, so they are removed before the network sees the image.
    """

    def call(self, x):
        mean = keras.ops.mean(x, axis=(1, 2, 3), keepdims=True)
        var = keras.ops.mean(keras.ops.square(x - mean), axis=(1, 2, 3), keepdims=True)
        z = (x - mean) / keras.ops.sqrt(var + 1.0)
        return keras.ops.repeat(z * 0.5, 3, axis=-1)


def build_model(weights: str | None = "imagenet") -> keras.Model:
    """MobileNetV2 + global average pooling + one linear unit.

    The linear head after pooling makes the class activation map exact:
    the logit is the mean of `cam` plus the bias.
    """
    inputs = keras.Input((SIZE, SIZE, 1), name="image")
    x = Standardize(name="standardize")(inputs)
    backbone = keras.applications.MobileNetV2(
        include_top=False, weights=weights, input_shape=(SIZE, SIZE, 3)
    )
    features = backbone(x)
    pooled = layers.GlobalAveragePooling2D(name="pool")(features)
    pooled = layers.Dropout(0.3, name="dropout")(pooled)
    logit = layers.Dense(1, name="logit")(pooled)
    return keras.Model(inputs, logit, name="chestxray")


def build_baseline_2023() -> keras.Model:
    """The small CNN from the 2023 student project, re-implemented as specified."""
    m = keras.Sequential([keras.Input((150, 150, 1)), layers.Rescaling(1 / 255)])
    for filters, drop in [(32, 0), (64, 0.1), (64, 0), (128, 0.2), (256, 0.2)]:
        m.add(layers.Conv2D(filters, 3, padding="same", activation="relu"))
        if drop:
            m.add(layers.Dropout(drop))
        m.add(layers.BatchNormalization())
        m.add(layers.MaxPooling2D(2, padding="same"))
    m.add(layers.Flatten())
    m.add(layers.Dense(128, activation="relu"))
    m.add(layers.Dropout(0.2))
    m.add(layers.Dense(1))
    return m
