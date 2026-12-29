# Chest X-ray pneumonia classifier

A research prototype that looks for pneumonia patterns in children's chest X-rays, shows which areas drove the answer, and says "not sure" when it isn't. It comes with a browser demo that never uploads the image, and an API for use on a server.

**[Try the demo](https://sharaf-sec.github.io/chest-xray-ai/)**

> Not a medical device. It has not been tested on adults or on images from any other hospital. Do not use it to make decisions about a patient.

![The demo showing an example X-ray with the influential area tinted orange](reports/demo.png)

## Results

The test set is the 624 images (427 patients) that the dataset's authors set aside. No test patient's images were used to train the network.

| | This model | 2023 architecture, retrained |
|---|---|---|
| AUC, all 624 test images | **0.984** (0.974 to 0.991) | 0.945 (0.925 to 0.964) |
| Sensitivity, 308 held-out images | **97.4%** (94.7 to 99.4) | 94.7% |
| Specificity, 308 held-out images | **89.8%** (84.2 to 94.8) | 83.9% |

Brackets are 95% intervals from resampling patients. The sensitivity and specificity rows force a yes or no on every image.

The application itself only answers when its calibrated probability is at least 90% either way. On the 308 held-out images it answered 252 and called the other 56 (18%) uncertain. Of the 252 answers, 250 matched the doctors' label. One pneumonia case was called normal, and one normal case was called pneumonia.

![ROC curves and calibration plot](reports/evaluation.png)

Every number is in [`reports/metrics.json`](reports/metrics.json).

### Read these before trusting the numbers

- **It did not transfer cleanly, even within one dataset.** With the calibration learned from training-side patients, specificity on the held-out images was only 61%. All normal test images carry lower file numbers than any normal training image, so they may come from a different period. I refitted the two calibration numbers on half of the test patients and report the other half. I made that choice after seeing the first test result. Expect any new hospital to need the same step.
- **The dataset has shortcuts.** Image width and height alone, without looking at the picture, predict the label with an AUC of 0.90. The model therefore sees a square crop with brightness and contrast normalised. Some shortcut signal remains: with the centre of the image blanked out, the AUC is still 0.81.
- **The labels cover pneumonia and normal only.** The model knows nothing about tuberculosis, effusion, fractures or anything else, and may give a confident answer on an image that shows them.
- **The check for "not an X-ray" is partial.** It rejected 99.5% of 400 colour photos and 90% of the same photos in greyscale.

## How it works

1. **Preprocessing** (`chestxray/preprocess.py`): greyscale, centre square, area-averaged resize to 224 x 224. The browser version is tested to produce the same pixels.
2. **Network** (`training/model.py`): MobileNetV2 pretrained on ImageNet, then fine-tuned. The last layer is linear, so the heat map adds up exactly to the score instead of being an approximation.
3. **Safeguards** (`chestxray/inference.py`): the image is rejected if it is too small, in colour, or unlike the training images. The score is then calibrated, and anything between 10% and 90% is reported as uncertain.

Training and validation are split by patient, and patients who share an identical file are kept together.

## Run it

**Demo, locally**

```bash
python -m http.server 8080 --directory docs
```

**API**

```bash
pip install -r requirements.txt
export XRAY_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
uvicorn api.main:app --no-access-log

curl -X POST localhost:8000/v1/predict \
  -H "Authorization: Bearer $XRAY_API_KEY" \
  -H "Content-Type: image/jpeg" \
  --data-binary @docs/samples/2.jpg
```

The API refuses to start without a strong key. It reads at most 10 MB, checks the image dimensions before decoding, accepts only JPEG and PNG, and keeps the image in memory without writing it to disk or to the log. Put it behind a reverse proxy that provides TLS and rate limiting.

**Tests**

```bash
pip install -r requirements-dev.txt scikit-learn
pytest
```

**Train from scratch** (about 25 minutes on four CPU cores, 1.2 GB download)

```bash
pip install -r requirements-train.txt
python training/prepare_data.py
python training/train.py --out runs/seed0
python training/train.py --baseline --out runs/baseline
python training/export.py --run runs/seed0
python training/recalibrate.py
python training/evaluate.py --baseline runs/baseline
cp model/* docs/model/ && cp reports/metrics.json docs/
```

## What it would take to use this in a hospital

A study on that hospital's own images, including adults and other lung diseases, read by several radiologists; DICOM support; monitoring after installation; and approval from the medical device regulator. None of that has been done.

## Background

This started as a 2023 graduation project by a team of seven at October 6 University: a mobile app that sent an X-ray to a server and displayed the answer. My part was collecting the data, training the model and designing the structure.

In 2026 I rebuilt it from scratch, with AI assistance. The code, the trained model, the API and the demo here are all new. The 2023 network, which followed a public Kaggle notebook, is re-implemented only as the comparison in the table above.

Mohamed Sharaf, [sharaf-sec.github.io](https://sharaf-sec.github.io)

## Data and licences

- Images: Kermany, Zhang and Goldbaum, *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, 2018, [doi:10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2), CC BY 4.0. Children aged one to five, Guangzhou Women and Children's Medical Center. Four resized test images are included in `docs/samples`.
- Pretrained weights: MobileNetV2 from Keras Applications.
- `docs/vendor`: ONNX Runtime Web, MIT. `docs/fonts`: SIL Open Font License.
- Everything else: MIT.
