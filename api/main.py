"""HTTP API around the classifier.

    XRAY_API_KEY=... uvicorn api.main:app

The image is sent as the raw request body, held in memory, analysed and
dropped. Nothing about it is written to disk or to the log.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import io
import os
import warnings
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool

from chestxray.inference import Classifier, overlay

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
MIN_KEY_LENGTH = 24
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}
MAX_WAITING = 16
NOTICE = "Research prototype. Not a medical device and not a diagnosis."


@asynccontextmanager
async def lifespan(app: FastAPI):
    key = os.environ.get("XRAY_API_KEY", "")
    if len(key) < MIN_KEY_LENGTH:
        raise RuntimeError(f"Set XRAY_API_KEY to a random value of {MIN_KEY_LENGTH}+ characters.")
    app.state.key = hashlib.sha256(key.encode()).digest()
    app.state.classifier = Classifier()
    app.state.slots = asyncio.Semaphore(2)
    app.state.waiting = 0
    yield


app = FastAPI(title="Chest X-ray research API", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    return response


def require_key(request: Request) -> None:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    given = hashlib.sha256(token.encode()).digest()
    if scheme.lower() != "bearer" or not hmac.compare_digest(given, request.app.state.key):
        raise HTTPException(401, "invalid_key", {"WWW-Authenticate": "Bearer"})


async def read_body(request: Request) -> bytes:
    """Read at most MAX_BYTES, whatever Content-Length claims."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_BYTES:
        raise HTTPException(413, "file_too_large")
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BYTES:
            raise HTTPException(413, "file_too_large")
        chunks.append(chunk)
    return b"".join(chunks)


def decode(body: bytes, expected: str) -> Image.Image:
    """Open with the one decoder the caller declared; check size before decoding."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(body), formats=[expected])
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "too_many_pixels")
            image.load()
    except HTTPException:
        raise
    except Image.DecompressionBombError:
        raise HTTPException(413, "too_many_pixels") from None
    except Exception:
        raise HTTPException(422, "unreadable_image") from None
    return image


def analyse(classifier: Classifier, body: bytes, expected: str) -> dict:
    image = decode(body, expected)
    result = classifier.predict(image)
    answer = {
        "label": result.label,
        "probability": None if result.probability is None else round(result.probability, 4),
        "reason": result.reason,
        "overlay_png": None,
        "notice": NOTICE,
    }
    if result.heatmap is not None:
        buffer = io.BytesIO()
        overlay(image, result.heatmap).save(buffer, "PNG")
        answer["overlay_png"] = base64.b64encode(buffer.getvalue()).decode()
    return answer


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.post("/v1/predict", dependencies=[Depends(require_key)])
async def predict(request: Request):
    kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if kind not in FORMATS:
        raise HTTPException(415, "send_image_jpeg_or_image_png")
    state = request.app.state
    if state.waiting >= MAX_WAITING:
        raise HTTPException(503, "busy", {"Retry-After": "2"})
    state.waiting += 1
    try:
        body = await read_body(request)
        async with state.slots:
            answer = await run_in_threadpool(analyse, state.classifier, body, FORMATS[kind])
    finally:
        state.waiting -= 1
    return JSONResponse(answer)
