import base64
import io
import struct
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import MAX_BYTES, app

KEY = "test-key-that-is-long-enough"
AUTH = {"Authorization": f"Bearer {KEY}"}
SAMPLE = (Path(__file__).resolve().parents[1] / "docs/samples/1.jpg").read_bytes()


@pytest.fixture(scope="module")
def client():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("XRAY_API_KEY", KEY)
        with TestClient(app) as c:
            yield c


def send(client, body=SAMPLE, kind="image/jpeg", headers=AUTH):
    return client.post("/v1/predict", content=body, headers={"Content-Type": kind, **headers})


def test_prediction(client):
    r = send(client)
    assert r.status_code == 200
    data = r.json()
    assert data["label"] in {"pneumonia_pattern", "no_pneumonia_pattern", "uncertain"}
    assert "Not a medical device" in data["notice"]
    assert Image.open(io.BytesIO(base64.b64decode(data["overlay_png"]))).size == (448, 448)
    assert r.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nope"},
                                     {"Authorization": f"Basic {KEY}"}, {"Authorization": KEY}])
def test_key_is_required(client, headers):
    assert send(client, headers=headers).status_code == 401


@pytest.mark.parametrize("key", ["", "short"])
def test_refuses_to_start_without_a_strong_key(monkeypatch, key):
    monkeypatch.setenv("XRAY_API_KEY", key)
    with pytest.raises(RuntimeError), TestClient(app):
        pass


def test_only_jpeg_and_png(client):
    assert send(client, kind="image/svg+xml").status_code == 415
    assert send(client, b"<svg/>", "image/png").status_code == 422
    assert send(client, SAMPLE, "image/png").status_code == 422  # a JPEG labelled PNG
    assert send(client, b"").status_code == 422
    assert send(client, SAMPLE[:2000]).status_code == 422  # truncated


def test_size_limit_with_and_without_content_length(client):
    assert send(client, b"\0" * (MAX_BYTES + 1)).status_code == 413
    chunks = (b"\0" * 65536 for _ in range(MAX_BYTES // 65536 + 2))
    assert send(client, chunks).status_code == 413


def test_decompression_bomb_is_stopped_before_decoding(client):
    def chunk(tag, data):
        crc = struct.pack(">I", zlib.crc32(tag + data))
        return struct.pack(">I", len(data)) + tag + data + crc

    head = struct.pack(">IIBBBBB", 60000, 60000, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(b"\0"))
    assert send(client, png + chunk(b"IEND", b""), "image/png").status_code == 413


def test_nothing_else_is_exposed(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    for path in ("/docs", "/redoc", "/openapi.json", "/v1/predict"):
        assert client.get(path).status_code in (404, 405)
