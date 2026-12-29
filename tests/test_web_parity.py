"""The JavaScript and Python preprocessing must produce the same pixels."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from chestxray.inference import decide
from chestxray.preprocess import preprocess

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def node(script: str, *args: str) -> bytes:
    module = (ROOT / "docs" / "preprocess.js").as_uri()
    source = f'import * as m from "{module}"; import fs from "node:fs";\n{script}'
    cmd = [NODE, "--input-type=module", "-e", source, *args]
    return subprocess.run(cmd, check=True, capture_output=True).stdout  # noqa: S603


@pytest.mark.parametrize("w,h", [(224, 224), (901, 640), (333, 517), (160, 200)])
def test_pixels_match(tmp_path, w, h):
    image = Image.fromarray(np.random.default_rng(w).integers(0, 255, (h, w, 3), dtype=np.uint8))
    raw = tmp_path / "rgba.bin"
    raw.write_bytes(image.convert("RGBA").tobytes())
    out = node(
        "const a = process.argv; const d = new Uint8ClampedArray(fs.readFileSync(a[1]));"
        "process.stdout.write(Buffer.from(m.preprocess(d, +a[2], +a[3]).buffer));",
        str(raw), str(w), str(h),
    )
    js = np.frombuffer(out, dtype=np.float32).reshape(224, 224)
    np.testing.assert_allclose(js, preprocess(image), atol=0.01)


def test_decisions_match():
    policy = json.loads((ROOT / "model" / "policy.json").read_text())
    ps = [0, policy["negative_below"], 0.5, policy["positive_from"], 1]
    script = (
        "const [p, ps] = process.argv.slice(1).map((s) => JSON.parse(s));"
        "console.log(JSON.stringify(ps.map((x) => m.decide(x, p))));"
    )
    got = json.loads(node(script, json.dumps(policy), json.dumps(ps)))
    assert got == [decide(p, policy) for p in ps]
