// Mirrors chestxray/preprocess.py step by step. tests/test_web_parity.py checks the two agree.
export const SIZE = 224;

export function areaWeights(src, dst) {
  const scale = src / dst;
  const rows = [];
  for (let i = 0; i < dst; i++) {
    const lo = i * scale, hi = lo + scale;
    const row = [];
    for (let p = Math.floor(lo); p < Math.min(src, Math.ceil(hi)); p++) {
      const w = (Math.min(hi, p + 1) - Math.max(lo, p)) / scale;
      if (w > 0) row.push([p, w]);
    }
    rows.push(row);
  }
  return rows;
}

// rgba: Uint8ClampedArray, returns Float32Array(size*size) in 0..255
export function preprocess(rgba, width, height, size = SIZE) {
  const side = Math.min(width, height);
  const top = (height - side) >> 1, left = (width - side) >> 1;
  const weights = areaWeights(side, size);
  const rows = new Float32Array(side * size);
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < size; x++) {
      let sum = 0;
      for (const [p, w] of weights[x]) {
        const k = ((y + top) * width + p + left) * 4;
        sum += w * (0.299 * rgba[k] + 0.587 * rgba[k + 1] + 0.114 * rgba[k + 2]);
      }
      rows[y * size + x] = sum;
    }
  }
  const out = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (const [p, w] of weights[y]) {
      for (let x = 0; x < size; x++) out[y * size + x] += w * rows[p * size + x];
    }
  }
  return out;
}

export function colourSpread(rgba) {
  let sum = 0;
  const n = rgba.length / 4;
  const step = Math.max(1, Math.floor(n / 4096));
  let count = 0;
  for (let i = 0; i < n; i += step, count++) {
    const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2];
    sum += Math.max(r, g, b) - Math.min(r, g, b);
  }
  return sum / count;
}

export function decide(p, policy) {
  if (p >= policy.positive_from) return "pneumonia_pattern";
  if (p < policy.negative_below) return "no_pneumonia_pattern";
  return "uncertain";
}

export const calibrate = (logit, policy) =>
  1 / (1 + Math.exp(-(policy.platt_a * logit + policy.platt_b)));
