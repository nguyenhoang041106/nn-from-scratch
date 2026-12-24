/* Forward passes of the exported models, in plain JavaScript.
 * Every function here has to give the same numbers as the NumPy library:
 * tests/test_web_parity.py runs this file under Node and compares. */
"use strict";
(function (root) {
  const NN = root.NN || (root.NN = {});
  NN.data = NN.data || {};

  function bytes(base64) {
    const text = typeof atob === "function" ? atob(base64)
      : Buffer.from(base64, "base64").toString("binary");
    const out = new Uint8Array(text.length);
    for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
    return out;
  }

  /* Weights are stored as 16-bit integers with one scale per array. */
  function decodeWeights(encoded) {
    const out = {};
    for (const [name, entry] of Object.entries(encoded)) {
      const raw = new Int16Array(bytes(entry.data).buffer);
      const data = new Float32Array(raw.length);
      for (let i = 0; i < raw.length; i++) data[i] = raw[i] * entry.scale;
      out[name] = { shape: entry.shape, data };
    }
    return out;
  }

  /* x: {c, h, w, data}; padding keeps the size; returns the same layout. */
  function conv2d(x, weight, bias) {
    const [f, c, k] = weight.shape;
    const pad = (k - 1) / 2;
    const { h, w } = x;
    const out = new Float32Array(f * h * w);
    for (let o = 0; o < f; o++) {
      out.fill(bias.data[o], o * h * w, (o + 1) * h * w);
      for (let i = 0; i < c; i++) {
        for (let a = 0; a < k; a++) {
          for (let b = 0; b < k; b++) {
            const value = weight.data[((o * c + i) * k + a) * k + b];
            const dy = a - pad, dx = b - pad;
            for (let y = Math.max(0, -dy); y < Math.min(h, h - dy); y++) {
              let to = (o * h + y) * w + Math.max(0, -dx);
              let from = (i * h + y + dy) * w + Math.max(0, -dx) + dx;
              for (let n = Math.max(0, -dx); n < Math.min(w, w - dx); n++) {
                out[to++] += value * x.data[from++];
              }
            }
          }
        }
      }
    }
    return { c: f, h, w, data: out };
  }

  function relu(x) {
    const data = Float32Array.from(x.data, (v) => (v > 0 ? v : 0));
    return Object.assign({}, x, { data });
  }

  function maxPool2(x) {
    const h = x.h >> 1, w = x.w >> 1;
    const out = new Float32Array(x.c * h * w);
    for (let c = 0; c < x.c; c++) {
      for (let y = 0; y < h; y++) {
        for (let n = 0; n < w; n++) {
          const at = (c * x.h + 2 * y) * x.w + 2 * n;
          out[(c * h + y) * w + n] = Math.max(x.data[at], x.data[at + 1],
            x.data[at + x.w], x.data[at + x.w + 1]);
        }
      }
    }
    return { c: x.c, h, w, data: out };
  }

  /* weight: (out, in); vector in, vector out. */
  function linear(x, weight, bias) {
    const [rows, cols] = weight.shape;
    const out = new Float32Array(rows);
    for (let r = 0; r < rows; r++) {
      let sum = bias ? bias.data[r] : 0;
      for (let c = 0; c < cols; c++) sum += weight.data[r * cols + c] * x[c];
      out[r] = sum;
    }
    return out;
  }

  function softmax(x) {
    let top = -Infinity;
    for (const v of x) if (v > top) top = v;
    const out = Float32Array.from(x, (v) => Math.exp(v - top));
    let total = 0;
    for (const v of out) total += v;
    for (let i = 0; i < out.length; i++) out[i] /= total;
    return out;
  }

  /* The image network of experiments/train_viewer.py. pixels: 784 standardised values. */
  function runImage(weights, pixels) {
    const input = { c: 1, h: 28, w: 28, data: pixels };
    const first = relu(conv2d(input, weights["layers.0.weight"], weights["layers.0.bias"]));
    const second = relu(conv2d(maxPool2(first), weights["layers.3.weight"],
      weights["layers.3.bias"]));
    const flat = maxPool2(second).data;
    const hidden = linear(flat, weights["layers.7.weight"], weights["layers.7.bias"])
      .map((v) => (v > 0 ? v : 0));
    const logits = linear(hidden, weights["layers.9.weight"], weights["layers.9.bias"]);
    return { first, second, logits, probabilities: softmax(logits) };
  }

  /* How much the chosen class loses when a square patch is blanked out. */
  function occlusion(weights, pixels, label, size, blank) {
    const base = runImage(weights, pixels).probabilities[label];
    const drop = new Float32Array(784);
    const count = new Float32Array(784);
    const half = size >> 1;
    for (let cy = 0; cy < 28; cy += 2) {
      for (let cx = 0; cx < 28; cx += 2) {
        const covered = Float32Array.from(pixels);
        const cells = [];
        for (let y = Math.max(0, cy - half); y < Math.min(28, cy - half + size); y++) {
          for (let x = Math.max(0, cx - half); x < Math.min(28, cx - half + size); x++) {
            covered[y * 28 + x] = blank;
            cells.push(y * 28 + x);
          }
        }
        const change = base - runImage(weights, covered).probabilities[label];
        for (const i of cells) { drop[i] += change; count[i] += 1; }
      }
    }
    return drop.map((v, i) => (count[i] ? v / count[i] : 0));
  }

  /* The 2-16-16-3 tanh network for the spiral picture. */
  function runSpiral(weights, x, y) {
    const a = linear([x, y], weights["layers.0.weight"], weights["layers.0.bias"]).map(Math.tanh);
    const b = linear(a, weights["layers.2.weight"], weights["layers.2.bias"]).map(Math.tanh);
    const logits = linear(b, weights["layers.4.weight"], weights["layers.4.bias"]);
    return { hidden1: a, hidden2: b, probabilities: softmax(logits) };
  }

  function layerNorm(x, gamma, beta) {
    const n = x.length;
    let mean = 0, variance = 0;
    for (const v of x) mean += v / n;
    for (const v of x) variance += (v - mean) * (v - mean) / n;
    const scale = Math.sqrt(variance + 1e-5);
    return Float32Array.from(x, (v, i) => ((v - mean) / scale) * gamma.data[i] + beta.data[i]);
  }

  function gelu(v) {
    return 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v)));
  }

  /* ids: token numbers. Returns next-token scores per position and every attention map. */
  function runTransformer(weights, config, ids) {
    const { dim, heads, layers } = config;
    const size = dim / heads;
    const length = ids.length;
    const table = weights["tokens.weight"].data, places = weights["positions.weight"].data;
    let x = ids.map((id, t) =>
      Float32Array.from({ length: dim }, (_, i) => table[id * dim + i] + places[t * dim + i]));
    const attention = [];
    for (let l = 0; l < layers; l++) {
      const at = (name) => weights[`blocks.${l}.${name}`];
      const mixed = x.map((v) => linear(layerNorm(v, at("norm1.gamma"), at("norm1.beta")),
        at("attention.qkv.weight"), at("attention.qkv.bias")));
      const joined = x.map(() => new Float32Array(dim));
      const maps = [];
      for (let h = 0; h < heads; h++) {
        const map = [];
        for (let t = 0; t < length; t++) {
          const scores = new Float32Array(t + 1);
          for (let s = 0; s <= t; s++) {
            let dot = 0;
            for (let i = 0; i < size; i++) {
              dot += mixed[t][h * size + i] * mixed[s][dim + h * size + i];
            }
            scores[s] = dot / Math.sqrt(size);
          }
          const share = softmax(scores);
          for (let s = 0; s <= t; s++) {
            for (let i = 0; i < size; i++) {
              joined[t][h * size + i] += share[s] * mixed[s][2 * dim + h * size + i];
            }
          }
          const row = new Float32Array(length);
          row.set(share);
          map.push(row);
        }
        maps.push(map);
      }
      attention.push(maps);
      x = x.map((v, t) => {
        const added = linear(joined[t], at("attention.out.weight"), at("attention.out.bias"));
        return Float32Array.from(v, (u, i) => u + added[i]);
      });
      x = x.map((v) => {
        const wide = linear(layerNorm(v, at("norm2.gamma"), at("norm2.beta")),
          at("expand.weight"), at("expand.bias")).map(gelu);
        const back = linear(wide, at("shrink.weight"), at("shrink.bias"));
        return Float32Array.from(v, (u, i) => u + back[i]);
      });
    }
    const logits = x.map((v) => linear(layerNorm(v, weights["norm.gamma"], weights["norm.beta"]),
      weights["head.weight"], weights["head.bias"]));
    return { logits, attention };
  }

  /* Turn a drawing (grey values 0..1, ink = 1) into a 28x28 picture laid out the way
   * MNIST digits are: longest side 20 pixels, centre of mass in the middle. */
  function prepareDrawing(ink, width, height) {
    let left = width, right = -1, top = height, bottom = -1;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (ink[y * width + x] > 0.05) {
          left = Math.min(left, x); right = Math.max(right, x);
          top = Math.min(top, y); bottom = Math.max(bottom, y);
        }
      }
    }
    const out = new Float32Array(784);
    if (right < 0) return out;
    const scale = 20 / Math.max(right - left + 1, bottom - top + 1);
    const w = Math.max(1, Math.round((right - left + 1) * scale));
    const h = Math.max(1, Math.round((bottom - top + 1) * scale));
    // area averaging: each small pixel is the mean of the block it stands for
    const small = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const x0 = left + x / scale, x1 = Math.min(right + 1, left + (x + 1) / scale);
        const y0 = top + y / scale, y1 = Math.min(bottom + 1, top + (y + 1) / scale);
        let sum = 0;
        for (let v = Math.floor(y0); v < y1; v++) {
          for (let u = Math.floor(x0); u < x1; u++) {
            const area = (Math.min(u + 1, x1) - Math.max(u, x0))
              * (Math.min(v + 1, y1) - Math.max(v, y0));
            sum += area * ink[v * width + u];
          }
        }
        small[y * w + x] = sum / ((x1 - x0) * (y1 - y0));
      }
    }
    let mass = 0, mx = 0, my = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        mass += small[y * w + x];
        mx += small[y * w + x] * x;
        my += small[y * w + x] * y;
      }
    }
    const offX = Math.min(28 - w, Math.max(0, Math.round(13.5 - mx / mass)));
    const offY = Math.min(28 - h, Math.max(0, Math.round(13.5 - my / mass)));
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) out[(y + offY) * 28 + x + offX] = small[y * w + x];
    }
    return out;
  }

  Object.assign(NN, {
    bytes, decodeWeights, conv2d, relu, maxPool2, linear, softmax,
    runImage, occlusion, runSpiral, runTransformer, prepareDrawing,
  });
  if (typeof module !== "undefined" && module.exports) module.exports = NN;
})(typeof window !== "undefined" ? window : globalThis);
