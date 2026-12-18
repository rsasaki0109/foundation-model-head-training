// Head training on cached features, in plain JavaScript (no dependencies).
// Mirrors fmht's Python heads so a head trained in the browser can be exported as an
// fmht run directory (head.safetensors + config.json) and loaded with fmht.Predictor.

export function stats(X, D) {
  // X: array of Float32Array(D). Returns per-dim mean / std (std clamped like fmht: >= 1e-6).
  const n = X.length;
  const mu = new Float64Array(D);
  const sd = new Float64Array(D);
  for (const x of X) for (let j = 0; j < D; j++) mu[j] += x[j];
  for (let j = 0; j < D; j++) mu[j] /= n;
  for (const x of X) for (let j = 0; j < D; j++) { const d = x[j] - mu[j]; sd[j] += d * d; }
  // torch.std is unbiased (n-1)
  for (let j = 0; j < D; j++) sd[j] = Math.max(Math.sqrt(sd[j] / Math.max(1, n - 1)), 1e-6);
  return { mu, sd };
}

export function standardize(X, st) {
  const D = st.mu.length;
  return X.map((x) => {
    const z = new Float64Array(D);
    for (let j = 0; j < D; j++) z[j] = (x[j] - st.mu[j]) / st.sd[j];
    return z;
  });
}

function oneHot(y, C) {
  return y.map((c) => { const r = new Float64Array(C); r[c] = 1; return r; });
}

// Solve (A) X = B for symmetric positive definite A (n x n, row-major Float64Array), B: n x k.
function choleskySolve(A, B, n, k) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let p = 0; p < j; p++) s -= L[i * n + p] * L[j * n + p];
      if (i === j) L[i * n + i] = Math.sqrt(Math.max(s, 1e-12));
      else L[i * n + j] = s / L[j * n + j];
    }
  }
  const Xs = new Float64Array(n * k);
  for (let c = 0; c < k; c++) {
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = B[i * k + c];
      for (let p = 0; p < i; p++) s -= L[i * n + p] * y[p];
      y[i] = s / L[i * n + i];
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = y[i];
      for (let p = i + 1; p < n; p++) s -= L[p * n + i] * Xs[p * k + c];
      Xs[i * k + c] = s / L[i * n + i];
    }
  }
  return Xs;
}

export function linearPredict(W, b, z) {
  // W: C x D (array of Float64Array), z: Float64Array(D) -> logits
  return W.map((w, c) => { let s = b[c]; for (let j = 0; j < z.length; j++) s += w[j] * z[j]; return s; });
}

export function softmax(l) {
  const m = Math.max(...l);
  const e = l.map((v) => Math.exp(v - m));
  const s = e.reduce((a, v) => a + v, 0);
  return e.map((v) => v / s);
}

export function accuracy(W, b, Z, y) {
  if (!Z.length) return NaN;
  let ok = 0;
  Z.forEach((z, i) => { const l = linearPredict(W, b, z); if (l.indexOf(Math.max(...l)) === y[i]) ok++; });
  return ok / Z.length;
}

// Ridge regression on one-hot targets, lambda chosen on validation data (or by training
// accuracy when there is none). Uses the kernel form when N < D (typical in the demo).
export function fitRidge(Z, y, C, Zv, yv, lambdas = [0.1, 1, 10, 100, 1000, 10000]) {
  const n = Z.length, D = Z[0].length;
  const Y = oneHot(y, C);
  const ym = new Float64Array(C);
  Y.forEach((r) => r.forEach((v, c) => (ym[c] += v / n)));
  const zm = new Float64Array(D);
  Z.forEach((z) => z.forEach((v, j) => (zm[j] += v / n)));
  const Zc = Z.map((z) => z.map((v, j) => v - zm[j]));
  const Yc = Y.map((r) => r.map((v, c) => v - ym[c]));
  let best = null;
  for (const lam of lambdas) {
    let W; // C x D
    if (n <= D) {
      const K = new Float64Array(n * n);
      for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
        let s = 0; const a = Zc[i], bb = Zc[j];
        for (let p = 0; p < D; p++) s += a[p] * bb[p];
        K[i * n + j] = K[j * n + i] = s;
      }
      for (let i = 0; i < n; i++) K[i * n + i] += lam;
      const B = new Float64Array(n * C);
      Yc.forEach((r, i) => r.forEach((v, c) => (B[i * C + c] = v)));
      const alpha = choleskySolve(K, B, n, C);
      W = Array.from({ length: C }, (_, c) => {
        const w = new Float64Array(D);
        for (let i = 0; i < n; i++) { const a = alpha[i * C + c]; if (a) for (let p = 0; p < D; p++) w[p] += a * Zc[i][p]; }
        return w;
      });
    } else {
      const A = new Float64Array(D * D);
      for (const z of Zc) for (let i = 0; i < D; i++) { const zi = z[i]; if (zi) for (let j = 0; j <= i; j++) A[i * D + j] += zi * z[j]; }
      for (let i = 0; i < D; i++) { for (let j = 0; j < i; j++) A[j * D + i] = A[i * D + j]; A[i * D + i] += lam; }
      const B = new Float64Array(D * C);
      Zc.forEach((z, i) => z.forEach((v, p) => { for (let c = 0; c < C; c++) B[p * C + c] += v * Yc[i][c]; }));
      const sol = choleskySolve(A, B, D, C);
      W = Array.from({ length: C }, (_, c) => Float64Array.from({ length: D }, (_, p) => sol[p * C + c]));
    }
    const b = Array.from({ length: C }, (_, c) => ym[c] - W[c].reduce((s, w, p) => s + w * zm[p], 0));
    const score = Zv.length ? accuracy(W, b, Zv, yv) : accuracy(W, b, Z, y);
    if (!best || score > best.score + 1e-9) best = { W, b, score, lambda: lam };
  }
  return best;
}

// Nearest class mean in standardised space, written as a linear layer (same as fmht's `ncm`).
export function fitNCM(Z, y, C) {
  const D = Z[0].length;
  const mu = Array.from({ length: C }, () => new Float64Array(D));
  const cnt = new Array(C).fill(0);
  Z.forEach((z, i) => { cnt[y[i]]++; z.forEach((v, j) => (mu[y[i]][j] += v)); });
  const tau = 1 / Math.sqrt(D);
  mu.forEach((m, c) => m.forEach((_, j) => (m[j] /= Math.max(1, cnt[c]))));
  const W = mu.map((m) => m.map((v) => v * tau));
  const b = mu.map((m) => -0.5 * m.reduce((s, v) => s + v * v, 0) * tau);
  return { W, b };
}

// Multinomial logistic regression, full-batch Adam with L2, best weight decay on validation.
export function fitLogreg(Z, y, C, Zv, yv, { iters = 200, lr = 0.05, wds = [1e-1, 1e-2, 1e-3] } = {}) {
  const n = Z.length, D = Z[0].length;
  let best = null;
  for (const wd of wds) {
    const W = Array.from({ length: C }, () => new Float64Array(D));
    const b = new Float64Array(C);
    const mW = W.map(() => new Float64Array(D)), vW = W.map(() => new Float64Array(D));
    const mb = new Float64Array(C), vb = new Float64Array(C);
    for (let t = 1; t <= iters; t++) {
      const gW = W.map(() => new Float64Array(D));
      const gb = new Float64Array(C);
      for (let i = 0; i < n; i++) {
        const p = softmax(linearPredict(W, b, Z[i]));
        p[y[i]] -= 1;
        for (let c = 0; c < C; c++) { const g = p[c] / n; if (!g) continue; gb[c] += g; const gw = gW[c], z = Z[i]; for (let j = 0; j < D; j++) gw[j] += g * z[j]; }
      }
      const b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** t, c2 = 1 - b2 ** t;
      for (let c = 0; c < C; c++) {
        for (let j = 0; j < D; j++) {
          const g = gW[c][j] + wd * W[c][j];
          mW[c][j] = b1 * mW[c][j] + (1 - b1) * g; vW[c][j] = b2 * vW[c][j] + (1 - b2) * g * g;
          W[c][j] -= (lr * (mW[c][j] / c1)) / (Math.sqrt(vW[c][j] / c2) + 1e-8);
        }
        mb[c] = b1 * mb[c] + (1 - b1) * gb[c]; vb[c] = b2 * vb[c] + (1 - b2) * gb[c] * gb[c];
        b[c] -= (lr * (mb[c] / c1)) / (Math.sqrt(vb[c] / c2) + 1e-8);
      }
    }
    const score = Zv.length ? accuracy(W, Array.from(b), Zv, yv) : accuracy(W, Array.from(b), Z, y);
    if (!best || score > best.score + 1e-9) best = { W, b: Array.from(b), score, weight_decay: wd };
  }
  return best;
}

// Minimal safetensors writer (all tensors F32, little-endian).
export function safetensors(tensors) {
  const header = {};
  let offset = 0;
  const parts = [];
  for (const [name, { shape, data }] of Object.entries(tensors)) {
    const f32 = Float32Array.from(data);
    header[name] = { dtype: "F32", shape, data_offsets: [offset, offset + f32.byteLength] };
    offset += f32.byteLength;
    parts.push(f32);
  }
  let json = JSON.stringify(header);
  while ((8 + json.length) % 8) json += " ";
  const hbytes = new TextEncoder().encode(json);
  const out = new Uint8Array(8 + hbytes.length + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(hbytes.length), true);
  out.set(hbytes, 8);
  let p = 8 + hbytes.length;
  for (const f of parts) { out.set(new Uint8Array(f.buffer), p); p += f.byteLength; }
  return out;
}

// Build an fmht run directory (config.json + head.safetensors) for a linear head over
// the concatenation of `fields` (each `dim` wide) standardised with `st`.
export function exportRun({ W, b, st, fields, dim, classes, headName, backbone, metrics, imageSize = null }) {
  const tensors = {};
  fields.forEach((f, i) => {
    tensors[`mu${i}`] = { shape: [dim], data: st.mu.slice(i * dim, (i + 1) * dim) };
    tensors[`sd${i}`] = { shape: [dim], data: st.sd.slice(i * dim, (i + 1) * dim) };
  });
  tensors["fc.weight"] = { shape: [W.length, W[0].length], data: W.flatMap((w) => Array.from(w)) };
  tensors["fc.bias"] = { shape: [b.length], data: b };
  const config = {
    fmht_version: "0.1.0",
    head: headName,
    head_class: "LinearHead",
    head_kwargs: {},
    inputs: fields,
    input_shapes: Object.fromEntries(fields.map((f) => [f, [dim]])),
    out_dim: classes.length,
    task: { name: "classification", classes, label_smoothing: 0.0 },
    features: {
      backbone,
      extract: { pool: fields, layers: [-1], patch_grid: null, image_size: imageSize },
      fused: [],
      fused_extract: [],
    },
    history: 0,
    train_config: { head: headName, trained_in: "browser (fmht web demo)" },
    metrics,
  };
  return { config: JSON.stringify(config, null, 2), weights: safetensors(tensors) };
}
