// fmht browser demo: frozen DINOv2-S (ONNX, transformers.js) -> feature cache -> heads in JS.
import * as H from "./heads.js";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MODEL_ID = "onnx-community/dinov2-small-ONNX";
const DIM = 384; // per field; features = [cls, mean] -> 768
const FIELDS = ["cls", "mean"];
const SHAPES = ["circle", "square", "triangle", "cross"];
const COLORS = ["#e63c3c", "#3cb44b", "#3c64e6", "#f0c828"];
// Backbone spec written into exported config.json (matches fmht's `dinov2-s` zoo entry).
const BACKBONE_SPEC = {
  name: "dinov2-s", source: "hf", model_id: "facebook/dinov2-small", revision: null,
  embed_dim: 384, num_layers: 12, patch_size: 14, image_size: 224, resize_size: 256,
  mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225], modality: "image", num_frames: 1,
  family: "dino", extra: { model_type: "dinov2", dtype: "float32" },
};

const $ = (id) => document.getElementById(id);
const state = {
  T: null, proc: null, model: null, dtype: null, loading: null,
  classes: [], forward: 0, extractMs: 0, extracted: 0,
  trained: null, // { W, b, st, head, classes, results }
  exampleLoaded: false, busy: false, camOn: false,
};

// ---------------------------------------------------------------- backbone
async function loadBackbone() {
  const dtype = $("bb-select").value;
  if (state.model && state.dtype === dtype) return;
  if (state.loading) return state.loading;
  state.loading = (async () => {
    setStatus("bb-status", "loading transformers.js …");
    state.T = state.T || (await import(TRANSFORMERS_URL));
    setStatus("bb-status", `downloading DINOv2-S (${dtype}) … first time only, then cached by the browser`);
    const t0 = performance.now();
    state.proc = state.proc || (await state.T.AutoProcessor.from_pretrained(MODEL_ID));
    state.model = await state.T.AutoModel.from_pretrained(MODEL_ID, { dtype });
    state.dtype = dtype;
    // changing the backbone invalidates the cache (the cache key includes the backbone)
    for (const c of state.classes) for (const it of c.items) it.feat = null;
    state.trained = null;
    setStatus("bb-status", `ready · DINOv2-S ${dtype} · loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s`, "ok");
  })();
  try { await state.loading; } finally { state.loading = null; }
}

async function embed(canvases) {
  await loadBackbone();
  const imgs = canvases.map((c) => state.T.RawImage.fromCanvas(c));
  const inputs = await state.proc(imgs);
  const out = await state.model(inputs);
  const h = out.last_hidden_state; // [B, 1 + P, D]
  const [B, T, D] = h.dims;
  const data = h.data;
  const feats = [];
  for (let b = 0; b < B; b++) {
    const f = new Float32Array(2 * D);
    const base = b * T * D;
    for (let j = 0; j < D; j++) f[j] = data[base + j]; // CLS
    for (let t = 1; t < T; t++) for (let j = 0; j < D; j++) f[D + j] += data[base + t * D + j];
    for (let j = 0; j < D; j++) f[D + j] /= T - 1; // mean of patch tokens
    feats.push(f);
  }
  state.forward += B;
  return feats;
}

// ---------------------------------------------------------------- images
function shapeCanvas(kind, rng) {
  const s = 96, c = document.createElement("canvas");
  c.width = c.height = s;
  const g = c.getContext("2d");
  const img = g.createImageData(s, s);
  for (let i = 0; i < img.data.length; i += 4) {
    img.data[i] = rng() * 80; img.data[i + 1] = rng() * 80; img.data[i + 2] = rng() * 80; img.data[i + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  const r = (0.15 + rng() * 0.15) * s;
  const cx = r + rng() * (s - 2 * r), cy = r + rng() * (s - 2 * r);
  g.fillStyle = COLORS[Math.floor(rng() * COLORS.length)];
  g.beginPath();
  if (kind === "circle") g.arc(cx, cy, r, 0, Math.PI * 2);
  else if (kind === "square") g.rect(cx - r, cy - r, 2 * r, 2 * r);
  else if (kind === "triangle") { g.moveTo(cx, cy - r); g.lineTo(cx - r, cy + r); g.lineTo(cx + r, cy + r); g.closePath(); }
  else { const w = r / 3; g.rect(cx - r, cy - w, 2 * r, 2 * w); g.rect(cx - w, cy - r, 2 * w, 2 * r); }
  g.fill();
  return c;
}

function mulberry32(a) {
  return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
let randomSeed = 1000;

function fileToCanvas(file, maxSide = 512) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const im = new Image();
    im.onload = () => {
      const s = Math.min(1, maxSide / Math.max(im.width, im.height));
      const c = document.createElement("canvas");
      c.width = Math.round(im.width * s); c.height = Math.round(im.height * s);
      c.getContext("2d").drawImage(im, 0, 0, c.width, c.height);
      URL.revokeObjectURL(url);
      resolve(c);
    };
    im.onerror = reject;
    im.src = url;
  });
}

function thumb(canvas) {
  const t = document.createElement("canvas");
  t.width = t.height = 64;
  const s = Math.min(canvas.width, canvas.height);
  t.getContext("2d").drawImage(canvas, (canvas.width - s) / 2, (canvas.height - s) / 2, s, s, 0, 0, 64, 64);
  return t.toDataURL("image/jpeg", 0.8);
}

// ---------------------------------------------------------------- classes UI
function addClass(name) {
  const c = { name: name || `class ${state.classes.length + 1}`, items: [] };
  state.classes.push(c);
  renderClasses();
  return c;
}

function addItem(cls, canvas) {
  cls.items.push({ canvas, thumb: thumb(canvas), feat: null });
}

function isVal(cls, i) { return cls.items.length >= 4 && i % 4 === 3; }

function renderClasses() {
  const root = $("classes");
  root.innerHTML = "";
  state.classes.forEach((c, ci) => {
    const el = document.createElement("div");
    el.className = "cls";
    el.innerHTML = `
      <div class="top"><input type="text" value="${c.name.replace(/"/g, "&quot;")}" aria-label="class name">
        <button class="btn small" title="remove class">✕</button></div>
      <div class="thumbs"></div>
      <div class="actions">
        <label class="btn small">+ Photos<input type="file" accept="image/*" multiple hidden></label>
        <button class="btn small">Webcam ×5</button>
        <span class="muted" style="font-size:.82rem;margin-left:auto">${c.items.length} img</span>
      </div>`;
    const [nameInput] = el.getElementsByTagName("input");
    nameInput.oninput = () => { c.name = nameInput.value; };
    el.querySelector(".top .btn").onclick = () => { state.classes.splice(ci, 1); state.trained = null; renderClasses(); };
    const thumbs = el.querySelector(".thumbs");
    c.items.slice(0, 24).forEach((it, i) => {
      const im = document.createElement("img");
      im.src = it.thumb; if (isVal(c, i)) im.className = "val";
      thumbs.appendChild(im);
    });
    el.querySelector("input[type=file]").onchange = async (e) => {
      for (const f of e.target.files) addItem(c, await fileToCanvas(f));
      renderClasses(); extractPending();
    };
    el.querySelectorAll(".actions .btn")[1].onclick = () => captureWebcam(c, 5);
    root.appendChild(el);
  });
  updateKpis();
}

function updateKpis() {
  const items = state.classes.flatMap((c) => c.items);
  const cached = items.filter((i) => i.feat).length;
  $("k-cached").textContent = cached;
  $("k-backbone").textContent = state.forward;
  $("k-speed").textContent = state.extractMs ? (state.extracted / (state.extractMs / 1000)).toFixed(1) : "–";
  $("k-mem").textContent = `${((cached * 2 * DIM * 4) / 1024).toFixed(0)} KB`;
  const ready = state.classes.filter((c) => c.items.some((i) => i.feat)).length >= 2;
  $("train-btn").disabled = !ready || state.busy;
  if (!state.trained) setStatus("train-status", ready ? "ready to train" : "add at least 2 classes with images");
}

let extracting = null;
async function extractPending() {
  if (extracting) return extracting;
  extracting = (async () => {
    state.busy = true; updateKpis();
    try {
      for (;;) {
        const pending = state.classes.flatMap((c) => c.items).filter((i) => !i.feat);
        const total = state.classes.flatMap((c) => c.items).length;
        if (!pending.length) break;
        const batch = pending.slice(0, 4);
        const t0 = performance.now();
        const feats = await embed(batch.map((b) => b.canvas));
        state.extractMs += performance.now() - t0;
        state.extracted += batch.length;
        batch.forEach((b, i) => (b.feat = feats[i]));
        $("extract-meter").style.width = `${(100 * (total - pending.length + batch.length)) / total}%`;
        updateKpis();
      }
    } finally { state.busy = false; extracting = null; updateKpis(); }
  })();
  return extracting;
}

// ---------------------------------------------------------------- webcam
let stream = null;
async function getStream() {
  if (!stream) stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 320 }, audio: false });
  const v = $("cam");
  v.srcObject = stream;
  await v.play();
  return v;
}
function grab(video) {
  const c = document.createElement("canvas");
  c.width = video.videoWidth; c.height = video.videoHeight;
  c.getContext("2d").drawImage(video, 0, 0);
  return c;
}
async function captureWebcam(cls, n) {
  try {
    const v = await getStream();
    v.style.display = "block"; $("try-img").style.display = "none";
    for (let i = 0; i < n; i++) { await new Promise((r) => setTimeout(r, 250)); addItem(cls, grab(v)); }
    if (!state.camOn) { v.style.display = "none"; $("try-img").style.display = "block"; }
    renderClasses(); extractPending();
  } catch (e) { alert("Webcam not available: " + e.message); }
}

// ---------------------------------------------------------------- training
function dataset() {
  const named = state.classes.filter((c) => c.items.some((i) => i.feat));
  const Xtr = [], ytr = [], Xva = [], yva = [];
  named.forEach((c, ci) => c.items.forEach((it, i) => {
    if (!it.feat) return;
    (isVal(c, i) ? Xva : Xtr).push(it.feat);
    (isVal(c, i) ? yva : ytr).push(ci);
  }));
  return { classes: named.map((c) => c.name), Xtr, ytr, Xva, yva };
}

function timeIt(fn) { const t0 = performance.now(); const r = fn(); return [r, performance.now() - t0]; }

async function trainAll() {
  await extractPending();
  const d = dataset();
  if (d.classes.length < 2) return;
  const C = d.classes.length;
  const [st, tStats] = timeIt(() => H.stats(d.Xtr, 2 * DIM));
  const Z = H.standardize(d.Xtr, st), Zv = H.standardize(d.Xva, st);
  const results = [];
  const [ncm, t1] = timeIt(() => H.fitNCM(Z, d.ytr, C));
  results.push({ head: "ncm", what: "nearest class mean, no hyper-parameters", W: ncm.W, b: ncm.b, acc: H.accuracy(ncm.W, ncm.b, Zv, d.yva), ms: t1 + tStats });
  const [rid, t2] = timeIt(() => H.fitRidge(Z, d.ytr, C, Zv, d.yva));
  results.push({ head: "ridge", what: `closed-form ridge (λ=${rid.lambda})`, W: rid.W, b: rid.b, acc: Zv.length ? rid.score : NaN, ms: t2 + tStats });
  await new Promise((r) => setTimeout(r, 0)); // let the UI breathe
  const [lg, t3] = timeIt(() => H.fitLogreg(Z, d.ytr, C, Zv, d.yva));
  results.push({ head: "logreg", what: `logistic regression, Adam (wd=${lg.weight_decay})`, W: lg.W, b: lg.b, acc: Zv.length ? lg.score : NaN, ms: t3 + tStats });
  const scored = results.filter((r) => !Number.isNaN(r.acc));
  const best = scored.length ? scored.reduce((a, r) => (r.acc > a.acc + 1e-9 ? r : a)) : results[1];
  state.trained = { ...best, st, classes: d.classes, results, nTrain: Z.length, nVal: Zv.length };
  renderTrain();
  return state.trained;
}

function renderTrain() {
  const t = state.trained;
  const tb = $("train-table").querySelector("tbody");
  tb.innerHTML = t.results.map((r) => `<tr class="${r === t.results.find((x) => x.head === t.head) ? "best" : ""}">
    <td><code>${r.head}</code></td><td>${r.what}</td>
    <td class="num">${Number.isNaN(r.acc) ? "–" : (100 * r.acc).toFixed(1) + "%"}</td>
    <td class="num">${r.ms < 1 ? r.ms.toFixed(2) : r.ms.toFixed(0)} ms</td>
    <td>${r.head === t.head ? "✓" : ""}</td></tr>`).join("");
  setStatus("train-status", `${t.nTrain} train / ${t.nVal} val images · backbone passes still ${state.forward}`, "ok");
  $("export-btn").disabled = false;
  $("try-random").disabled = !state.exampleLoaded;
  $("bars").innerHTML = '<span class="muted">Upload an image, start the webcam or draw a random shape.</span>';
}

// ---------------------------------------------------------------- inference
async function predictCanvas(canvas) {
  const t = state.trained;
  if (!t) return null;
  const t0 = performance.now();
  const [f] = await embed([canvas]);
  const t1 = performance.now();
  const [z] = H.standardize([f], t.st);
  const p = H.softmax(H.linearPredict(t.W, t.b, z));
  const t2 = performance.now();
  return { probs: p, label: t.classes[p.indexOf(Math.max(...p))], backboneMs: t1 - t0, headMs: t2 - t1 };
}

function renderBars(res) {
  const t = state.trained;
  const order = res.probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 6);
  $("bars").innerHTML = order.map(([p, i]) => `<div class="bar"><span class="lbl">${t.classes[i]}</span>
    <div class="track"><div class="fill" style="width:${(100 * p).toFixed(1)}%"></div></div>
    <span class="pct">${(100 * p).toFixed(1)}%</span></div>`).join("");
  $("latency").textContent = `backbone ${res.backboneMs.toFixed(0)} ms + head ${res.headMs.toFixed(2)} ms`;
  updateKpis();
}

async function tryCanvas(canvas) {
  if (!state.trained) { $("bars").innerHTML = '<span class="muted">Train a head first (step 3).</span>'; return; }
  $("try-img").src = canvas.toDataURL("image/jpeg", 0.9);
  renderBars(await predictCanvas(canvas));
}

async function camLoop() {
  const v = $("cam");
  while (state.camOn) {
    if (state.trained && v.videoWidth) renderBars(await predictCanvas(grab(v)));
    await new Promise((r) => requestAnimationFrame(r));
  }
}

// ---------------------------------------------------------------- export
function download(name, data, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([data], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function exportFiles() {
  const t = state.trained;
  return H.exportRun({
    W: t.W, b: t.b, st: t.st, fields: FIELDS, dim: DIM, classes: t.classes, headName: t.head,
    backbone: BACKBONE_SPEC,
    metrics: { val_acc: t.acc, browser_backbone_dtype: state.dtype, n_train: t.nTrain, n_val: t.nVal },
  });
}

// ---------------------------------------------------------------- example
async function loadExample() {
  state.classes = [];
  const rng = mulberry32(7);
  for (const s of SHAPES) {
    const c = addClass(s);
    for (let i = 0; i < 24; i++) addItem(c, shapeCanvas(s, rng));
  }
  state.exampleLoaded = true;
  state.trained = null;
  renderClasses();
  await extractPending();
}

function setStatus(id, msg, kind) {
  const el = $(id);
  el.textContent = msg;
  el.className = "status" + (kind ? " " + kind : "");
}

// ---------------------------------------------------------------- wiring
$("bb-load").onclick = () => loadBackbone().then(extractPending).catch((e) => setStatus("bb-status", "error: " + e.message, "warn"));
$("bb-select").onchange = () => { if (state.model) loadBackbone().then(extractPending); };
$("example-btn").onclick = () => loadExample().catch((e) => setStatus("bb-status", "error: " + e.message, "warn"));
$("add-class").onclick = () => addClass();
$("train-btn").onclick = () => trainAll();
$("try-file").onchange = async (e) => { if (e.target.files[0]) tryCanvas(await fileToCanvas(e.target.files[0])); };
$("try-random").onclick = () => {
  const rng = mulberry32(randomSeed++);
  tryCanvas(shapeCanvas(SHAPES[Math.floor(rng() * 4)], rng));
};
$("try-cam").onclick = async () => {
  if (state.camOn) { state.camOn = false; $("cam").style.display = "none"; $("try-img").style.display = "block"; $("try-cam").textContent = "Live webcam"; return; }
  try {
    const v = await getStream();
    state.camOn = true; v.style.display = "block"; $("try-img").style.display = "none"; $("try-cam").textContent = "Stop webcam";
    camLoop();
  } catch (e) { alert("Webcam not available: " + e.message); }
};
$("export-btn").onclick = () => {
  const { config, weights } = exportFiles();
  download("config.json", config, "application/json");
  setTimeout(() => download("head.safetensors", weights, "application/octet-stream"), 300);
};

addClass("class 1");
addClass("class 2");

// Hooks for automated tests (Playwright) -- harmless for users.
window.fmhtDemo = {
  state,
  loadExample,
  trainAll,
  exportFiles: () => {
    const { config, weights } = exportFiles();
    let bin = "";
    weights.forEach((v) => (bin += String.fromCharCode(v)));
    return { config, weights: btoa(bin) };
  },
  async heldOut(n = 24, seed = 4242) {
    const rng = mulberry32(seed), out = [];
    for (let i = 0; i < n; i++) {
      const kind = SHAPES[i % 4];
      const c = shapeCanvas(kind, rng);
      const r = await predictCanvas(c);
      out.push({ png: c.toDataURL("image/png"), truth: kind, label: r.label, backboneMs: r.backboneMs });
    }
    return out;
  },
};
