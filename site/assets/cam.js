// fmht live camera demo: hold a class button to teach, release to see live predictions.
// Frozen DINOv2-S (ONNX via transformers.js) -> 768-d feature per frame -> cached -> NCM head in JS.
import * as H from "./heads.js";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MODEL_ID = "onnx-community/dinov2-small-ONNX";
const DIM = 384;
const FIELDS = ["cls", "mean"];
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const PALETTE = ["#e0453a", "#2f7fe0", "#2fa84f", "#e0a21f", "#9b51e0", "#e05fa8", "#14a3a3", "#6b7280"];
const DEFAULT_CLASSES = ["✊ rock", "✋ paper", "✌️ scissors"];
const MAX_PER_CLASS = 200;

const $ = (id) => document.getElementById(id);
const S = {
  T: null, model: null, engine: null, loading: null,
  size: 112,
  classes: [], // { name, color, feats: Float32Array[], thumbs: dataURL[] }
  head: null, // { W, b, st, classes } -- refit whenever the cache changes
  dirty: true,
  recording: -1,
  stream: null, facing: "environment", running: false,
  probs: null, forward: 0, msEma: null,
};

// ------------------------------------------------------------------ backbone
async function loadBackbone(engine = $("engine").value) {
  if (S.model && S.engine === engine) return;
  if (S.loading) return S.loading;
  S.loading = (async () => {
    status("loading transformers.js…", 0.02);
    S.T = S.T || (await import(TRANSFORMERS_URL));
    const files = new Map();
    const progress_callback = (p) => {
      if (p.status === "progress" && p.total) {
        files.set(p.file, [p.loaded, p.total]);
        let a = 0, b = 0;
        for (const [l, t] of files.values()) { a += l; b += t; }
        status(`downloading DINOv2-S (${(a / 1e6).toFixed(1)} / ${(b / 1e6).toFixed(0)} MB, cached afterwards)…`, a / b);
      }
    };
    const opts = engine === "webgpu" ? { device: "webgpu", dtype: "fp16" } : { device: "wasm", dtype: "q8" };
    try {
      S.model = await S.T.AutoModel.from_pretrained(MODEL_ID, { ...opts, progress_callback });
      S.engine = engine;
      await embedPixels(new Float32Array(3 * S.size * S.size), 1); // warm-up, also validates the engine
    } catch (e) {
      if (engine !== "wasm") {
        console.warn("WebGPU failed, falling back to WebAssembly", e);
        $("engine").value = "wasm";
        S.model = null; S.loading = null;
        return loadBackbone("wasm");
      }
      throw e;
    }
    status(`ready · DINOv2-S · ${engine === "webgpu" ? "WebGPU fp16" : "WebAssembly int8"}`, 1, true);
  })();
  try { await S.loading; } finally { S.loading = null; }
}

async function embedPixels(pixels, B) {
  const n = S.size;
  const x = new S.T.Tensor("float32", pixels, [B, 3, n, n]);
  const out = await S.model({ pixel_values: x });
  const h = out.last_hidden_state;
  const [, T, D] = h.dims;
  const data = h.data instanceof Float32Array ? h.data : Float32Array.from(h.data);
  const feats = [];
  for (let b = 0; b < B; b++) {
    const f = new Float32Array(2 * D), base = b * T * D;
    for (let j = 0; j < D; j++) f[j] = data[base + j];
    for (let t = 1; t < T; t++) { const o = base + t * D; for (let j = 0; j < D; j++) f[D + j] += data[o + j]; }
    for (let j = 0; j < D; j++) f[D + j] /= T - 1;
    feats.push(f);
  }
  S.forward += B;
  return feats;
}

// fmht's preprocessing in one drawImage: shorter side -> round(size*256/224), centre crop size x size.
const work = document.createElement("canvas");
const wctx = work.getContext("2d", { willReadFrequently: true });
function preprocess(src, w, h) {
  const n = S.size, resize = Math.round((n * 256) / 224);
  const side = (Math.min(w, h) * n) / resize;
  work.width = work.height = n;
  wctx.drawImage(src, (w - side) / 2, (h - side) / 2, side, side, 0, 0, n, n);
  const px = wctx.getImageData(0, 0, n, n).data, hw = n * n;
  const out = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i++) for (let c = 0; c < 3; c++) out[c * hw + i] = (px[4 * i + c] / 255 - MEAN[c]) / STD[c];
  return out;
}
function thumbOf() {
  const t = document.createElement("canvas");
  t.width = t.height = 48;
  t.getContext("2d").drawImage(work, 0, 0, 48, 48);
  return t.toDataURL("image/jpeg", 0.7);
}
async function featureOf(src, w, h) {
  const px = preprocess(src, w, h);
  const thumb = thumbOf();
  const t0 = performance.now();
  const [f] = await embedPixels(px, 1);
  const ms = performance.now() - t0;
  S.msEma = S.msEma == null ? ms : 0.8 * S.msEma + 0.2 * ms;
  return { f, thumb, ms };
}

// ------------------------------------------------------------------ head
function fitHead() {
  const used = S.classes.map((c, i) => [c, i]).filter(([c]) => c.feats.length);
  if (used.length < 2) { S.head = null; S.dirty = false; return; }
  const X = [], y = [];
  used.forEach(([c], k) => c.feats.forEach((f) => { X.push(f); y.push(k); }));
  const st = H.stats(X, 2 * DIM);
  // with only a handful of samples some dimensions barely vary: floor the std at half its median
  const med = Float64Array.from(st.sd).sort()[st.sd.length >> 1];
  for (let j = 0; j < st.sd.length; j++) st.sd[j] = Math.max(st.sd[j], 0.5 * med);
  const { W, b } = H.fitNCM(H.standardize(X, st), y, used.length);
  S.head = { W, b, st, idx: used.map(([, i]) => i), n: X.length };
  S.dirty = false;
}

function predict(f) {
  if (S.dirty) fitHead();
  if (!S.head) return null;
  const [z] = H.standardize([f], S.head.st);
  const p = H.softmax(H.linearPredict(S.head.W, S.head.b, z));
  const full = new Float64Array(S.classes.length);
  S.head.idx.forEach((ci, k) => (full[ci] = p[k]));
  return full;
}

// ------------------------------------------------------------------ camera loop
async function startCamera() {
  stopStream();
  S.stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: S.facing }, width: { ideal: 640 }, height: { ideal: 640 } }, audio: false,
  });
  const v = $("video");
  v.srcObject = S.stream;
  await v.play();
  const track = S.stream.getVideoTracks()[0];
  const facing = track.getSettings().facingMode;
  v.classList.toggle("mirror", facing === "user" || (!facing && S.facing === "user"));
  $("start").hidden = true;
  $("viewport").classList.remove("photo");
  $("viewport").classList.add("live");
  $("flip").hidden = false;
  if (!S.running) loop();
}
function stopStream() { if (S.stream) S.stream.getTracks().forEach((t) => t.stop()); S.stream = null; }

async function loop() {
  S.running = true;
  const v = $("video");
  while (S.running) {
    if (!S.model || !v.videoWidth) { await sleep(50); continue; }
    const rec = S.recording;
    const { f, thumb } = await featureOf(v, v.videoWidth, v.videoHeight);
    if (rec >= 0 && S.recording === rec && S.classes[rec]) addSample(rec, f, thumb);
    else showPrediction(predict(f));
    $("perf").textContent = `backbone ${S.msEma.toFixed(0)} ms · ${(1000 / Math.max(S.msEma, 1)).toFixed(1)} fps · ${S.size}px`;
    await new Promise((r) => requestAnimationFrame(r));
  }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function addSample(ci, f, thumb) {
  const c = S.classes[ci];
  if (c.feats.length >= MAX_PER_CLASS) { c.feats.shift(); c.thumbs.shift(); }
  c.feats.push(f); c.thumbs.push(thumb);
  S.dirty = true;
  renderClass(ci);
  updateMeta();
}

// ------------------------------------------------------------------ UI
function status(msg, frac, done) {
  $("load-status").textContent = msg;
  $("load-meter").style.width = `${Math.round(100 * Math.min(1, frac))}%`;
  $("viewport").classList.toggle("ready", !!done);
}

function addClass(name) {
  const i = S.classes.length;
  S.classes.push({ name: name || `class ${i + 1}`, color: PALETTE[i % PALETTE.length], feats: [], thumbs: [] });
  renderClasses();
}

function renderClasses() {
  const root = $("classes");
  root.innerHTML = "";
  S.classes.forEach((c, ci) => {
    const el = document.createElement("div");
    el.className = "cls";
    el.style.setProperty("--c", c.color);
    el.innerHTML = `
      <div class="top">
        <input value="${c.name.replace(/"/g, "&quot;")}" aria-label="class name" spellcheck="false">
        <button class="mini" title="remove class">✕</button>
      </div>
      <div class="prob"><div></div><span></span></div>
      <div class="trow"><div class="thumbs"></div>
        <label class="mini" title="add photos from your gallery">＋🖼<input type="file" accept="image/*" multiple hidden></label></div>
      <button class="hold">Hold<span class="count"></span></button>`;
    const inp = el.querySelector("input");
    inp.oninput = () => { c.name = inp.value; };
    el.querySelector("button.mini").onclick = () => {
      S.classes.splice(ci, 1); S.dirty = true; S.recording = -1; renderClasses(); updateMeta();
    };
    el.querySelector("input[type=file]").onchange = (e) => addPhotos(ci, e.target.files);
    const hold = el.querySelector(".hold");
    const on = (e) => {
      e.preventDefault();
      if (!S.stream) { startCamera().catch(camError); return; }
      S.recording = ci; hold.classList.add("on"); hold.setPointerCapture?.(e.pointerId);
    };
    const off = () => { if (S.recording === ci) S.recording = -1; hold.classList.remove("on"); };
    hold.addEventListener("pointerdown", on);
    ["pointerup", "pointercancel", "lostpointercapture"].forEach((t) => hold.addEventListener(t, off));
    hold.addEventListener("contextmenu", (e) => e.preventDefault());
    root.appendChild(el);
    renderClass(ci, el);
  });
  updateMeta();
}

function renderClass(ci, el = $("classes").children[ci]) {
  const c = S.classes[ci];
  if (!el) return;
  el.querySelector(".count").textContent = c.feats.length ? ` · ${c.feats.length}` : "";
  const th = el.querySelector(".thumbs");
  const last = c.thumbs.slice(-12);
  th.innerHTML = last.length ? last.map((t) => `<img src="${t}" alt="">`).join("") : '<span class="empty">no samples</span>';
}

let smooth = null;
function showPrediction(p) {
  const pred = $("pred");
  if (!p) { pred.hidden = true; smooth = null; setProbs(null); return; }
  smooth = smooth && smooth.length === p.length ? smooth.map((s, i) => 0.5 * s + 0.5 * p[i]) : Array.from(p);
  const k = smooth.indexOf(Math.max(...smooth));
  pred.hidden = false;
  pred.style.setProperty("--c", S.classes[k].color);
  $("pred-label").textContent = S.classes[k].name;
  $("pred-conf").textContent = `${(100 * smooth[k]).toFixed(0)}%`;
  setProbs(smooth);
}
function setProbs(p) {
  [...$("classes").children].forEach((el, i) => {
    const v = p ? p[i] || 0 : 0;
    el.querySelector(".prob div").style.width = `${(100 * v).toFixed(1)}%`;
    el.querySelector(".prob span").textContent = p ? `${(100 * v).toFixed(0)}%` : "";
    el.classList.toggle("top1", !!p && v === Math.max(...p));
  });
}

function updateMeta() {
  const n = S.classes.reduce((a, c) => a + c.feats.length, 0);
  const used = S.classes.filter((c) => c.feats.length).length;
  $("export").disabled = used < 2;
  $("hint").textContent = used >= 2
    ? "Live: point the camera around. Hold a button again to add more examples where it is wrong."
    : used === 1 ? "Now hold another class button on something different."
      : "① Hold a button to teach a class (2+ classes) ② release and watch the live prediction";
  $("stats").textContent = `${n} cached features (${((n * 2 * DIM * 4) / 1024).toFixed(0)} KB) · ${S.forward} backbone passes · ` +
    `head refits on every new sample; the backbone never trains.`;
}

async function addPhotos(ci, files) {
  await loadBackbone();
  for (const file of files) {
    const im = await loadImage(file);
    const { f, thumb } = await featureOf(im, im.naturalWidth, im.naturalHeight);
    addSample(ci, f, thumb);
  }
}
function loadImage(file) {
  return new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => res(im);
    im.onerror = rej;
    im.src = URL.createObjectURL(file);
  });
}

async function testPhoto(file) {
  await loadBackbone();
  const im = await loadImage(file);
  const { f } = await featureOf(im, im.naturalWidth, im.naturalHeight);
  const p = predict(f);
  if (!p) { alert("Teach at least two classes first."); return; }
  smooth = null;
  showPrediction(p);
  const k = p.indexOf(Math.max(...p));
  const vp = $("viewport");
  vp.style.backgroundImage = `url(${im.src})`;
  vp.classList.add("photo");
  $("start").hidden = true;
  $("perf").textContent = `photo · predicted “${S.classes[k].name}” (${(100 * p[k]).toFixed(0)}%)`;
}

function camError(e) {
  $("load-status").textContent = `Camera not available (${e.name || e.message}). You can still add photos with 🖼 and use “Test a photo”.`;
  $("start").hidden = false;
}

function exportHead() {
  fitHead();
  const h = S.head, names = h.idx.map((i) => S.classes[i].name);
  const backbone = {
    name: "dinov2-s", source: "hf", model_id: "facebook/dinov2-small", revision: null,
    embed_dim: 384, num_layers: 12, patch_size: 14, image_size: S.size, resize_size: Math.round((S.size * 256) / 224),
    mean: MEAN, std: STD, modality: "image", num_frames: 1, family: "dino", extra: { model_type: "dinov2", dtype: "float32" },
  };
  const { config, weights } = H.exportRun({
    W: h.W, b: h.b, st: h.st, fields: FIELDS, dim: DIM, classes: names, headName: "ncm", backbone,
    imageSize: S.size,
    metrics: { n_train: h.n, browser_backbone: S.engine === "webgpu" ? "fp16" : "int8", trained_in: "fmht live camera demo" },
  });
  const dl = (name, data, type) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([data], { type }));
    a.download = name; a.click();
  };
  dl("config.json", config, "application/json");
  setTimeout(() => dl("head.safetensors", weights, "application/octet-stream"), 300);
  return { config, weights };
}

// ------------------------------------------------------------------ wiring
$("start-btn").onclick = () => startCamera().catch(camError);
$("photo-only-input").onchange = (e) => { $("start").hidden = true; addPhotos(0, e.target.files); };
$("flip").onclick = () => { S.facing = S.facing === "user" ? "environment" : "user"; startCamera().catch(camError); };
$("add-class").onclick = () => addClass();
$("reset").onclick = () => { S.classes.forEach((c) => { c.feats = []; c.thumbs = []; }); S.dirty = true; renderClasses(); showPrediction(null); };
$("export").onclick = exportHead;
$("test-photo").onchange = (e) => e.target.files[0] && testPhoto(e.target.files[0]);
$("res").onchange = () => {
  const has = S.classes.some((c) => c.feats.length);
  if (has && !confirm("Changing the resolution changes the features, so the cache is cleared. Continue?")) {
    $("res").value = String(S.size); return;
  }
  S.size = +$("res").value; S.msEma = null;
  $("reset").onclick();
};
$("engine").onchange = () => {
  S.classes.forEach((c) => { c.feats = []; c.thumbs = []; }); S.dirty = true; renderClasses(); showPrediction(null);
  loadBackbone().catch((e) => status("error: " + e.message, 0));
};
if (!navigator.gpu) $("engine").querySelector("[value=webgpu]").disabled = true;
document.addEventListener("visibilitychange", () => { if (document.hidden) S.recording = -1; });

DEFAULT_CLASSES.forEach((n) => addClass(n));
loadBackbone().catch((e) => status("could not load the model: " + e.message, 0));

// hooks for automated tests
window.fmhtCam = { S, featureOf, addSample, predict, exportHead, loadBackbone };
