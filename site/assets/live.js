// Live good-only inspection. Remembers the patches of whatever the camera shows first,
// then lights up patches that resemble none of them. Same idea as `fmht inspect`, on video.
const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MODEL_ID = "onnx-community/dinov2-small-ONNX";
const PX = 224, G = 16, P = G * G, D = 384;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const NOVEL = 0.1;       // a patch joins the memory when it is at least this far from it
const BANK_MAX = 2400;   // patches; keeps matching fast on phones
const TOP = 3;           // the score is the mean of the most suspicious patches (about 1 %)
const MARGIN = 1.3, FLOOR = 0.15;
const HOLD = 0.9;        // NG goes back to OK only below this share of the limit, so it does not flicker
const TINT = 2;          // weight of the colour difference (brightness-free) next to the feature distance
const AIM_MS = 3000, LEARN_MIN = 16, LEARN_MAX = 24, LEARN_MS = 8000;

const TXT = {
  ja: {
    other: "English", back: "検査デモ", lib: "準備しています", dl: (a, b) => `初回だけモデルを読み込みます（${a} / ${b} MB）`,
    cam: "カメラの使用を許可してください", aim: (s) => `良品を映してください（${s}）`, aimMsg: "映したものを、このあと自動で覚えます。",
    learn: "覚えています", learnMsg: "良品を映したまま、少しだけ動かしてください。良品がいくつかあれば、順に見せてください。",
    ok: "OK", okMsg: "覚えた良品と同じです", ng: "NG", ngMsg: "赤いところが良品と違います",
    diff: "別の物が映っています", diffMsg: "これを検査したいときは「覚え直す」を押してください。",
    n: "NG の回数", again: "覚え直す", tip: "傷・汚れ・欠け・部品の有無など、見た目の違いを探します。明るさや向きが大きく変わると、良品でも赤くなることがあります。映像は端末の外へ送られません。",
    perf: (ms) => `1回の判定 ${ms} ms`, noCam: "カメラを使えません", noCamMsg: "ブラウザの設定でカメラを許可してから、もう一度お試しください。", retry: "もう一度",
    fail: "読み込めませんでした", failMsg: "通信環境を確認して、もう一度お試しください。",
  },
  en: {
    other: "日本語", back: "Inspection demo", lib: "Getting ready", dl: (a, b) => `Loading the model, first time only (${a} / ${b} MB)`,
    cam: "Please allow the camera", aim: (s) => `Show a good part (${s})`, aimMsg: "It will be remembered automatically.",
    learn: "Learning", learnMsg: "Keep the good part in view and move it a little. If you have several, show them one after another.",
    ok: "OK", okMsg: "Looks like the good part", ng: "NG", ngMsg: "Red areas differ from the good part",
    diff: "This is something else", diffMsg: "To inspect this instead, press “Learn again”.",
    n: "NG count", again: "Learn again", tip: "It looks for visible differences: scratches, dirt, chips, missing pieces. A big change of light or angle can turn a good part red. The video never leaves your device.",
    perf: (ms) => `${ms} ms per check`, noCam: "Cannot use the camera", noCamMsg: "Allow the camera in your browser settings and try again.", retry: "Try again",
    fail: "Could not load", failMsg: "Check your connection and try again.",
  },
};
const $ = (id) => document.getElementById(id);
const q = new URLSearchParams(location.search).get("lang");
let lang = TXT[q] ? q : (navigator.language || "en").startsWith("ja") ? "ja" : "en";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------- memory of good patches
export class Memory {
  constructor() { this.bank = new Float32Array(BANK_MAX * D); this.tint = new Float32Array(BANK_MAX * 2); this.n = 0; this.seen = []; this.limit = Infinity; }
  /** (P, D) unit features + (P, 2) tints -> distance of every patch to the nearest remembered one */
  distance({ f, c }) {
    const { bank, tint, n } = this, out = new Float32Array(P).fill(1);
    for (let p = 0; p < P; p++) {
      const o = p * D;
      let best = -9;
      for (let m = 0; m < n; m++) {
        const b = m * D;
        let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (let j = 0; j < D; j += 4) {
          s0 += f[o + j] * bank[b + j]; s1 += f[o + j + 1] * bank[b + j + 1];
          s2 += f[o + j + 2] * bank[b + j + 2]; s3 += f[o + j + 3] * bank[b + j + 3];
        }
        const u = c[2 * p] - tint[2 * m], v = c[2 * p + 1] - tint[2 * m + 1];
        const s = s0 + s1 + s2 + s3 - TINT * (u * u + v * v);
        if (s > best) best = s;
      }
      out[p] = 1 - best;
    }
    return out;
  }
  static score(d) { return Array.from(d).sort((a, b) => b - a).slice(0, TOP).reduce((a, b) => a + b, 0) / TOP; }
  learn(x) {
    const d = this.distance(x);
    if (this.n) this.seen.push(Memory.score(d)); // how new a good view still looks, before learning it
    for (let p = 0; p < P && this.n < BANK_MAX; p++) {
      if (d[p] <= NOVEL) continue;
      this.bank.set(x.f.subarray(p * D, (p + 1) * D), D * this.n);
      this.tint.set(x.c.subarray(2 * p, 2 * p + 2), 2 * this.n++);
    }
  }
  finish() {
    const late = this.seen.slice(this.seen.length >> 1).sort((a, b) => a - b);
    this.limit = Math.max(FLOOR, MARGIN * late[late.length >> 1]);
  }
}

// ---------------------------------------------------------------- model
let T, model;
const work = document.createElement("canvas");
work.width = work.height = PX;
const wx = work.getContext("2d", { willReadFrequently: true });

async function features(v) {
  const s = Math.min(v.videoWidth, v.videoHeight);
  wx.drawImage(v, (v.videoWidth - s) / 2, (v.videoHeight - s) / 2, s, s, 0, 0, PX, PX);
  const px = wx.getImageData(0, 0, PX, PX).data, x = new Float32Array(3 * PX * PX);
  for (let i = 0; i < PX * PX; i++) for (let c = 0; c < 3; c++) x[c * PX * PX + i] = (px[4 * i + c] / 255 - MEAN[c]) / STD[c];
  const h = (await model({ pixel_values: new T.Tensor("float32", x, [1, 3, PX, PX]) })).last_hidden_state;
  const f = Float32Array.from(h.data.subarray((h.dims[1] - P) * D));
  for (let p = 0; p < P; p++) {
    let n = 0;
    for (let j = p * D; j < (p + 1) * D; j++) n += f[j] * f[j];
    n = 1 / Math.sqrt(n || 1);
    for (let j = p * D; j < (p + 1) * D; j++) f[j] *= n;
  }
  const sum = new Float32Array(3 * P), c = new Float32Array(2 * P), cell = PX / G;
  for (let i = 0; i < PX * PX; i++) {
    const p = 3 * (Math.floor(i / PX / cell) * G + Math.floor((i % PX) / cell));
    for (let k = 0; k < 3; k++) sum[p + k] += px[4 * i + k] / (255 * cell * cell);
  }
  for (let p = 0; p < P; p++) {
    const [R, Gr, B] = sum.subarray(3 * p, 3 * p + 3), t = R + Gr + B + 0.3;
    c[2 * p] = (R - Gr) / t; c[2 * p + 1] = (B - Gr) / t;
  }
  return { f, c };
}

async function loadModel() {
  T ||= await import(TRANSFORMERS_URL);
  const files = new Map();
  model ||= await T.AutoModel.from_pretrained(MODEL_ID, {
    device: "wasm", dtype: "q8",
    progress_callback: (p) => {
      if (p.status !== "progress" || !p.total) return;
      files.set(p.file, [p.loaded, p.total]);
      let a = 0, b = 0;
      for (const [l, t] of files.values()) { a += l; b += t; }
      if (S.state === "load") say("load", "lib", ["dl", (a / 1e6).toFixed(0), (b / 1e6).toFixed(0)], a / b);
    },
  });
}

// ---------------------------------------------------------------- screen
const S = { state: "load", mem: null, scores: [], ngs: 0, last: "", said: null, relearn: false };
function say(state, big, msg = "", frac = null) {
  S.state = state; S.said = [state, big, msg, frac];
  const t = TXT[lang], tx = (k) => (Array.isArray(k) ? t[k[0]](...k.slice(1)) : k ? t[k] : "");
  $("app").dataset.state = state;
  $("big").textContent = tx(big);
  $("msg").textContent = tx(msg);
  $("meter").hidden = frac === null;
  if (frac !== null) $("fill").style.width = `${100 * frac}%`;
}
function text() {
  const t = TXT[lang];
  document.documentElement.lang = lang;
  $("lang").textContent = t.other; $("back").textContent = t.back; $("again").textContent = t.again;
  $("n-label").textContent = t.n; $("tip").textContent = t.tip; $("retry").textContent = t.retry;
  if (S.said) say(...S.said);
}
function paint(d) {
  const c = $("heat"), x = c.getContext("2d");
  c.width = c.height = 480;
  if (!d) return;
  // the most suspicious spot is always visible, also in the frame where the score just dips
  const small = document.createElement("canvas"), px = new ImageData(G, G), top = Memory.score(d);
  const from = Math.max(0.75 * Math.min(S.mem.limit, top), 0.6 * top); // relative to the peak: mild differences stay dark
  small.width = small.height = G;
  for (let i = 0; i < P; i++) px.data.set([255, 30, 20, 215 * Math.min(1, Math.max(0, (d[i] - from) / (0.9 * top - from)))], 4 * i);
  small.getContext("2d").putImageData(px, 0, 0);
  x.imageSmoothingQuality = "high";
  x.drawImage(small, 0, 0, 480, 480);
}
function snapshot() {
  const c = document.createElement("canvas"), im = new Image();
  c.width = c.height = 240;
  const x = c.getContext("2d");
  x.drawImage(work, 0, 0, 240, 240); // the exact frame that was judged
  x.drawImage($("heat"), 0, 0, 240, 240);
  im.src = c.toDataURL("image/jpeg", 0.8); im.alt = "NG";
  $("shots").prepend(im);
  while ($("shots").children.length > 8) $("shots").lastChild.remove();
}

// ---------------------------------------------------------------- run
async function camera() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: "environment" }, width: { ideal: 960 }, height: { ideal: 960 } } });
  const v = $("video"), tr = stream.getVideoTracks()[0];
  v.srcObject = stream;
  await v.play();
  $("view").classList.toggle("mirror", tr.getSettings().facingMode === "user");
  tr.onended = () => { v.srcObject = null; fail("noCam"); };
}
let dead = false;
function fail(k) { dead = true; say("load", k, `${k}Msg`); $("retry").hidden = false; $("again").disabled = true; }

async function learn() {
  const v = $("video");
  S.relearn = false; S.mem = new Memory(); S.scores = []; S.last = "";
  $("again").disabled = true;
  paint(null);
  for (let s = AIM_MS / 1000; s > 0; s--) { say("learn", ["aim", s], "aimMsg", 0); await sleep(1000); }
  const t0 = performance.now();
  for (let i = 0; !dead; i++) {
    const done = Math.min(i / LEARN_MIN, (performance.now() - t0) / LEARN_MS);
    if (i >= LEARN_MAX || done >= 1) break;
    say("learn", "learn", "learnMsg", Math.max(done, i / LEARN_MAX));
    S.mem.learn(await features(v));
    await sleep(0);
  }
  S.mem.finish();
  $("again").disabled = false;
}

function verdict(d) {
  S.scores.push(Memory.score(d));
  if (S.scores.length > 3) S.scores.shift();
  const mid = [...S.scores].sort((a, b) => a - b)[S.scores.length >> 1], lim = S.mem.limit * (S.last === "ng" ? HOLD : 1);
  const share = d.reduce((n, x) => n + (x > lim), 0) / P;
  return mid <= lim ? "ok" : share > 0.5 ? "other" : "ng";
}

async function loop() {
  const v = $("video");
  let ms = 0;
  while (!dead) {
    if (!S.mem || S.relearn) await learn();
    if (dead) break;
    if (document.hidden) { await sleep(300); continue; }
    const t0 = performance.now(), d = S.mem.distance(await features(v)), k = verdict(d);
    ms = ms ? 0.8 * ms + 0.2 * (performance.now() - t0) : performance.now() - t0;
    paint(k === "ng" ? d : null);
    say(k, k === "other" ? "diff" : k, k === "other" ? "diffMsg" : `${k}Msg`);
    if (k === "ng" && S.last !== "ng") { $("n").textContent = ++S.ngs; snapshot(); navigator.vibrate?.(120); }
    S.last = k;
    $("perf").textContent = TXT[lang].perf(ms.toFixed(0));
    await sleep(0);
  }
}

async function start() {
  dead = false;
  $("retry").hidden = true;
  say("load", "lib", "cam", 0);
  const m = loadModel();
  m.catch(() => {});
  try { await camera(); } catch (e) { console.warn(e); return fail("noCam"); }
  if (S.said[2] === "cam") say("load", "lib", "", 0);
  try { await m; } catch (e) { console.warn(e); return fail("fail"); }
  navigator.wakeLock?.request("screen").catch(() => {});
  loop().catch((e) => { console.error(e); fail("fail"); });
}
$("again").onclick = () => { S.relearn = true; $("again").disabled = true; };
$("retry").onclick = start;
$("lang").onclick = () => { lang = lang === "ja" ? "en" : "ja"; text(); };
window.fmhtLive = S;
text();
navigator.serviceWorker?.register("sw.js").catch(() => {});
start();
