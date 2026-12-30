// Live good-only inspection. Remembers the patches of whatever the camera shows first,
// then lights up patches that resemble none of them. Same idea as `fmht inspect`, on video.
// "This is good" adds to the memory; "This is defective" trains a small linear head on the spot.
const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MODEL_ID = "onnx-community/dinov2-small-ONNX";
const PX = 224, G = 16, P = G * G, D = 384;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const NOVEL = 0.1;       // a patch joins the memory when it is at least this far from it
const BANK_MAX = 2400;   // patches; keeps matching fast on phones
const BANK_ALL = 3600;   // the same, with good parts taught later
const TEACH = 8;         // frames per press of a teach button
const NOVEL_TAUGHT = 0.05; // a taught good part is remembered more densely
const BAD_PATCHES = 6, HARD_PATCHES = 12; // per frame: examples of a defect, and the oddest good patches
const LOST_MARGIN = 1.7, LOST_FLOOR = 0.2; // stricter: a missing thing scores far higher than a change of light
const VIEWS = 4, VIEWS_MAX = 32; // remembered views compared when looking for missing things, and kept
const HEAD_WEIGHT = 2, RIDGE = 0.01, FOLDS = 4; // as in `fmht inspect`
const TOP = 3;           // the score is the mean of the most suspicious patches (about 1 %)
const MARGIN = 1.3, FLOOR = 0.15;
const HOLD = 0.9;        // NG goes back to OK only below this share of the limit, so it does not flicker
const TINT = 2;          // weight of the colour difference (brightness-free) next to the feature distance
// Patches that are judged: not the outermost ring, where a hand-held camera keeps showing new background
const INNER = Array.from({ length: P }, (_, p) => p).filter((p) => p % G > 0 && p % G < G - 1 && p >= G && p < P - G);
const AIM_MS = 3000, LEARN_MIN = 16, LEARN_MAX = 24, LEARN_MS = 8000;

const TXT = {
  ja: {
    other: "English", back: "検査デモ", lib: "準備しています", dl: (a, b) => `初回だけモデルを読み込みます（${a} / ${b} MB）`,
    cam: "カメラの使用を許可してください", aim: (s) => `いつもの状態を映してください（${s}）`, aimMsg: "目の前の机の上で大丈夫です。このあと自動で覚えます。",
    learn: "覚えています", learnMsg: "そのまま映していてください。",
    ok: "OK", okMsg: "いつもと同じです。何か置いたり、どけたりしてみてください。", ng: "NG", ngMsg: "赤いところが、いつもと違います",
    diff: "別の物が映っています", diffMsg: "これを検査したいときは「覚え直す」を押してください。",
    n: "NG の回数", again: "覚え直す", tip: "増えた物、なくなった物、傷や汚れを探します。スマホは何かに立てかけると安定します。同じ製品の良品がいくつかあれば、覚えている間に順に見せてください。明るさや向きが大きく変わると、変わっていなくても赤くなることがあります。映像は端末の外へ送られません。",
    perf: (ms) => `1回の判定 ${ms} ms`, noCam: "カメラを使えません", noCamMsg: "ブラウザの設定でカメラを許可してから、もう一度お試しください。", retry: "もう一度",
    ask: "判定が違ったら教えてください", good: "これは良品", bad: "これは不良", undo: "取り消す", taught: (g, b) => `教えた数：良品 ${g}・不良 ${b}`,
    tGood: "良品として覚えています", tBad: "不良として覚えています", tMsg: "そのまま映していてください。", full: "これ以上は覚えられません。「覚え直す」を押してください。",
    fail: "読み込めませんでした", failMsg: "通信環境を確認して、もう一度お試しください。",
  },
  en: {
    other: "日本語", back: "Inspection demo", lib: "Getting ready", dl: (a, b) => `Loading the model, first time only (${a} / ${b} MB)`,
    cam: "Please allow the camera", aim: (s) => `Show how it should look (${s})`, aimMsg: "The desk in front of you will do. It is remembered automatically.",
    learn: "Learning", learnMsg: "Keep it in view.",
    ok: "OK", okMsg: "As usual. Try adding something or taking something away.", ng: "NG", ngMsg: "Red areas are not as usual",
    diff: "This is something else", diffMsg: "To inspect this instead, press “Learn again”.",
    n: "NG count", again: "Learn again", tip: "It looks for things added, things missing, scratches and dirt. Lean the phone on something to keep it steady. To inspect products, show several good ones while it learns. A big change of light or angle can turn things red although nothing changed. The video never leaves your device.",
    perf: (ms) => `${ms} ms per check`, noCam: "Cannot use the camera", noCamMsg: "Allow the camera in your browser settings and try again.", retry: "Try again",
    ask: "Wrong result? Teach it", good: "This is good", bad: "This is defective", undo: "Undo", taught: (g, b) => `Taught: ${g} good, ${b} defective`,
    tGood: "Learning this as good", tBad: "Learning this as defective", tMsg: "Keep it in view.", full: "The memory is full. Press “Learn again”.",
    fail: "Could not load", failMsg: "Check your connection and try again.",
  },
};
const $ = (id) => document.getElementById(id);
const q = new URLSearchParams(location.search).get("lang");
let lang = TXT[q] ? q : (navigator.language || "en").startsWith("ja") ? "ja" : "en";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------- memory of good patches
export class Memory {
  constructor() { this.bank = new Float32Array(BANK_ALL * D); this.tint = new Float32Array(BANK_ALL * 2); this.n = 0; this.seen = []; this.limit = Infinity;
    this.views = []; this.lost = Infinity; // whole good frames, and the limit for things missing from them
    this.frames = []; this.pos = []; this.bad = []; this.odd = []; this.head = null; this.undo = []; }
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
  static score(d) { return INNER.map((p) => d[p]).sort((a, b) => b - a).slice(0, TOP).reduce((a, b) => a + b, 0) / TOP; }
  add(x, d, max, novel) {
    for (let p = 0; p < P && this.n < max; p++) {
      if (d[p] <= novel) continue;
      this.bank.set(x.f.subarray(p * D, (p + 1) * D), D * this.n);
      this.tint.set(x.c.subarray(2 * p, 2 * p + 2), 2 * this.n++);
    }
  }
  learn(x) {
    const d = this.distance(x);
    if (this.n) this.frames.push({ f: x.f, c: x.c, d }); // how new a good view still looks, before learning it
    this.add(x, d, BANK_MAX, NOVEL);
  }
  finish() {
    this.frames = this.frames.slice(this.frames.length >> 1); // the early ones are new for want of memory
    for (const fr of this.frames) fr.odd = Memory.worst(fr.f, fr.d, HARD_PATCHES);
    this.views = [...this.frames];
    // each view against views taken a little earlier or later, not its near copies
    const apart = this.views.map((x, i) => this.missing(x, this.views.filter((_, j) => Math.abs(i - j) > 2))?.score).filter((v) => v !== undefined);
    if (apart.length) this.lost = Math.max(LOST_FLOOR, LOST_MARGIN * apart.sort((a, b) => a - b)[apart.length >> 1]);
    this.fit();
  }
  /**
   * The other direction: is everything that belongs in the picture still there? For each patch of a similar
   * good view, the distance to the nearest patch now, wherever that is. Drawn where the thing used to be.
   */
  missing({ f, c }, views = this.views) {
    const near = views.map((v) => {
      let s = 0;
      for (const p of INNER) for (let j = p * D; j < (p + 1) * D; j++) s += f[j] * v.f[j];
      return [s, v];
    }).sort((a, b) => b[0] - a[0]).slice(0, VIEWS);
    let best = null;
    for (const [, v] of near) {
      const d = new Float32Array(P), dx = [], dy = [];
      for (const q of INNER) {
        let top = -9, at = 0;
        for (let p = 0; p < P; p++) {
          let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
          for (let j = 0, a = q * D, b = p * D; j < D; j += 4) {
            s0 += v.f[a + j] * f[b + j]; s1 += v.f[a + j + 1] * f[b + j + 1];
            s2 += v.f[a + j + 2] * f[b + j + 2]; s3 += v.f[a + j + 3] * f[b + j + 3];
          }
          const u = v.c[2 * q] - c[2 * p], w = v.c[2 * q + 1] - c[2 * p + 1], s = s0 + s1 + s2 + s3 - TINT * (u * u + w * w);
          if (s > top) { top = s; at = p; }
        }
        d[q] = 1 - top;
        dx.push((at % G) - (q % G)); dy.push(Math.floor(at / G) - Math.floor(q / G));
      }
      const score = Memory.score(d);
      if (!best || score < best.score) best = { score, d, dx, dy };
    }
    if (!best) return null;
    const mid = (a) => a.sort((x, y) => x - y)[a.length >> 1], X = mid(best.dx), Y = mid(best.dy), map = new Float32Array(P); // camera moved by X, Y
    for (const q of INNER) {
      const x = (q % G) + X, y = Math.floor(q / G) + Y;
      if (x >= 0 && x < G && y >= 0 && y < G) map[y * G + x] = best.d[q];
    }
    return { score: best.score, map };
  }
  /** what differs in either direction, both on the scale of `limit` */
  judge(x) {
    const raw = this.distance(x), d = this.boost(x.f, raw), m = this.missing(x), k = this.limit / this.lost;
    return m ? { raw, d: d.map((v, p) => Math.max(v, k * m.map[p])), score: Math.max(Memory.score(d), k * m.score) } : { raw, d, score: Memory.score(d) };
  }
  /** the k most suspicious patches of a frame */
  static worst(f, d, k) {
    return [...INNER].sort((a, b) => d[b] - d[a]).slice(0, k).map((p) => f.slice(p * D, (p + 1) * D));
  }
  /** Teach frames that a person judged. Append-only, so the last lesson can be taken back. */
  teach(kind, frames) {
    this.undo.push({ kind, n: this.n, views: [...this.views], pos: this.pos.length, bad: this.bad.length, odd: this.odd.length });
    for (const x of frames) {
      const d = this.distance(x);
      if (kind === "bad") { this.pos.push(...Memory.worst(x.f, d, BAD_PATCHES)); this.bad.push({ f: x.f, d }); }
      else { this.views.push(x); this.odd.push(...Memory.worst(x.f, d, HARD_PATCHES)); this.add(x, d, BANK_ALL, NOVEL_TAUGHT); }
    }
    if (this.views.length > VIEWS_MAX) this.views.splice(0, this.views.length - VIEWS_MAX);
    this.fit();
  }
  back() {
    const u = this.undo.pop();
    if (u) { this.n = u.n; this.views = u.views; this.pos.length = u.pos; this.bad.length = u.bad; this.odd.length = u.odd; this.fit(); }
  }
  /** head response of every patch, added to its distance */
  boost(f, d, head = this.head) {
    if (!head) return d;
    return d.map((v, p) => {
      let s = -head.b;
      for (let j = 0, o = p * D; j < D; j++) s += head.w[j] * f[o + j];
      return v + Math.max(0, s);
    });
  }
  /** Head and limit. Good frames are scored by a head that did not see them, or the limit comes out too low. */
  fit() {
    const mid = (a) => a.sort((x, y) => x - y)[a.length >> 1], fr = this.frames;
    const usual = mid(fr.map((x) => Memory.score(x.d)));
    this.head = null;
    let scores = fr.map((x) => Memory.score(x.d));
    if (this.pos.length) {
      const pos = moments(this.pos), odd = moments(this.odd), n = Math.min(FOLDS, fr.length);
      const part = Array.from({ length: n }, (_, k) => moments(fr.filter((_, i) => Math.floor((i * n) / fr.length) === k).flatMap((x) => x.odd)));
      const scale = 0.5 * HEAD_WEIGHT * usual;
      const heads = part.map((_, k) => ridge(pos, [odd, ...part.filter((_, i) => i !== k)], scale));
      this.head = ridge(pos, [odd, ...part], scale);
      if (n > 1) scores = fr.map((x, i) => Memory.score(this.boost(x.f, x.d, heads[Math.floor((i * n) / fr.length)])));
    }
    this.limit = Math.max(FLOOR, MARGIN * mid(scores));
    if (this.head) { // a taught defect may lower the limit, but never close to the usual good frame
      const taught = mid(this.bad.map((x) => Memory.score(this.boost(x.f, x.d))));
      this.limit = Math.max(1.15 * mid(scores), Math.min(this.limit, 0.85 * taught));
    }
  }
}

// ---------------------------------------------------------------- linear head, closed form
/** patches -> count, sum and (lower triangle of the) second moment */
function moments(rows) {
  const m = new Float64Array(D), S2 = new Float64Array(D * D);
  for (const r of rows) for (let i = 0; i < D; i++) {
    m[i] += r[i];
    for (let j = 0, o = i * D, v = r[i]; j <= i; j++) S2[o + j] += v * r[j];
  }
  return { n: rows.length, m, S2 };
}
/** Ridge regression, defect against good, both sides weighted equally: solves (cov + RIDGE) w = mean difference */
function ridge(pos, negs, scale) {
  const n = negs.reduce((a, x) => a + x.n, 0), A = new Float64Array(D * D), mean = new Float64Array(D), w = new Float64Array(D);
  for (let i = 0; i < D; i++) mean[i] = 0.5 * (pos.m[i] / pos.n + negs.reduce((a, x) => a + x.m[i], 0) / n);
  for (let i = 0; i < D; i++) {
    w[i] = pos.m[i] / pos.n - mean[i];
    for (let j = 0; j <= i; j++) {
      let v = 0;
      for (const x of negs) v += x.S2[i * D + j];
      A[i * D + j] = 0.5 * (pos.S2[i * D + j] / pos.n + v / n) - mean[i] * mean[j] + (i === j ? RIDGE : 0);
    }
  }
  for (let i = 0; i < D; i++) for (let j = 0; j <= i; j++) { // Cholesky, in place
    let v = A[i * D + j];
    for (let k = 0, a = i * D, b = j * D; k < j; k++) v -= A[a + k] * A[b + k];
    A[i * D + j] = i === j ? Math.sqrt(v) : v / A[j * D + j];
  }
  for (let i = 0; i < D; i++) { for (let k = 0; k < i; k++) w[i] -= A[i * D + k] * w[k]; w[i] /= A[i * D + i]; }
  for (let i = D - 1; i >= 0; i--) { for (let k = i + 1; k < D; k++) w[i] -= A[k * D + i] * w[k]; w[i] /= A[i * D + i]; }
  let b = 0;
  for (let i = 0; i < D; i++) { w[i] *= scale; b += w[i] * mean[i]; }
  return { w, b };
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
const S = { state: "load", mem: null, scores: [], ngs: 0, last: "", said: null, relearn: false, teach: null };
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
  $("ask").textContent = t.ask; $("good").textContent = t.good; $("bad").textContent = t.bad; $("undo").textContent = t.undo;
  $("n-label").textContent = t.n; $("tip").textContent = t.tip; $("retry").textContent = t.retry;
  if (S.said) say(...S.said);
  buttons();
}
function buttons(on = !$("again").disabled) {
  const u = S.mem?.undo ?? [], g = u.filter((x) => x.kind === "good").length;
  $("again").disabled = !on;
  $("good").disabled = $("bad").disabled = !on;
  $("undo").hidden = $("taught").hidden = !u.length;
  $("undo").disabled = !on;
  $("taught").textContent = TXT[lang].taught(g, u.length - g);
}
function paint(d) {
  const c = $("heat"), x = c.getContext("2d");
  c.width = c.height = 480;
  if (!d) return;
  // the most suspicious spot is always visible, also in the frame where the score just dips
  const small = document.createElement("canvas"), px = new ImageData(G, G), top = Memory.score(d);
  const from = Math.max(0.75 * Math.min(S.mem.limit, top), 0.6 * top); // relative to the peak: mild differences stay dark
  small.width = small.height = G;
  for (const i of INNER) px.data.set([255, 30, 20, 215 * Math.min(1, Math.max(0, (d[i] - from) / (0.9 * top - from)))], 4 * i);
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
function fail(k) { dead = true; say("load", k, `${k}Msg`); $("retry").hidden = false; buttons(false); }

async function learn() {
  const v = $("video");
  S.relearn = false; S.teach = null; S.mem = new Memory(); S.scores = []; S.last = "";
  buttons(false);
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
  buttons(true);
}

async function teach(first) {
  const kind = S.teach, big = kind === "good" ? "tGood" : "tBad", frames = [first]; // starts with the frame on screen when pressed
  buttons(false);
  if (kind === "undo") S.mem.back();
  else if (kind === "good" && S.mem.n >= BANK_ALL) { say("learn", "tGood", "full"); await sleep(2500); }
  else {
    for (let i = 1; i < TEACH && !dead; i++) { say("learn", big, "tMsg", i / TEACH); frames.push(await features($("video"))); await sleep(0); }
    say("learn", big, "tMsg", 1);
    await sleep(30); // let the screen update: fitting the head blocks for a moment
    S.mem.teach(kind, frames);
  }
  S.teach = null; S.scores = []; S.last = "";
  buttons(true);
}

function verdict(score, raw) {
  S.scores.push(score);
  if (S.scores.length > 3) S.scores.shift();
  const mid = [...S.scores].sort((a, b) => a - b)[S.scores.length >> 1], lim = S.mem.limit * (S.last === "ng" ? HOLD : 1);
  const share = raw.reduce((n, x) => n + (x > lim), 0) / P; // another object is far from the memory, whatever the head says
  return mid <= lim ? "ok" : share > 0.5 ? "other" : "ng";
}

async function loop() {
  const v = $("video");
  let ms = 0, x = null;
  while (!dead) {
    if (!S.mem || S.relearn) await learn();
    if (dead) break;
    if (S.teach && x) { await teach(x); continue; }
    if (document.hidden) { await sleep(300); continue; }
    const t0 = performance.now(), now = await features(v), { raw, d, score } = S.mem.judge(now);
    if (S.teach || S.relearn) continue; // pressed while this frame was computed: the lesson is the frame on screen then
    x = now;
    const k = verdict(score, raw);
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
$("again").onclick = () => { S.relearn = true; buttons(false); };
for (const k of ["good", "bad", "undo"]) $(k).onclick = () => { S.teach = k; buttons(false); };
$("retry").onclick = start;
$("lang").onclick = () => { lang = lang === "ja" ? "en" : "ja"; text(); };
window.fmhtLive = S;
text();
navigator.serviceWorker?.register("sw.js").catch(() => {});
start();
