// fmht live camera demo: hold a class button to teach, release to see live predictions.
// Frozen DINOv2-S (ONNX via transformers.js) -> 768-d feature per frame -> cached -> NCM head in JS.
import * as H from "./heads.js";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MODEL_ID = "onnx-community/dinov2-small-ONNX";
const DIM = 384;
const FIELDS = ["cls", "mean"];
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const PALETTE = ["#e0453a", "#2f7fe0", "#2fa84f", "#e0a21f", "#9b51e0", "#e05fa8", "#14a3a3", "#6b7280"];
const LANG = (() => {
  const q = new URLSearchParams(location.search).get("lang");
  const l = q || localStorage.getItem("fmht-lang") || navigator.language || "en";
  return l.startsWith("ja") ? "ja" : "en";
})();
const esc = (x) => String(x).replace(/[&<>"]/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[m]);
const tag = (c) => `<b class="ctag" style="--c:${c.color}">${esc(c.name)}</b>`;
const TXT = {
  en: {
    classes: ["✊ rock", "✋ paper", "✌️ scissors"],
    title: "Point your camera",
    intro: "It tells you what it sees, live, on your phone. No server, no GPU; nothing leaves your device.",
    start: "▶ Start camera", photos: "or use photos",
    hold: "Hold to teach", holding: "teaching…",
    addClass: "+ class", testPhoto: "Test a photo", reset: "Reset", export: "Export head",
    settings: "Settings & what is happening",
    step1: (c) => `<span class="n">1</span><span>Show the first thing (e.g. ✊ a fist) to the camera and <b>keep pressing</b> ${tag(c)}'s <b>“Hold to teach”</b> for 2–3 s.</span>`,
    step2: (c) => `<span class="n">2</span><span>Now show something different (e.g. ✋ an open hand) and <b>keep pressing</b> ${tag(c)}'s button for 2–3 s.</span>`,
    step3: `<span class="n">3</span><span>Done! The big label on the camera view shows what it sees, live. Switch between the things you taught.<br>When it is wrong, show that view and hold the <b>correct</b> button again. Teach scissors too for three choices.</span>`,
    tooShort: `<span class="n">!</span><span>Keep the button <b>pressed</b> for 2–3 seconds: it learns from every frame while you hold it.</span>`,
    rec: (c, n) => `Teaching “${esc(c.name)}” · ${n} frames`,
    needTwo: "Teach at least two classes first.",
    camErr: (e) => `Camera not available (${e}). You can still add photos with ＋🖼 and use “Test a photo”.`,
    loadingLib: "loading…", downloading: (a, b) => `downloading the model (${a} / ${b} MB, first time only)…`,
    ready: (e) => `ready · DINOv2-S · ${e}`, loadErr: "could not load the model: ",
    resConfirm: "Changing the resolution changes the features, so the cache is cleared. Continue?",
    photoPred: (n, p) => `photo · predicted “${n}” (${p}%)`, otherLang: "日本語", otherCode: "ja",
    none: "no samples yet", home: "Home", stepdemo: "Step-by-step demo",
    useFor: "Use for",
    templates: {
      inspect: { label: "Inspection (OK / NG)", classes: [["✅ OK", "ok"], ["❌ NG", "alert"], ["⬜ empty", "bg"]],
        ex: ["a good part", "a defective part (scratch, dirt, missing piece)", "the empty table / background"] },
      sort: { label: "Sorting", classes: [["📦 A"], ["📦 B"], ["📦 C"], ["⬜ empty", "bg"]],
        ex: ["an item of type A", "an item of type B", "an item of type C", "the empty background"] },
      presence: { label: "Presence", classes: [["🙂 present"], ["⬜ absent", "bg"]],
        ex: ["a person (or the thing) in place", "the empty spot"] },
      rps: { label: "Rock-paper-scissors", classes: [["✊ rock"], ["✋ paper"], ["✌️ scissors"]],
        ex: ["✊ a fist", "✋ an open hand", "✌️ two fingers"] },
      free: { label: "Custom", classes: [["class 1"], ["class 2"]], ex: ["the first thing", "something different"] },
    },
    stepN: (i, n, ex, c) => `<span class="n">${i}</span><span>Show <b>${esc(ex)}</b> to the camera and <b>keep pressing</b> ${tag(c)}'s “Hold to teach” for 2–3 s${n > 1 ? " (move the camera a little for variety)" : ""}.</span>`,
    stepMore: (ex, c) => `<span class="n">✓</span><span>Judging live. Next, show <b>${esc(ex)}</b> and hold ${tag(c)} (more accurate).</span>`,
    stepDone: `<span class="n">✓</span><span>Ready (saved on this device). When it is wrong, show that view and <b>hold the correct button</b>. “❓ unknown” = looks like none of the classes.</span>`,
    unknown: "❓ unknown", unknownSens: "“Unknown” detection",
    sens: ["off", "lenient", "normal", "strict"],
    alertTip: "alarm (sound + vibration) when this is detected",
    saved: (n) => `Restored your last session (${n} samples).`, save: "💾 Save / share", open: "📂 Open",
    opened: (n) => `Opened (${n} samples).`, badFile: "This file is not an fmht camera project.",
    tplConfirm: "Switching the template clears what you taught. Continue?",
    logTitle: "Log", logStart: "● Start logging", logStop: "■ Stop", logCsv: "⬇ CSV", logClear: "Clear",
    logHelp: "Counting is automatic: every time the judgement settles on a class (≥ 0.4 s; “unknown” ≥ 1.2 s) it is counted with a timestamp. Short wobbles are merged and background classes are not counted. Saved on this device.",
    logEmpty: "No events yet.", logClearConfirm: "Delete the log?", total: "total",
    install: "📲 Install as app", iosInstall: "iPhone: Safari → Share → “Add to Home Screen”. Works offline after the first load.",
    offlineReady: "Ready to work offline.",
    modeAuto: "🔍 Just look", modeTeach: "✋ Teach my own",
    autoHint: "Point the camera at something. It names it from 1,000 everyday categories (animals, food, household items, vehicles…) with no setup. To tell apart your own things (OK / NG parts, products), use “Teach my own”.",
    autoNote: "Frozen DINOv2-S + its official ImageNet-1k linear head (768 → 1000), the same “cached feature → head” format fmht trains. 224 px for accuracy.",
    teachHint0: "",
  },
  ja: {
    classes: ["✊ グー", "✋ パー", "✌️ チョキ"],
    title: "カメラを向けるだけ",
    intro: "映っているものをスマホの中でリアルタイムに判定します。サーバーも GPU も不要、画像は端末の外に出ません。",
    start: "▶ カメラを起動", photos: "写真で試す",
    hold: "押して教える", holding: "覚えてる…",
    addClass: "＋ クラス追加", testPhoto: "写真で判定", reset: "リセット", export: "ヘッドを書き出す",
    settings: "設定としくみ",
    step1: (c) => `<span class="n">1</span><span>1つ目のもの（例: ✊ グーの手）をカメラに映して、${tag(c)} の<b>「押して教える」を 2〜3 秒押しっぱなし</b>にしてください。</span>`,
    step2: (c) => `<span class="n">2</span><span>次は違うもの（例: ✋ パーの手）を映して、${tag(c)} のボタンを<b> 2〜3 秒押しっぱなし</b>にしてください。</span>`,
    step3: `<span class="n">3</span><span>完成！カメラ映像の上に、いま映っているものの判定が大きく出ます。グーとパーを切り替えて見せてみてください。<br>間違えたら、その状態を映したまま<b>正しい方のボタン</b>をもう一度長押し。チョキも教えると 3 択になります。</span>`,
    tooShort: `<span class="n">!</span><span>タップではなく、ボタンを <b>2〜3 秒押しっぱなし</b>にしてください。押している間の映像を全部覚えます。</span>`,
    rec: (c, n) => `「${esc(c.name)}」を覚えています… ${n} 枚`,
    needTwo: "先に 2 つ以上のクラスを教えてください。",
    camErr: (e) => `カメラが使えません（${e}）。＋🖼 で写真を追加して「写真で判定」を使うこともできます。`,
    loadingLib: "読み込み中…", downloading: (a, b) => `モデルをダウンロード中（${a} / ${b} MB、初回のみ）…`,
    ready: (e) => `準備完了 · DINOv2-S · ${e}`, loadErr: "モデルを読み込めませんでした: ",
    resConfirm: "解像度を変えると特徴が変わるので、教えた内容がリセットされます。よろしいですか？",
    photoPred: (n, p) => `写真 · 判定「${n}」(${p}%)`, otherLang: "English", otherCode: "en",
    none: "まだ未学習", home: "ホーム", stepdemo: "手順つきデモ",
    useFor: "用途",
    templates: {
      inspect: { label: "検品 (OK / NG)", classes: [["✅ OK", "ok"], ["❌ NG", "alert"], ["⬜ 何もない", "bg"]],
        ex: ["良品", "不良品（キズ・汚れ・欠け）", "何も置いていない台・背景"] },
      sort: { label: "仕分け", classes: [["📦 A"], ["📦 B"], ["📦 C"], ["⬜ 何もない", "bg"]],
        ex: ["品目 A", "品目 B", "品目 C", "何も置いていない背景"] },
      presence: { label: "在席チェック", classes: [["🙂 いる"], ["⬜ いない", "bg"]],
        ex: ["人（または物）がいる状態", "誰もいない状態"] },
      rps: { label: "じゃんけん", classes: [["✊ グー"], ["✋ パー"], ["✌️ チョキ"]],
        ex: ["✊ グーの手", "✋ パーの手", "✌️ チョキの手"] },
      free: { label: "自由", classes: [["クラス 1"], ["クラス 2"]], ex: ["1つ目のもの", "違うもの"] },
    },
    stepN: (i, n, ex, c) => `<span class="n">${i}</span><span><b>${esc(ex)}</b>をカメラに映して、${tag(c)} の「押して教える」を<b> 2〜3 秒押しっぱなし</b>${n > 1 ? "（少しずつ角度を変えるとより正確）" : ""}。</span>`,
    stepMore: (ex, c) => `<span class="n">✓</span><span>判定中。次は<b>${esc(ex)}</b>を映して ${tag(c)} を長押し（より正確に）。</span>`,
    stepDone: `<span class="n">✓</span><span>準備完了（自動保存済み）。間違えたら、その状態を映したまま<b>正しいボタンを長押し</b>で追加学習。どれにも似ていないと「❓ 不明」。</span>`,
    unknown: "❓ 不明", unknownSens: "「不明」判定",
    sens: ["オフ", "ゆるめ", "ふつう", "きびしめ"],
    alertTip: "これを検出したら音と振動で知らせる",
    saved: (n) => `前回の続きを読み込みました（${n} 枚）。`, save: "💾 保存・共有", open: "📂 開く",
    opened: (n) => `読み込みました（${n} 枚）。`, badFile: "fmht カメラのプロジェクトファイルではありません。",
    tplConfirm: "用途を切り替えると、教えた内容がリセットされます。よろしいですか？",
    logTitle: "記録", logStart: "● 記録開始", logStop: "■ 記録停止", logCsv: "⬇ CSV", logClear: "消去",
    logHelp: "自動で数えています。判定があるクラスに 0.4 秒以上（「不明」は 1.2 秒以上）落ち着くたびに、時刻つきで 1 件数えます。一瞬の揺れはまとめ、背景クラスは数えません。記録はこの端末に保存されます。",
    logEmpty: "まだ記録はありません。", logClearConfirm: "記録を消去しますか？", total: "合計",
    install: "📲 アプリとして追加", iosInstall: "iPhone: Safari の共有ボタン → 「ホーム画面に追加」。一度開けば電波がなくても動きます。",
    offlineReady: "オフラインでも使える準備ができました。",
    modeAuto: "🔍 そのまま判定", modeTeach: "✋ 自分で教える",
    autoHint: "カメラを向けるだけ。動物・食べ物・日用品・乗り物など 1000 種類から、何が映っているかを判定します（操作も学習も不要）。自分の部品や製品（OK / NG など）を見分けたいときは「自分で教える」へ。",
    autoNote: "凍結した DINOv2-S と、その公式 ImageNet-1k 線形ヘッド（768 → 1000）。fmht が学習するのと同じ「キャッシュ特徴 → ヘッド」の形式です。精度のため 224 px で動かします。",
    teachHint0: "",
  },
};
const t = (k, ...a) => { const v = TXT[LANG][k]; return typeof v === "function" ? v(...a) : v; };
const SENS_DELTA = [null, 0.12, 0.07, 0.03]; // margin below the 10th percentile of a class's own similarities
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
    status(t("loadingLib"), 0.02);
    S.T = S.T || (await import(TRANSFORMERS_URL));
    const files = new Map();
    const progress_callback = (p) => {
      if (p.status === "progress" && p.total) {
        files.set(p.file, [p.loaded, p.total]);
        let a = 0, b = 0;
        for (const [l, t] of files.values()) { a += l; b += t; }
        status(t("downloading", (a / 1e6).toFixed(1), (b / 1e6).toFixed(0)), a / b);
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
    status(t("ready", engine === "webgpu" ? "WebGPU fp16" : "WebAssembly int8"), 1, true);
  })();
  try { await S.loading; } finally { S.loading = null; }
}

const AUTO_SIZE = 224;
const curSize = () => (S.mode === "auto" ? AUTO_SIZE : S.size);
async function embedPixels(pixels, B) {
  const n = Math.round(Math.sqrt(pixels.length / (3 * B)));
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
  const n = curSize(), resize = Math.round((n * 256) / 224);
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
  // "unknown": cosine similarity of the raw feature to the predicted class's prototype,
  // compared with the 10th percentile of that class's own samples
  const protos = used.map(([c]) => unit(meanOf(c.feats)));
  const q10 = used.map(([c], k) => {
    const sims = c.feats.map((f) => dot(unit(f), protos[k])).sort((a, b) => a - b);
    return sims[Math.floor(0.1 * (sims.length - 1))];
  });
  S.head = { W, b, st, protos, q10, idx: used.map(([, i]) => i), n: X.length };
  S.dirty = false;
}

function meanOf(F) { const m = new Float64Array(F[0].length); F.forEach((f) => f.forEach((v, j) => (m[j] += v / F.length))); return m; }
function unit(v) { let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1; return Float64Array.from(v, (x) => x / n); }
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }

function predict(f) {
  if (S.dirty) fitHead();
  if (!S.head) return null;
  const [z] = H.standardize([f], S.head.st);
  const p = H.softmax(H.linearPredict(S.head.W, S.head.b, z));
  const full = new Float64Array(S.classes.length);
  S.head.idx.forEach((ci, k) => (full[ci] = p[k]));
  const k = p.indexOf(Math.max(...p));
  const delta = SENS_DELTA[S.sens];
  full.unknown = delta != null && dot(unit(f), S.head.protos[k]) < S.head.q10[k] - delta;
  return full;
}

// ------------------------------------------------------------------ ready-made head: ImageNet-1k
let NET = null;
async function loadImagenet() {
  if (NET) return NET;
  const base = new URL("./play/", import.meta.url);
  const [meta, buf] = await Promise.all([
    fetch(new URL("imagenet_head.json", base)).then((r) => r.json()),
    fetch(new URL("imagenet_head_int8.bin", base)).then((r) => r.arrayBuffer()),
  ]);
  NET = { ...meta, q: new Int8Array(buf) };
  return NET;
}
function imagenetProbs(f) {
  const { q, scale, bias, in_dim: D } = NET, C = bias.length, out = new Float64Array(C);
  for (let c = 0; c < C; c++) {
    let s = 0; const o = c * D;
    for (let j = 0; j < D; j++) s += q[o + j] * f[j];
    out[c] = s * scale[c] + bias[c];
  }
  return H.softmax(Array.from(out));
}
const labelOf = (i) => { const [en, ja] = NET.labels[i]; return LANG === "ja" && ja ? { main: ja, sub: en } : { main: en, sub: "" }; };
let autoSmooth = null;
function showAuto(p) {
  autoSmooth = autoSmooth ? autoSmooth.map((v, i) => 0.6 * v + 0.4 * p[i]) : Array.from(p);
  const top = autoSmooth.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
  const [p0, i0] = top[0], L = labelOf(i0);
  const pred = $("pred");
  pred.hidden = false;
  pred.classList.toggle("unknown", p0 < 0.25);
  pred.style.setProperty("--c", p0 < 0.25 ? "#555b66" : "#2f6df6");
  $("pred-label").innerHTML = `${esc(L.main)}${L.sub ? `<small>${esc(L.sub)}</small>` : ""}`;
  $("pred-conf").textContent = `${(100 * p0).toFixed(0)}%`;
  $("top5").innerHTML = top.map(([v, i]) => { const l = labelOf(i); return `<li><span class="nm">${esc(l.main)}${l.sub ? ` <small>${esc(l.sub)}</small>` : ""}</span>
    <span class="bar"><i style="width:${(100 * v).toFixed(1)}%"></i></span><b>${(100 * v).toFixed(0)}%</b></li>`; }).join("");
}

function setMode(mode) {
  S.mode = mode;
  localStorage.setItem("fmht-cam-mode", mode);
  document.querySelectorAll("#modes button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  $("auto-ui").hidden = mode !== "auto";
  $("teach-ui").hidden = mode !== "teach";
  document.body.classList.toggle("mode-auto", mode === "auto");
  autoSmooth = null; smooth = null; S.msEma = null;
  $("pred").hidden = true; alarm(-1);
  if (mode === "auto") loadImagenet().catch((e) => console.error(e));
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
    const rec = S.recording, mode = S.mode;
    if (mode === "auto" && !NET) { await loadImagenet().catch(() => sleep(500)); continue; }
    const { f, thumb } = await featureOf(v, v.videoWidth, v.videoHeight);
    if (mode !== S.mode) continue; // switched while the frame was in flight
    if (mode === "auto") showAuto(imagenetProbs(f));
    else if (rec >= 0 && S.recording === rec && S.classes[rec]) addSample(rec, f, thumb);
    else { showPrediction(predict(f)); logTick(); }
    $("perf").textContent = `backbone ${S.msEma.toFixed(0)} ms · ${(1000 / Math.max(S.msEma, 1)).toFixed(1)} fps · ${curSize()}px`;
    await new Promise((r) => requestAnimationFrame(r));
  }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function showRec() {
  const r = $("rec"), c = S.classes[S.recording];
  r.hidden = !c;
  if (c) { r.style.setProperty("--c", c.color); r.textContent = t("rec", c, c.feats.length - S.holdN0); }
}
function flashTooShort() {
  S.tooShort = true;
  $("hint").innerHTML = t("tooShort"); $("hint").dataset.step = "warn";
  clearTimeout(S.tooShortTimer);
  S.tooShortTimer = setTimeout(() => { S.tooShort = false; updateMeta(); }, 3500);
}

function addSample(ci, f, thumb) {
  const c = S.classes[ci];
  if (c.feats.length >= MAX_PER_CLASS) { c.feats.shift(); c.thumbs.shift(); }
  c.feats.push(f); c.thumbs.push(thumb);
  S.dirty = true;
  renderClass(ci);
  updateMeta();
  if (S.recording === ci) showRec();
  save();
}

// ------------------------------------------------------------------ UI
function status(msg, frac, done) {
  $("load-status").textContent = msg;
  $("load-meter").style.width = `${Math.round(100 * Math.min(1, frac))}%`;
  $("viewport").classList.toggle("ready", !!done);
}

function addClass(name, flag = "", ex = "") {
  const i = S.classes.length;
  S.classes.push({ name: name || `${LANG === "ja" ? "クラス" : "class"} ${i + 1}`, color: flag === "bg" ? "#6b7280" : flag === "ok" ? "#2fa84f" : flag === "alert" ? "#e0453a" : PALETTE[i % PALETTE.length],
    alert: flag === "alert", bg: flag === "bg", ex, feats: [], thumbs: [] });
  renderClasses();
  save();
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
        <button class="mini bell${c.alert ? " on" : ""}" title="${esc(t("alertTip"))}">🔔</button>
        <button class="mini del" title="remove class">✕</button>
      </div>
      <div class="prob"><div></div><span></span></div>
      <div class="trow"><div class="thumbs"></div>
        <label class="mini" title="add photos from your gallery">＋🖼<input type="file" accept="image/*" multiple hidden></label></div>
      <button class="hold"><span class="lbl">${t("hold")}</span><span class="count"></span></button>`;
    const inp = el.querySelector("input");
    inp.oninput = () => { c.name = inp.value; updateMeta(); save(); };
    el.querySelector("button.del").onclick = () => {
      S.classes.splice(ci, 1); S.dirty = true; S.recording = -1; renderClasses(); updateMeta(); save();
    };
    el.querySelector("button.bell").onclick = (e) => { c.alert = !c.alert; e.currentTarget.classList.toggle("on", c.alert); save(); };
    el.querySelector("input[type=file]").onchange = (e) => addPhotos(ci, e.target.files);
    const hold = el.querySelector(".hold");
    const on = (e) => {
      e.preventDefault();
      if (!S.stream) { startCamera().catch(camError); return; }
      S.recording = ci; S.holdStart = performance.now(); S.holdN0 = c.feats.length;
      hold.classList.add("on"); hold.querySelector(".lbl").textContent = t("holding"); hold.setPointerCapture?.(e.pointerId);
      showRec();
    };
    const off = () => {
      if (!hold.classList.contains("on")) return;
      hold.classList.remove("on"); hold.querySelector(".lbl").textContent = t("hold");
      if (S.recording === ci) S.recording = -1;
      showRec();
      if (performance.now() - S.holdStart < 700 && c.feats.length - S.holdN0 < 5) flashTooShort();
    };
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
  el.querySelector(".count").textContent = c.feats.length ? (LANG === "ja" ? `${c.feats.length} 枚` : `${c.feats.length} frames`) : "";
  const th = el.querySelector(".thumbs");
  const last = c.thumbs.slice(-12);
  th.innerHTML = last.length ? last.map((t) => `<img src="${t}" alt="">`).join("") : `<span class="empty">${t("none")}</span>`;
}

let smooth = null;
function showPrediction(p) {
  const pred = $("pred");
  if (!p) { pred.hidden = true; smooth = null; setProbs(null); alarm(-1); return; }
  smooth = smooth && smooth.length === p.length ? smooth.map((s, i) => 0.5 * s + 0.5 * p[i]) : Array.from(p);
  S.unkEma = 0.5 * (S.unkEma || 0) + 0.5 * (p.unknown ? 1 : 0);
  const k = smooth.indexOf(Math.max(...smooth));
  const unknown = S.unkEma > 0.5;
  pred.hidden = false;
  pred.classList.toggle("unknown", unknown);
  pred.style.setProperty("--c", unknown ? "#555b66" : S.classes[k].color);
  $("pred-label").textContent = unknown ? t("unknown") : S.classes[k].name;
  $("pred-conf").textContent = unknown ? "" : `${(100 * smooth[k]).toFixed(0)}%`;
  setProbs(smooth);
  alarm(!unknown && smooth[k] > 0.7 && S.classes[k].alert ? k : -1);
  S.lastKey = unknown || smooth[k] < 0.6 ? "?" : k;
  S.lastConf = unknown ? 0 : smooth[k];
}

// sound + vibration when an alarm class becomes the stable prediction
let audio = null;
function alarm(k) {
  const vp = $("viewport");
  vp.classList.toggle("alarm", k >= 0);
  if (k < 0 || S.alarmed === k) { if (k < 0) S.alarmed = -1; return; }
  S.alarmed = k;
  navigator.vibrate?.([180, 80, 180]);
  try {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const o = audio.createOscillator(), g = audio.createGain();
    o.type = "square"; o.frequency.value = 880; g.gain.value = 0.08;
    o.connect(g).connect(audio.destination); o.start(); o.stop(audio.currentTime + 0.25);
  } catch {}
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
  if (!S.tooShort) {
    const ei = S.classes.findIndex((c) => !c.feats.length);
    const empty = S.classes[ei];
    const ex = (c, i) => c.ex || (LANG === "ja" ? `「${c.name}」にあたるもの` : `what “${c.name}” means`);
    let html, step;
    if (!empty) { html = t("stepDone"); step = "done"; }
    else if (used >= 2) { html = t("stepMore", ex(empty, ei), empty); step = "more"; }
    else { html = t("stepN", ei + 1, used, ex(empty, ei), empty); step = "teach"; }
    $("hint").innerHTML = html;
    $("hint").dataset.step = step;
    [...$("classes").children].forEach((el, i) => el.classList.toggle("next", !!empty && i === ei));
  }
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
  if (S.mode === "auto") {
    await loadImagenet();
    S.running = false; stopStream();
    const { f } = await featureOf(im, im.naturalWidth, im.naturalHeight);
    autoSmooth = null; showAuto(imagenetProbs(f));
    const vp = $("viewport"); vp.style.backgroundImage = `url(${im.src})`; vp.classList.add("photo"); $("start").hidden = true;
    $("perf").textContent = "photo";
    return;
  }
  const { f } = await featureOf(im, im.naturalWidth, im.naturalHeight);
  const p = predict(f);
  if (!p) { alert(t("needTwo")); return; }
  smooth = null;
  showPrediction(p);
  const k = p.indexOf(Math.max(...p));
  const vp = $("viewport");
  vp.style.backgroundImage = `url(${im.src})`;
  vp.classList.add("photo");
  $("start").hidden = true;
  $("perf").textContent = p.unknown ? t("photoPred", t("unknown"), "–") : t("photoPred", S.classes[k].name, (100 * p[k]).toFixed(0));
}

function camError(e) {
  $("load-status").textContent = t("camErr", e.name || e.message);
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

// ------------------------------------------------------------------ event log
// An event = the judgement settles on a class for >= 0.4 s. Background classes end events but are not counted.
const LOG = { on: true, events: [], seg: null, cand: null };
const MIN_MS = 400, UNKNOWN_MS = 1200, MERGE_MS = 1500;
function keyName(key) { return key === "?" ? t("unknown") : S.classes[key]?.name ?? "?"; }
function logTick() {
  if (!LOG.on || !S.head) return;
  const now = Date.now(), key = S.lastKey;
  if (LOG.seg && LOG.seg.key === key) { LOG.seg.end = now; LOG.seg.n++; LOG.seg.conf += S.lastConf; if (LOG.seg.ev) updateEvent(LOG.seg); LOG.cand = null; return; }
  if (!LOG.cand || LOG.cand.key !== key) { LOG.cand = { key, since: now }; return; }
  if (now - LOG.cand.since < (key === "?" ? UNKNOWN_MS : MIN_MS)) return;
  // a new settled segment
  LOG.seg = { key, start: LOG.cand.since, end: now, n: 1, conf: S.lastConf, ev: null };
  LOG.cand = null;
  const c = key === "?" ? null : S.classes[key];
  if (c && c.bg) return;
  // the same label coming back after a short wobble continues the previous event instead of counting twice
  const last = LOG.events[LOG.events.length - 1];
  if (last && last.label === keyName(key) && LOG.seg.start - last.end < MERGE_MS) { LOG.seg.ev = last; LOG.seg.n = 0; LOG.seg.conf = 0; return; }
  const ev = { start: LOG.seg.start, end: now, label: keyName(key), color: c ? c.color : "#555b66", alert: !!(c && c.alert), conf: S.lastConf,
    thumb: !c || c.alert ? thumbOf() : null };
  LOG.events.push(ev);
  LOG.seg.ev = ev;
  renderLog(); saveLog();
}
function updateEvent(seg) { seg.ev.end = seg.end; if (seg.n) seg.ev.conf = Math.max(seg.ev.conf, seg.conf / seg.n); saveLogSoon(); }
let logTimer = null;
function saveLogSoon() { clearTimeout(logTimer); logTimer = setTimeout(saveLog, 2000); }
function saveLog() { idbPut("log", { on: LOG.on, events: LOG.events }).catch(() => {}); }
const hhmmss = (ms) => new Date(ms).toLocaleTimeString(LANG === "ja" ? "ja-JP" : "en-GB", { hour12: false });
function renderLog() {
  $("viewport").classList.toggle("logging", LOG.on);
  const counts = new Map();
  LOG.events.forEach((e) => { const c = counts.get(e.label) || { n: 0, color: e.color }; c.n++; counts.set(e.label, c); });
  const chips = [...counts].map(([l, c]) => `<span class="cnt" style="--c:${c.color}">${esc(l)} <b>${c.n}</b></span>`).join("");
  $("log-counts").innerHTML = chips ? `${chips}<span class="cnt total">${t("total")} <b>${LOG.events.length}</b></span>` : `<span class="muted">${t("logEmpty")}</span>`;
  $("live-counts").innerHTML = LOG.events.length ? `<span class="dot">●</span>` + [...counts].map(([l, c]) => `<span style="--c:${c.color}">${esc(l)} ${c.n}</span>`).join("") : "";
  $("log-list").innerHTML = LOG.events.slice(-8).reverse().map((e) => `<li style="--c:${e.color}">
    <time>${hhmmss(e.start)}</time><b>${esc(e.label)}</b><span>${((e.end - e.start) / 1000).toFixed(1)} s</span>
    ${e.thumb ? `<img src="${e.thumb}" alt="">` : ""}</li>`).join("");
}
function toCsv() {
  const iso = (ms) => new Date(ms).toISOString();
  const rows = [["start", "end", "duration_s", "label", "confidence", "alert"]];
  LOG.events.forEach((e) => rows.push([iso(e.start), iso(e.end), ((e.end - e.start) / 1000).toFixed(2), e.label, e.conf.toFixed(3), e.alert ? 1 : 0]));
  return "\uFEFF" + rows.map((r) => r.map((v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v)).join(",")).join("\r\n") + "\r\n";
}
async function shareOrDownload(file) {
  if (navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file], title: file.name }); return; } catch (e) { if (e.name === "AbortError") return; }
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(file); a.download = file.name; a.click();
}
function exportCsv() {
  const d = new Date(), pad = (x) => String(x).padStart(2, "0");
  const name = `fmht-log-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}.csv`;
  return shareOrDownload(new File([toCsv()], name, { type: "text/csv" }));
}

// ------------------------------------------------------------------ persistence (IndexedDB) and project files
const DB = "fmht-cam", KEY = "project";
function idb() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore("kv");
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  });
}
async function idbGet(k) { const d = await idb(); return new Promise((res) => { const q = d.transaction("kv").objectStore("kv").get(k); q.onsuccess = () => res(q.result); q.onerror = () => res(null); }); }
async function idbPut(k, v) { const d = await idb(); return new Promise((res) => { const tx = d.transaction("kv", "readwrite"); tx.objectStore("kv").put(v, k); tx.oncomplete = res; tx.onerror = res; }); }

function snapshot() {
  return { app: "fmht-cam", version: 1, template: S.template, size: S.size, engine: S.engine || $("engine").value, sens: S.sens,
    classes: S.classes.map(({ name, color, alert, bg, ex, feats, thumbs }) => ({ name, color, alert, bg, ex, feats, thumbs })) };
}
function restore(snap) {
  if (!snap || snap.app !== "fmht-cam") return false;
  S.template = snap.template || "free";
  S.sens = snap.sens ?? 2;
  if (snap.size && snap.size !== S.size) { S.size = snap.size; $("res").value = String(S.size); }
  S.classes = snap.classes.map((c) => ({ ...c, feats: c.feats.map((f) => (f instanceof Float32Array ? f : Float32Array.from(f))), thumbs: c.thumbs || [] }));
  S.dirty = true;
  renderTemplates(); renderClasses(); renderSens();
  return true;
}
let saveTimer = null;
function save() {
  if (S.restoring) return;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => idbPut(KEY, snapshot()).catch(() => {}), 600);
}

function b64(f32) { const u = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength); let s = ""; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000)); return btoa(s); }
function unb64(s) { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); }

async function saveFile() {
  const snap = snapshot();
  snap.classes = snap.classes.map((c) => ({ ...c, feats: c.feats.map(b64) }));
  const name = `fmht-camera-${new Date().toISOString().slice(0, 10)}.json`;
  return shareOrDownload(new File([JSON.stringify(snap)], name, { type: "application/json" }));
}
async function openFile(file) {
  try {
    const snap = JSON.parse(await file.text());
    snap.classes = snap.classes.map((c) => ({ ...c, feats: c.feats.map(unb64) }));
    if (!restore(snap)) throw new Error();
    save();
    toast(t("opened", S.classes.reduce((a, c) => a + c.feats.length, 0)));
  } catch { alert(t("badFile")); }
}
function toast(msg) {
  const el = $("toast"); el.textContent = msg; el.hidden = false;
  clearTimeout(S.toastTimer); S.toastTimer = setTimeout(() => (el.hidden = true), 3500);
}

// ------------------------------------------------------------------ templates and sensitivity
function applyTemplate(id) {
  S.template = id;
  const tp = t("templates")[id];
  S.classes = [];
  S.restoring = true;
  tp.classes.forEach(([name, flag], i) => addClass(name, flag, tp.ex[i]));
  S.restoring = false;
  S.dirty = true; showPrediction(null);
  renderTemplates(); save();
}
function renderTemplates() {
  const box = $("templates");
  box.innerHTML = `<span class="lbl">${t("useFor")}</span>`;
  Object.entries(t("templates")).forEach(([id, tp]) => {
    const b = document.createElement("button");
    b.className = "chip" + (S.template === id ? " on" : "");
    b.textContent = tp.label;
    b.onclick = () => {
      if (S.template === id) return;
      if (S.classes.some((c) => c.feats.length) && !confirm(t("tplConfirm"))) return;
      applyTemplate(id);
    };
    box.appendChild(b);
  });
}
function renderSens() {
  const sel = $("sens");
  sel.innerHTML = t("sens").map((l, i) => `<option value="${i}"${i === S.sens ? " selected" : ""}>${l}</option>`).join("");
}

// ------------------------------------------------------------------ wiring
$("start-btn").onclick = () => startCamera().catch(camError);
$("photo-only-input").onchange = (e) => { $("start").hidden = true; addPhotos(0, e.target.files); };
$("flip").onclick = () => { S.facing = S.facing === "user" ? "environment" : "user"; startCamera().catch(camError); };
$("add-class").onclick = () => addClass();
$("reset").onclick = () => { S.classes.forEach((c) => { c.feats = []; c.thumbs = []; }); S.dirty = true; renderClasses(); showPrediction(null); save(); };
$("save").onclick = saveFile;
$("open-file").onchange = (e) => e.target.files[0] && openFile(e.target.files[0]);
$("sens").onchange = () => { S.sens = +$("sens").value; save(); };
$("log-csv").onclick = exportCsv;
$("log-clear").onclick = () => { if (LOG.events.length && !confirm(t("logClearConfirm"))) return; LOG.events = []; LOG.seg = null; renderLog(); saveLog(); };

// ------------------------------------------------------------------ installable, offline (PWA)
if ("serviceWorker" in navigator && location.protocol !== "file:") {
  navigator.serviceWorker.register("sw.js").catch((e) => console.warn("service worker", e));
}
let installEvt = null;
window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); installEvt = e; $("install").hidden = false; });
$("install").onclick = async () => { if (!installEvt) return; installEvt.prompt(); await installEvt.userChoice; installEvt = null; $("install").hidden = true; };
$("ios-install").textContent = t("iosInstall");
if (/iPhone|iPad|iPod/.test(navigator.userAgent) && !navigator.standalone) $("ios-install").hidden = false;
$("export").onclick = exportHead;
$("test-photo").onchange = (e) => e.target.files[0] && testPhoto(e.target.files[0]);
$("test-photo-auto").onchange = (e) => e.target.files[0] && testPhoto(e.target.files[0]);
$("res").onchange = () => {
  const has = S.classes.some((c) => c.feats.length);
  if (has && !confirm(t("resConfirm"))) {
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

document.documentElement.lang = LANG;
document.querySelectorAll("[data-t]").forEach((el) => (el.innerHTML = t(el.dataset.t)));
const lb = $("lang");
lb.textContent = t("otherLang");
lb.onclick = (e) => { e.preventDefault(); localStorage.setItem("fmht-lang", t("otherCode")); location.search = ""; location.reload(); };
$("unknown-lbl").textContent = t("unknownSens");
document.querySelectorAll("#modes button").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
setMode(new URLSearchParams(location.search).get("mode") || localStorage.getItem("fmht-cam-mode") || "auto");
S.sens = 2;
renderSens();
(async () => {
  let snap = null;
  try { snap = await idbGet(KEY); } catch {}
  const n = snap?.classes?.reduce((a, c) => a + c.feats.length, 0) || 0;
  if (n && restore(snap)) toast(t("saved", n));
  else applyTemplate(new URLSearchParams(location.search).get("t") || "inspect");
  try { const lg = await idbGet("log"); if (lg) LOG.events = lg.events || []; } catch {}
  renderLog();
  loadBackbone().catch((e) => status(t("loadErr") + e.message, 0));
  // open the camera straight away; if the browser needs a tap first, the start button stays
  startCamera().catch(() => {});
})();

// hooks for automated tests
window.fmhtCam = { S, setMode, imagenetProbs, loadImagenet, LOG, toCsv, featureOf, addSample, predict, exportHead, loadBackbone, applyTemplate, snapshot, openFile, idbGet };
