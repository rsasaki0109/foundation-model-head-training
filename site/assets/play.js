// Instant playground: nothing to download but ~0.6 MB of cached features and thumbnails.
// 1) Train heads on pre-extracted DINOv2-S features of 500 CIFAR-10 images, in milliseconds.
// 2) Watch recorded closed-loop rollouts of a language-conditioned robot policy (MuJoCo).
import { stats, standardize, fitRidge, fitNCM, fitLogreg, linearPredict } from "./heads.js";

const $ = (id) => document.getElementById(id);
const BASE = new URL("./play/", import.meta.url);

// ---------------------------------------------------------------- image playground
const img = { meta: null, X: null, Z: null, k: 5, head: "ridge", seed: 1, classes: null, sel: null };

function rng(seed) { // mulberry32
  return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

async function loadImages() {
  const [meta, buf] = await Promise.all([
    fetch(new URL("cifar.json", BASE)).then((r) => r.json()),
    fetch(new URL("cifar_feats.bin", BASE)).then((r) => r.arrayBuffer()),
  ]);
  const q = new Int8Array(buf), D = meta.dim;
  img.meta = meta;
  img.X = Array.from({ length: meta.n }, (_, i) => Float32Array.from({ length: D }, (_, j) => q[i * D + j] * meta.scale[j]));
  // standardise with statistics of all 500 feature vectors (no labels involved)
  img.Z = standardize(img.X, stats(img.X, D));
  img.norm = img.Z.map((z) => { const n = Math.hypot(...z); return z.map((v) => v / n); });
  img.classes = new Set(meta.classes.map((_, c) => c));
  buildGrid();
  buildClassChips();
  train();
}

function buildClassChips() {
  const box = $("pg-classes");
  box.innerHTML = "";
  img.meta.classes.forEach((name, c) => {
    const b = document.createElement("button");
    b.className = "chip on";
    b.textContent = name;
    b.onclick = () => {
      if (img.classes.has(c) && img.classes.size > 2) img.classes.delete(c); else img.classes.add(c);
      b.classList.toggle("on", img.classes.has(c));
      train();
    };
    box.appendChild(b);
  });
}

function buildGrid() {
  const g = $("pg-grid"), m = img.meta, s = m.sprite;
  g.innerHTML = "";
  const url = new URL("cifar_sprite.jpg", BASE).href;
  img.cells = m.labels.map((y, i) => {
    const d = document.createElement("div");
    d.className = "cell";
    const px = (i % s.cols) * s.size, py = Math.floor(i / s.cols) * s.size;
    d.style.backgroundImage = `url(${url})`;
    d.style.backgroundPosition = `-${px * 1.25}px -${py * 1.25}px`;
    d.style.backgroundSize = `${s.cols * s.size * 1.25}px auto`;
    d.onclick = () => showNeighbours(i);
    g.appendChild(d);
    return d;
  });
}

function knnPredict(trainIdx, ytr, C, i, k = 5) {
  const z = img.norm[i];
  const sims = trainIdx.map((t) => { const u = img.norm[t]; let s = 0; for (let j = 0; j < z.length; j++) s += z[j] * u[j]; return s; });
  const order = sims.map((_, j) => j).sort((a, b) => sims[b] - sims[a]).slice(0, Math.min(k, trainIdx.length));
  const votes = new Float64Array(C);
  order.forEach((j) => (votes[ytr[j]] += sims[j]));
  return votes.indexOf(Math.max(...votes));
}

function pickLabelled(k, seed) {
  const r = rng(seed), m = img.meta, byClass = {};
  m.labels.forEach((y, i) => { if (img.classes.has(y)) (byClass[y] ||= []).push(i); });
  const picked = [];
  for (const idx of Object.values(byClass)) {
    const a = idx.slice();
    for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    picked.push(...a.slice(0, k));
  }
  return picked;
}

function fitAndScore(k, head, seed, paint) {
  const m = img.meta, C = m.classes.length;
  const tr = pickLabelled(k, seed), trSet = new Set(tr);
  const ytr = tr.map((i) => m.labels[i]);
  const test = m.labels.map((_, i) => i).filter((i) => img.classes.has(m.labels[i]) && !trSet.has(i));
  const t0 = performance.now();
  let predict;
  if (head === "knn") {
    predict = (i) => knnPredict(tr, ytr, C, i);
  } else {
    const Z = tr.map((i) => img.Z[i]);
    const fit = head === "ncm" ? fitNCM(Z, ytr, C)
      : head === "ridge" ? fitRidge(Z, ytr, C, [], [], [100])
        : fitLogreg(Z, ytr, C, [], [], { iters: 60, lr: 0.05, wds: [1e-2] });
    const allowed = [...img.classes];
    predict = (i) => { const l = linearPredict(fit.W, fit.b, img.Z[i]); return allowed.reduce((a, c) => (l[c] > l[a] ? c : a), allowed[0]); };
  }
  const fitMs = performance.now() - t0;
  let ok = 0;
  const pred = new Map();
  for (const i of test) { const p = predict(i); pred.set(i, p); if (p === m.labels[i]) ok++; }
  if (paint) {
    img.cells.forEach((d, i) => {
      const y = m.labels[i];
      d.className = "cell" + (!img.classes.has(y) ? " off" : trSet.has(i) ? " lab" : pred.get(i) === y ? " ok" : " bad");
      d.title = !img.classes.has(y) ? `${m.classes[y]} (class switched off)` : trSet.has(i) ? `${m.classes[y]} · labelled example`
        : `${m.classes[y]} · predicted: ${m.classes[pred.get(i)]}`;
    });
  }
  return { acc: ok / Math.max(1, test.length), fitMs, nTrain: tr.length, nTest: test.length };
}

function train() {
  const r = fitAndScore(img.k, img.head, img.seed, true);
  $("pg-acc").textContent = `${(100 * r.acc).toFixed(1)}%`;
  $("pg-time").textContent = img.head === "knn" ? "0 ms (no fit)" : r.fitMs < 1 ? "< 1 ms" : `${r.fitMs.toFixed(r.fitMs < 10 ? 1 : 0)} ms`;
  $("pg-n").textContent = `${r.nTrain} labelled → ${r.nTest} unseen`;
  // a quick learning curve for the current head (same seed)
  const ks = [1, 2, 5, 10, 20];
  $("pg-curve").innerHTML = "<span>labels/class →</span>" + ks.map((k) => {
    const a = fitAndScore(k, img.head, img.seed, false).acc;
    return `<span class="${k === img.k ? "cur" : ""}"><b>${(100 * a).toFixed(0)}%</b> at ${k}</span>`;
  }).join("");
}

function showNeighbours(i) {
  const m = img.meta, s = m.sprite, z = img.norm[i];
  const sims = img.norm.map((u, j) => { if (j === i) return -2; let v = 0; for (let p = 0; p < z.length; p++) v += z[p] * u[p]; return v; });
  const top = sims.map((_, j) => j).sort((a, b) => sims[b] - sims[a]).slice(0, 8);
  const url = new URL("cifar_sprite.jpg", BASE).href;
  const tile = (j, big) => {
    const sc = big ? 2.5 : 1.75, px = (j % s.cols) * s.size * sc, py = Math.floor(j / s.cols) * s.size * sc;
    return `<div class="nb${big ? " big" : ""}${!big && m.labels[j] !== m.labels[i] ? " diff" : ""}" title="${m.classes[m.labels[j]]}"
      style="background-image:url(${url});background-size:${s.cols * s.size * sc}px auto;background-position:-${px}px -${py}px"></div>`;
  };
  const same = top.filter((j) => m.labels[j] === m.labels[i]).length;
  $("pg-nb").innerHTML = `${tile(i, true)}<div class="nbs">${top.map((j) => tile(j, false)).join("")}</div>
    <p class="note">Nearest neighbours of this <b>${m.classes[m.labels[i]]}</b> in DINOv2 feature space:
    ${same} of 8 are the same class, with no training at all.</p>`;
}

function wireImages() {
  const ks = [1, 2, 3, 5, 10, 20, 30];
  $("pg-k").oninput = (e) => { img.k = ks[+e.target.value]; $("pg-kv").textContent = img.k; train(); };
  document.querySelectorAll("#pg-heads button").forEach((b) => {
    b.onclick = () => {
      img.head = b.dataset.head;
      document.querySelectorAll("#pg-heads button").forEach((x) => x.classList.toggle("on", x === b));
      train();
    };
  });
  $("pg-shuffle").onclick = () => { img.seed++; train(); };
}

// ---------------------------------------------------------------- robot playground
const bot = { meta: null, scene: 0, strips: new Map(), playing: null };
const COLORS = { red: "#e0453a", green: "#2fa84f", blue: "#3a63e6" };

function strip(file) {
  if (!bot.strips.has(file)) {
    bot.strips.set(file, new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = new URL(file, BASE).href; }));
  }
  return bot.strips.get(file);
}

async function drawFrame(clip, f, label) {
  const im = await strip(clip.file), cv = $("rb-canvas"), ctx = cv.getContext("2d"), s = bot.meta.size;
  ctx.drawImage(im, f * s, 0, s, s, 0, 0, cv.width, cv.height);
  if (label) {
    ctx.font = "600 15px system-ui, sans-serif";
    const w = ctx.measureText(label.text).width + 16;
    ctx.fillStyle = label.bg; ctx.fillRect(8, 8, w, 26);
    ctx.fillStyle = "#fff"; ctx.fillText(label.text, 16, 26);
  }
}

async function showScene(k) {
  bot.scene = k;
  bot.playing = null;
  document.querySelectorAll("#rb-scenes button").forEach((b, j) => b.classList.toggle("on", j === k));
  const sc = bot.meta.scenes[k];
  renderInstr(sc);
  await drawFrame(sc.clips[0], 0, { text: "pick an instruction", bg: "rgba(0,0,0,.6)" });
  sc.clips.forEach((c) => strip(c.file)); // prefetch this scene's three clips
}

function renderInstr(sc) {
  const box = $("rb-instr");
  box.innerHTML = "";
  sc.clips.forEach((c) => {
    const b = document.createElement("button");
    b.className = "btn instr";
    b.style.setProperty("--c", COLORS[c.color]);
    b.innerHTML = `“${c.instruction}”${c.played ? (c.success ? " ✓" : " ✗") : ""}`;
    b.onclick = () => play(c);
    box.appendChild(b);
  });
}

async function play(clip) {
  const token = {};
  bot.playing = token;
  await strip(clip.file);
  for (let f = 0; f < clip.frames; f++) {
    if (bot.playing !== token) return;
    await drawFrame(clip, f, { text: `“${clip.instruction}” · ${(100 * clip.distance[f]).toFixed(0)} cm`, bg: "rgba(0,0,0,.6)" });
    await new Promise((r) => setTimeout(r, 1000 / 12));
  }
  clip.played = true;
  await drawFrame(clip, clip.frames - 1, clip.success
    ? { text: `touched the ${clip.color} ball ✓`, bg: "rgba(22,136,74,.92)" }
    : { text: `missed: ${(100 * clip.final_distance).toFixed(0)} cm away ✗`, bg: "rgba(178,60,40,.92)" });
  renderInstr(bot.meta.scenes[bot.scene]);
}

async function loadRobot() {
  bot.meta = await fetch(new URL("robot.json", BASE)).then((r) => r.json());
  const box = $("rb-scenes");
  bot.meta.scenes.forEach((_, k) => {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = `scene ${k + 1}`;
    b.onclick = () => showScene(k);
    box.appendChild(b);
  });
  const all = bot.meta.scenes.flatMap((s) => s.clips);
  $("rb-tally").textContent = `${all.filter((c) => c.success).length} of ${all.length}`;
  await showScene(0);
}

wireImages();
loadImages().catch((e) => { $("pg-acc").textContent = "failed to load"; console.error(e); });
loadRobot().catch((e) => console.error(e));
