// Replays recorded `fmht inspect` results (scripts/build_inspect_demo.py). No model runs in the page.
const $ = (id) => document.getElementById(id);
const PRODUCTS = ["pcb4", "sheet", "wire", "coin"];
const TXT = {
  ja: {
    title: "いつもと違うところが、赤く光る",
    lead: "机の上をカメラに映すだけで覚えます。何かがなくなったり、増えたりすると、その場所が光ります。用意する物はありません。",
    d1: "スマホを何かに立てかけて、今の机の上を映します。", d2: "15秒ほどで覚えて、緑の OK が出ます。", d3: "何か1つどけるか、置いてみてください。変わった場所が赤く光ります。",
    dNote: "動画は実際のページの画面で、判定も本物です。カメラの代わりに、机の写真を加工して動きを付けた映像を使いました。覚える場面は3倍速です。",
    dCredit: "机の写真：Sajjad Hussain M、Farah（Burst）。物の移動や付箋は合成です。",
    rTitle: "工業部品での判定記録を見る（見逃しと過検出も含む）", rText: "同じ考え方の PC 用コマンド fmht inspect で、良品の写真50枚だけを覚え、一度も見せていない写真を判定した記録です。",
    live: "自分のカメラで試す →",
    pcb4: "電子基板", sheet: "板金の割れ", wire: "電線の皮むき", coin: "コインの刻印",
    all: "検査数", k1: "不良を発見", k2: "見逃し", k3: "過検出（良品なのに NG）",
    learning: "良品50枚を覚えています", pause: "一時停止", play: "再生",
    hit: "不良品です。正しく NG にしました。", good: "良品です。正しく OK にしました。",
    miss: "見逃し：実際は不良品なのに OK にしました。", fa: "過検出：実際は良品なのに NG にしました。",
    done: (a, b, c, d) => `終了。不良${b}個のうち${a}個を発見、良品${d}個のうち${c}個を誤って NG にしました。`,
    sTitle: "厳しさは現場に合わせて変えられます",
    note: (n, p) => `「${p}」のテスト写真${n}枚すべてでの結果です。厳しくすると見逃しが減り、良品の誤った NG が増えます。`,
    tight: "← 厳しい", loose: "ゆるい →", missed: "見逃し", false: "過検出",
    hTitle: "製品の検査に使うとき（PC 用）", h1: "良品の写真を50枚ほどフォルダに入れて、一度だけ覚えさせます。",
    h2: "カメラの保存先フォルダを指定すると、届いた写真を自動で判定し、CSV とレポートに残します。普通の PC の CPU で1枚0.4秒ほどです。",
    h3: "良品なのに NG になったら、その画像を別のフォルダへ移すだけ。次から似た良品は OK になります。",
    lTitle: "正直に書くと、まだできないこと",
    l1: "検査員の代わりにはなりません。公開データ12品種の平均で、不良の約13%を見逃します。目視の前のふるい分けや、二重チェックの補助を想定しています。",
    l2: "1枚に部品がたくさん写る写真の、小さな傷は苦手です。",
    l3: "公開データでの結果です。実際の製造ラインではまだ試していません。",
    l4: "板金とコインは良品と不良品の撮影時期が違うため、撮影条件の差を拾っている可能性があり、実力より良く出ているかもしれません。",
    tTitle: "自分の部品で試す", tText: "オープンソース（Apache-2.0）です。写真は手元の PC の中だけで処理されます。まず test で、自分の部品での見逃しと過検出を数えてください。",
    more: "説明を読む（GitHub）",
    credit: "工業部品の写真は以下の公開データ（CC BY 4.0）を縮小し、判定結果を重ねたものです。板金は暗いため表示だけ明るくしています。表示する写真は良品14枚・不良品8枚を無作為に選びました（実際のラインの不良率とは異なります）。",
  },
  en: {
    title: "Whatever is not as usual glows red",
    lead: "Point your camera at your desk and it learns it. When something goes missing or turns up, that spot glows. Nothing to prepare.",
    d1: "Lean your phone on something and point it at your desk as it is.", d2: "It learns for about 15 seconds, then shows a green OK.", d3: "Take one thing away or put something down. The spot that changed glows red.",
    dNote: "The video shows the real page with real verdicts. Instead of a camera it was fed edited photos of desks with some motion. The learning part plays at 3x speed.",
    dCredit: "Desk photos: Sajjad Hussain M, Farah (Burst). Moved objects and the sticky note are edited in.",
    rTitle: "See recorded results on industrial parts, mistakes included", rText: "The command line version for PCs, fmht inspect, uses the same idea. It learned 50 photos of good parts and judged photos it had never seen.",
    live: "Try it with your camera →",
    pcb4: "Circuit board", sheet: "Sheet metal cracks", wire: "Stripped wire", coin: "Coin embossing",
    all: "Inspected", k1: "defect found", k2: "missed", k3: "false alarm (good part marked NG)",
    learning: "Learning 50 good parts", pause: "Pause", play: "Play",
    hit: "Defective, and correctly marked NG.", good: "Good, and correctly marked OK.",
    miss: "Missed: this part is defective but was marked OK.", fa: "False alarm: this part is good but was marked NG.",
    done: (a, b, c, d) => `Done. Found ${a} of ${b} defects and wrongly rejected ${c} of ${d} good parts.`,
    sTitle: "Set how strict it is",
    note: (n, p) => `Results on all ${n} test photos of “${p}”. Stricter misses fewer defects and rejects more good parts.`,
    tight: "← Strict", loose: "Lenient →", missed: "Missed defects", false: "False alarms",
    hTitle: "Inspecting products (on a PC)", h1: "Put about 50 photos of good parts in a folder and let it learn them once.",
    h2: "Point it at your camera's folder. New photos are judged as they arrive and logged to CSV and a report, in about 0.4 s each on an ordinary CPU.",
    h3: "Good part marked NG? Move its picture to another folder, and similar parts pass from then on.",
    lTitle: "What it cannot do yet",
    l1: "It does not replace an inspector. On average over 12 public products it misses about 13% of defects. Use it for pre-screening or as a second check.",
    l2: "It is weak at small flaws in photos that show many parts at once.",
    l3: "These are results on public data. It has not been tried on a real production line.",
    l4: "Good and defective sheet metal and coins were photographed at different times, so those results may partly reflect the lighting and look better than they are.",
    tTitle: "Try it on your parts", tText: "Open source (Apache-2.0). Photos stay on your computer. Start with test to count misses and false alarms on your own parts.",
    more: "Read more on GitHub",
    credit: "Photos of industrial parts come from the public datasets below (CC BY 4.0), resized, with results overlaid. Sheet metal is brightened for display only. The 14 good and 8 defective photos shown per product were drawn at random; real lines have far fewer defects.",
  },
};
const q = new URLSearchParams(location.search);
let lang = TXT[q.get("lang")] ? q.get("lang") : (navigator.language || "en").startsWith("ja") ? "ja" : "en";
const T = () => TXT[lang];
const cache = {};
let prod = PRODUCTS.includes(q.get("p")) ? q.get("p") : PRODUCTS[0];
let data = null, sigma = 1, at = -1, shown = 0, playing = true, timer = 0, run = 0;
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

const limit = () => data.mean + sigma * data.std;
const kind = (it) => (it.score > limit() ? (it.bad ? "hit" : "fa") : it.bad ? "miss" : "good");
const src = (i) => `assets/inspect/${prod}/${String(i).padStart(2, "0")}.jpg`;
const later = (ms, f) => { clearTimeout(timer); const r = run; timer = setTimeout(() => r === run && f(), ms); };

function text() {
  document.documentElement.lang = lang;
  for (const el of document.querySelectorAll("[data-t]")) el.textContent = T()[el.dataset.t];
  const v = $("desk"), f = `assets/desk_${lang}.mp4`;
  if (!v.src.endsWith(f)) { v.poster = `assets/desk_${lang}.jpg`; v.src = f; if (calm) v.autoplay = false; }
  $("lang").textContent = lang === "ja" ? "English" : "日本語";
  $("pause").textContent = playing ? T().pause : T().play;
  $("learn-t").textContent = T().learning;
  $("readme").href = `https://github.com/rsasaki0109/foundation-model-head-training/blob/claude/fervent-knuth-yygoyp/${lang === "ja" ? "README.ja.md#良品の写真だけで外観検査" : "README.md#visual-inspection-from-good-photos-only"}`;
  $("tabs").replaceChildren(...PRODUCTS.map((p) => {
    const b = document.createElement("button");
    b.type = "button"; b.role = "tab"; b.textContent = T()[p];
    b.setAttribute("aria-selected", p === prod);
    b.onclick = () => { playing = true; open(p); };
    return b;
  }));
  const on = $("tabs").querySelector("[aria-selected=true]");
  $("tabs").scrollLeft = on.offsetLeft - $("tabs").offsetLeft - 40;
  if (data) { stats(); tally(); }
}

function heat(it) {
  const g = data.grid, t = limit(), raw = atob(it.heat), img = $("img"), c = $("heat");
  const small = new OffscreenCanvas(g, g), px = new ImageData(g, g);
  for (let i = 0; i < g * g; i++) {
    const d = raw.charCodeAt(i) / 255;
    px.data.set([255, 40, 30, 215 * Math.min(1, Math.max(0, (d - 0.5 * t) / (1.5 * t)))], 4 * i);
  }
  small.getContext("2d").putImageData(px, 0, 0);
  const box = $("stage"), k = Math.min(box.clientWidth / img.naturalWidth, box.clientHeight / img.naturalHeight);
  const w = Math.round(img.naturalWidth * k), h = Math.round(img.naturalHeight * k);
  for (const el of [img, c]) { el.style.width = `${w}px`; el.style.height = `${h}px`; }
  c.width = w; c.height = h;
  const x = c.getContext("2d");
  x.imageSmoothingQuality = "high";
  x.drawImage(small, 0, 0, w, h);
}

function tally() {
  const seen = data.items.slice(0, shown), ks = seen.map(kind), n = (k) => ks.filter((x) => x === k).length;
  $("n-all").textContent = shown;
  $("n-ok").textContent = n("good") + n("miss");
  $("n-ng").textContent = n("hit") + n("fa");
  [...$("strip").children].forEach((b, i) => { b.className = `${ks[i]}${i === at ? " now" : ""}`; b.title = T()[ks[i]]; });
  if (at < 0) $("answer").textContent = "";
  else if (at >= data.items.length) $("answer").textContent = T().done(n("hit"), n("hit") + n("miss"), n("fa"), n("fa") + n("good"));
  else if (at < shown) {
    const it = data.items[at], ng = it.score > limit();
    $("answer").textContent = T()[kind(it)];
    $("verdict").textContent = ng ? "NG" : "OK";
    $("verdict").className = `verdict ${ng ? "ng" : "ok"}`;
  }
}

function stats() {
  const t = limit(), miss = data.bad.filter((s) => s <= t).length, fa = data.good.filter((s) => s > t).length;
  const put = (id, a, n) => { $(`b-${id}`).style.width = `${(100 * a) / n}%`; $(`t-${id}`).textContent = `${a}/${n} (${Math.round((100 * a) / n)}%)`; };
  put("miss", miss, data.bad.length);
  put("fa", fa, data.good.length);
  $("s-note").textContent = T().note(data.good.length + data.bad.length, T()[prod]);
}

async function show(i, quick) {
  const r = run, it = data.items[i], ph = $("photo");
  $("img").src = src(i);
  await $("img").decode().catch(() => {});
  if (r !== run) return;
  $("learn").hidden = true;
  ph.hidden = false;
  $("verdict").hidden = true;
  ph.className = quick ? "photo" : "photo in";
  heat(it);
  at = i;
  const judge = () => {
    ph.className = "photo judged";
    if (i >= shown) {
      shown = i + 1;
      const b = document.createElement("button"), im = new Image();
      b.type = "button"; im.src = src(i); im.alt = `${i + 1}`;
      b.append(im);
      b.onclick = () => { playing = false; run++; text(); show(i, true); };
      $("strip").append(b);
    }
    $("verdict").hidden = false;
    tally();
    if (playing) later(kind(it) === "good" ? 900 : 1900, next);
  };
  if (quick || calm) return judge();
  later(280, () => { ph.className = "photo scanning"; later(500, judge); });
}

function next() {
  if (shown < data.items.length) {
    if (shown + 1 < data.items.length) new Image().src = src(shown + 1);
    return show(shown);
  }
  at = data.items.length;
  tally();
  later(6000, () => open(PRODUCTS[(PRODUCTS.indexOf(prod) + 1) % PRODUCTS.length]));
}

async function open(p) {
  const r = ++run;
  clearTimeout(timer);
  prod = p; at = -1; shown = 0; data = null;
  text();
  const d = (cache[p] ||= await fetch(`assets/inspect/${p}/data.json`).then((x) => x.json()));
  if (r !== run) return;
  data = d;
  $("strip").replaceChildren();
  $("photo").hidden = $("verdict").hidden = true;
  $("learn").hidden = false;
  $("learn-g").replaceChildren(...Array.from({ length: 12 }, (_, i) => {
    const im = new Image();
    im.src = `assets/inspect/${p}/good${String(i).padStart(2, "0")}.jpg`;
    im.alt = ""; im.style.animationDelay = `${i * 110}ms`;
    return im;
  }));
  stats(); tally();
  later(2100, next);
}

$("lang").onclick = () => { lang = lang === "ja" ? "en" : "ja"; text(); };
$("pause").onclick = () => {
  playing = !playing; run++; clearTimeout(timer); text();
  if (playing) { if (data) next(); else open(prod); }
};
$("sigma").oninput = (e) => {
  sigma = +e.target.value; stats(); tally();
  if (at >= 0 && at < data.items.length) heat(data.items[at]);
};
addEventListener("resize", () => { if (data && $("img").naturalWidth && !$("photo").hidden) heat(data.items[Math.min(at, data.items.length - 1)]); });
// the recorded results are laid out and played only once they are visible
$("rec").ontoggle = () => {
  if ($("rec").open && !data) { playing = true; open(prod); } else if (!$("rec").open && playing) $("pause").click();
};
if (q.has("p")) $("rec").open = true;
text();
