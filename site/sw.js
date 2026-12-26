// fmht camera: offline support. Same-origin files are network-first (so updates arrive when online);
// the JS runtime (jsDelivr) and the model weights (Hugging Face) are cache-first: they are versioned and large.
const CACHE = "fmht-cam-v3";
const SHELL = ["cam.html", "manifest.webmanifest", "assets/cam.js", "assets/cam.css", "assets/style.css", "assets/heads.js", "live.html", "assets/live.js", "assets/live.css",
  "assets/icon-192.png", "assets/icon-512.png", "assets/play/imagenet_head.json", "assets/play/imagenet_head_int8.bin"];
const CDN = /(^|\.)(jsdelivr\.net|huggingface\.co|hf\.co|xethub\.hf\.co)$/;

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET" || req.headers.has("range")) return;
  const url = new URL(req.url);
  if (url.origin === location.origin) {
    e.respondWith(fetch(req).then((res) => {
      if (res.ok) { const copy = res.clone(); caches.open(CACHE).then((c) => c.put(req, copy)); }
      return res;
    }).catch(() => caches.match(req, { ignoreSearch: true })));
  } else if (CDN.test(url.hostname)) {
    e.respondWith(caches.match(req).then((hit) => hit || fetch(req).then((res) => {
      if (res.ok && (res.type === "cors" || res.type === "basic")) { const copy = res.clone(); caches.open(CACHE).then((c) => c.put(req, copy)); }
      return res;
    })));
  }
});
