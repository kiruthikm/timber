// Keeps a copy of the app's own files, so that the page also opens in a dead spot. An answer from the computer always comes first.
// Browsers run this only on https (see docs/deployment.md). Without it everything works, but the page must have been opened before.
"use strict";

const COPY = "timber-files";
const FILES = ["/", ...["app.css", "yard.css", "icon.svg", "app.webmanifest", "outbox.js", "yard.js", "measure.js", "dispatch.js", "study.js", "office.js", "account.js", "tools.js", "app.js"].map((name) => `/phone/${name}`)];
const PATIENCE_MS = 4000;  // after that the copy is shown, if there is one

self.addEventListener("install", (event) => event.waitUntil(caches.open(COPY).then((copy) => copy.addAll(FILES)).then(() => self.skipWaiting())));
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

async function answer(request) {
  const copy = await caches.open(COPY);
  const kept = await copy.match(request);
  const fresh = fetch(request).then((response) => { if (response.ok) copy.put(request, response.clone()); return response; });
  if (!kept) return fresh;
  fresh.catch(() => {});  // the copy has been shown by then
  return Promise.race([fresh, new Promise((resolve) => setTimeout(resolve, PATIENCE_MS, kept))]).then((response) => (response.status >= 500 ? kept : response)).catch(() => kept);
}
self.addEventListener("fetch", (event) => {
  const {origin, pathname} = new URL(event.request.url);
  if (event.request.method === "GET" && origin === location.origin && FILES.includes(pathname)) event.respondWith(answer(event.request));
});
