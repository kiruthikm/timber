// Photos on their way to the computer. Each one is written into the phone's own database the moment it is taken, sent in
// order, and removed only when the computer has answered. A dead spot, a closed page or an empty battery loses nothing.
// Sending the same photo twice is harmless: it carries a key, and the computer knows the key.
// Loaded before app.js, whose shared parts it uses.
"use strict";

const Outbox = (() => {
  const PAUSES_S = [2, 5, 15, 30, 60];
  const listeners = new Set();
  let database = null;
  let running = false;
  let timer = 0;
  let fails = 0;
  let connected = true;
  let current = null;  // key of the photo being sent
  let order = 0;
  let known = {items: [], drafts: []};  // what the screens show, read again after every change

  class Lost extends Error {}  // no answer, or one that says "later"

  function connect() {
    database = database || new Promise((resolve, reject) => {
      const request = indexedDB.open("timber-outbox", 1);
      request.onupgradeneeded = () => {
        request.result.createObjectStore("items", {keyPath: "key"});
        request.result.createObjectStore("drafts", {keyPath: "key"});
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => { database = null; reject(request.error); };
    });
    return database;
  }

  async function table(name, mode, work) {
    const db = await connect();
    return new Promise((resolve, reject) => {
      const change = db.transaction(name, mode);
      const request = work(change.objectStore(name));
      change.oncomplete = () => resolve(request.result);
      change.onerror = change.onabort = () => reject(change.error || request.error);
    });
  }
  const put = (name, record) => table(name, "readwrite", (store) => store.put(record));
  const get = (name, key) => table(name, "readonly", (store) => store.get(key));
  const drop = (name, key) => table(name, "readwrite", (store) => store.delete(key));

  async function refresh() {
    const [items, drafts] = await Promise.all(["items", "drafts"].map((name) => table(name, "readonly", (store) => store.getAll())));
    known = {items: items.sort((a, b) => a.order - b.order), drafts: drafts.sort((a, b) => a.order - b.order)};
    for (const listener of listeners) listener();
  }

  const newKey = () => [...crypto.getRandomValues(new Uint8Array(16))].map((byte) => byte.toString(16).padStart(2, "0")).join("");
  const nextOrder = () => (order = Math.max(order + 1, Date.now()));
  const person = () => (session && session.person ? session.person.name : null);
  // A photo is entered under the name of whoever took it, so it waits until that person is signed in again.
  const mine = (record) => !record.person || !session || !session.login || record.person === person();

  // Keep a photo and send it as soon as possible. ``path`` may hold {log}, filled in once the draft has its number.
  async function add({path, form = {}, file, what, draft = null, about = null}) {
    if (limits.photo && file.size > limits.photo * 1048576) throw new Error(`This photo is too large (${Math.ceil(file.size / 1048576)} MB). The limit is ${limits.photo} MB.`);
    const item = {key: newKey(), order: nextOrder(), path, form, file, name: file.name || "photo.jpg", what, draft, about, person: person(), state: "waiting", problem: null, at: new Date().toISOString()};
    try { await put("items", item); }
    catch { throw new Error("The photo could not be kept: this phone has no room left, or it does not allow it. Free some space and take it again."); }
    await refresh();
    run();
    return item.key;
  }

  // What is known of a log that is not finished. It is sent like the photos, the newest version only.
  async function saveDraft(key, fields) {
    const before = await get("drafts", key);
    const draft = before || {key, order: nextOrder(), id: null, code: null, fields: {}, person: person(), at: new Date().toISOString(), problem: null};
    const next = {...draft, fields: {...draft.fields, ...fields}, problem: null};
    if (before && JSON.stringify(next.fields) === JSON.stringify(before.fields) && !before.problem) return;
    await put("drafts", {...next, dirty: true, round: (draft.round || 0) + 1});
    await refresh();
    run();
  }

  async function ask(path, options) {
    let response;
    try { response = await fetch(path, options); }
    catch { throw new Lost("No connection"); }
    const body = await response.json().catch(() => null);
    if (response.ok) return body;
    if (response.status === 401) { session = null; route(); throw new Lost("Signed out"); }
    if (response.status >= 500 || [408, 425, 429].includes(response.status)) throw new Lost("The computer is busy");
    const refusal = new Error(body && typeof body.detail === "string" ? body.detail : `That did not work (error ${response.status}).`);
    refusal.refused = true;
    throw refusal;
  }

  async function sendDraft(draft) {
    const log = await ask(`/yard/drafts/${draft.key}`, {method: "PUT", headers: JSON_HEADERS, body: JSON.stringify(draft.fields)});
    const now = await get("drafts", draft.key);
    if (now) await put("drafts", {...now, id: log.id, code: log.code, dirty: now.round !== draft.round});  // typed on meanwhile: once more
    return log;
  }

  async function sendItem(item) {
    let path = item.path;
    if (item.draft) {
      const draft = await get("drafts", item.draft);
      if (!draft) throw Object.assign(new Error("The log this photo belongs to is no longer on this phone."), {refused: true});
      path = path.replace("{log}", draft.id || (await sendDraft(draft)).id);
    }
    const body = new FormData();
    body.append("client_key", item.key);
    for (const [name, value] of Object.entries(item.form)) if (value !== null && value !== undefined) body.append(name, value);
    body.append("file", item.file, item.name);
    return ask(path, {method: "POST", body});
  }

  async function run() {
    if (running) return;
    running = true;
    clearTimeout(timer);
    try {
      for (;;) {
        const draft = known.drafts.find((one) => one.dirty && !one.problem && mine(one));
        const item = known.items.find((one) => one.state === "waiting" && mine(one));
        if (!draft && !item) break;
        try {
          if (draft) await sendDraft(draft);
          else {
            current = item.key;
            await refresh();
            const answer = await sendItem(item);
            await drop("items", item.key);
            for (const listener of listeners) listener({sent: item, answer});
          }
          connected = true;
          fails = 0;
        } catch (problem) {
          if (!problem.refused) throw problem;
          if (draft) await put("drafts", {...await get("drafts", draft.key), problem: problem.message});
          else await put("items", {...item, state: "refused", problem: problem.message});
        }
        current = null;
        await refresh();
      }
    } catch (problem) {
      if (!(problem instanceof Lost)) console.error(problem);
      connected = false;
      timer = setTimeout(run, 1000 * PAUSES_S[Math.min(fails, PAUSES_S.length - 1)]);
      fails += 1;
    } finally {
      running = false;
      current = null;
      await refresh().catch(() => {});
    }
  }

  async function retry(key) {
    const item = await get("items", key);
    if (item) await put("items", {...item, state: "waiting", problem: null, person: person()});
    fails = 0;
    await refresh();
    run();
  }

  async function forget(key) { await drop("items", key); await refresh(); }

  // A finished or cancelled log is no longer needed on the phone, unless a photo of it still waits.
  async function forgetDraft(key) {
    if (known.items.some((item) => item.draft === key)) return;
    await drop("drafts", key);
    await refresh();
  }

  function start() {
    addEventListener("online", () => { fails = 0; run(); });
    document.addEventListener("visibilitychange", () => { if (!document.hidden) { fails = 0; run(); } });
    if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});
    return refresh().then(run).catch(() => {});  // a private window may have no database; taking a photo then says so
  }

  return {
    add, saveDraft, run, retry, forget, forgetDraft, newKey, start,
    items: () => known.items,
    drafts: () => known.drafts,
    draft: (key) => known.drafts.find((draft) => draft.key === key) || null,
    isMine: mine,
    sending: () => current,
    connected: () => connected,
    listen(listener) { listeners.add(listener); return () => listeners.delete(listener); },
  };
})();

// The line over every screen while something has not reached the computer yet.
function drawSync() {
  const line = document.getElementById("sync");
  if (!line) return;
  const items = Outbox.items();
  const refused = items.filter((item) => item.state === "refused").length;
  const waiting = items.length - refused;
  const photos = (n) => `${n} ${n === 1 ? "photo" : "photos"}`;
  const text = refused ? `${photos(refused)} could not be used. Tap to see why.`
    : !waiting ? "" : Outbox.connected() ? `Sending ${photos(waiting)}` : `No connection: ${photos(waiting)} ${waiting === 1 ? "waits" : "wait"} on this phone`;
  line.className = refused ? "refused" : Outbox.connected() ? "sending" : "lost";
  line.replaceChildren(...(text ? [el("a", {href: "#/outbox"}, text)] : []));
}

function outboxScreen() {
  const list = el("div", {class: "rows"});
  const error = errorBox();
  const links = [];  // of the small pictures, let go when the screen is left
  function row(item) {
    const link = URL.createObjectURL(item.file);
    links.push(link);
    const other = !Outbox.isMine(item);
    const state = item.state === "refused" ? el("p", {class: "attention"}, item.problem)
      : el("p", {class: "muted"}, Outbox.sending() === item.key ? "Sending now" : other ? `Waits until ${item.person} signs in, so that it is entered under that name.` : "Waiting");
    const act = (text, work) => { const button = el("button", {type: "button"}, text); button.addEventListener("click", working(button, error, work)); return button; };
    return el("article", {class: "outrow"}, el("img", {src: link, alt: ""}), el("div", {class: "grow stackup"}, el("strong", {}, item.what), state,
      el("div", {class: "row wrap"}, act(other ? "Send under my name" : "Send again", () => Outbox.retry(item.key)),
        el("a", {class: "button", href: link, download: item.name}, "Save a copy"),
        act("Delete", async () => { if (confirm("Delete this photo from the phone? It has not reached the computer.")) await Outbox.forget(item.key); }))));
  }
  function draw() {
    links.splice(0).forEach((link) => URL.revokeObjectURL(link));
    const items = Outbox.items();
    list.replaceChildren(...(items.length ? items.map(row) : [el("p", {class: "nothing"}, "Every photo has reached the computer.")]));
  }
  draw();
  const stop = Outbox.listen(draw);
  onLeave = () => { stop(); links.forEach((link) => URL.revokeObjectURL(link)); };
  yardPage({title: "Waiting to be sent", back: "#/"}, el("p", {class: "lead"}, "These photos are kept on this phone until the computer has them."), error, list);
}
