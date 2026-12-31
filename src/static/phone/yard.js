// The yard: home, finding a log, the inventory and one log. What measuring (measure.js) and trucks (dispatch.js) share is here too.
// Loaded before app.js, whose shared parts it uses.
"use strict";

const yardApi = (path, options) => api(`/yard${path}`, options);
const yardSend = (method, path, data) => send(method, `/yard${path}`, data);
const yardPhoto = (id, width = 1280) => `/yard/photos/${id}?width=${width}`;
const centimetres = (value) => `${value.toFixed(1)} cm`;
const whole = (value) => value.toLocaleString("en-IN");
const several = (n, one, more) => `${whole(n)} ${n === 1 ? one : more}`;

let settingsAnswer = null;  // the zones, species and rules; asked for once, and again after a zone was added
function yardSettings(fresh = false) {
  if (fresh) settingsAnswer = null;
  settingsAnswer = settingsAnswer || yardApi("/settings").catch((problem) => { settingsAnswer = null; throw problem; });
  return settingsAnswer;
}

// "14:02" today, "28 Dec, 14:02" before that.
function clock(at) {
  const time = new Date(at);
  const hours = time.toLocaleTimeString("en-GB", {hour: "2-digit", minute: "2-digit"});
  if (time.toDateString() === new Date().toDateString()) return hours;
  const year = time.getFullYear() === new Date().getFullYear() ? undefined : "numeric";
  return `${time.toLocaleDateString("en-GB", {day: "numeric", month: "short", year})}, ${hours}`;
}

// ---- The frame of every page: a heading, and on a phone the four places at the bottom
const PLACES = [["#/", "home", "Home"], ["#/scan", "scan", "Scan"], ["#/inventory", "ends", "Inventory"], ["#/dispatch", "truck", "Dispatch"]];
const placesBar = (here) => el("nav", {class: "bottom places", "aria-label": "Main"},
  ...PLACES.map(([href, name, text]) => el("a", {href, "aria-current": href === here ? "page" : null}, icon(name, 24), text)));

function yardPage({title, heading = null, sub = null, back = null, here = null, under = null, foot = null}, ...nodes) {
  const office = wide.matches;
  const first = back ? el("a", {class: "back", href: back, "aria-label": "Back"}, icon("back", 24)) : office ? null : logo();
  show(title,
    el("header", {class: "yardtop"}, el("div", {class: "row"}, first, el("div", {class: "grow row spread"}, heading || el("h1", {class: back ? null : "large"}, title), sub)), under),
    el("main", {class: "yard"}, ...nodes.filter(Boolean)),
    foot ? el("footer", {}, ...[foot].flat().filter(Boolean)) : null,
    office || foot ? null : placesBar(here));
}

const section = (title, ...nodes) => el("section", {class: "part"}, title ? el("h2", {class: "part-title"}, title) : null, ...nodes.filter(Boolean));
const rows = (...nodes) => el("div", {class: "rows"}, ...nodes.filter(Boolean));
// A small sign before a word: its shape says as much as its colour.
const sign = (kind, text) => el("span", {class: `sign ${kind}`}, text);
const SIGN_OF = {incomplete: "open", available: "plain", allocated: "plain", loading_observed: "maybe", loaded_inferred: "maybe", verified: "sure", review: "open", dispatched: "gone", delivered: "gone", void: "none"};
const statusOf = (log) => sign(SIGN_OF[log.status], log.status_name);

// A button that does something and says what went wrong beside it.
function act(text, error, work, kind = null, props = {}) {
  const button = el("button", {type: "button", class: kind, ...props}, ...[text].flat());
  button.addEventListener("click", working(button, error, work));
  return button;
}

// Something that has to be explained: a small window with usual answers to tap, or to type. Gives null when it is closed.
function askWhy({title, hint = null, usual = [], button = "Save", fields = [], needed = true}) {
  const text = el("textarea", {rows: "2", maxlength: "500", "aria-label": "Reason", placeholder: usual.length ? "Or write it here" : "Write it here"});
  const error = errorBox();
  const dialog = el("dialog", {class: "ask"}, el("form", {method: "dialog", class: "stackup wide"}, el("h2", {}, title), hint ? el("p", {class: "muted"}, hint) : null, ...fields,
    usual.length ? el("div", {class: "row wrap chips"}, ...usual.map((answer) => el("button", {type: "button", onclick: () => { text.value = answer; text.focus(); }}, answer))) : null,
    text, error, el("div", {class: "row"}, el("button", {type: "button", class: "grow", onclick: () => dialog.close()}, "Go back"), el("button", {class: "grow primary", value: "yes"}, button))));
  return new Promise((resolve) => {
    dialog.addEventListener("submit", (event) => {
      if (needed && text.value.trim().length < 3) { event.preventDefault(); error.textContent = "Give a reason. It is kept with the history."; text.focus(); }
    });
    dialog.addEventListener("close", () => { dialog.remove(); resolve(dialog.returnValue === "yes" ? text.value.trim() : null); });
    document.body.append(dialog);
    dialog.showModal();
  });
}

// ---- The log itself: its two cut faces, and its length along the trunk
function cutFace(address, letter, kind = "") {
  const face = el("span", {class: `cutface ${kind}`});
  if (address) face.append(el("img", {src: address, alt: "", loading: "lazy"}));
  else face.append(el("span", {class: "letter"}, letter));
  return face;
}

// ``pictures`` and ``words``: photos still on the phone, and how it stands with them. ``now``: the end being measured. ``pick``: what a tap on an end does.
function logStrip(log, {now = null, pictures = {}, words = {}, pick = null} = {}) {
  const end = (name) => {
    const {accepted = null, latest = null, face = null} = log && log.ends ? log.ends[name] : {};
    const waiting = Boolean(pictures[name]) || (latest && latest.state === "waiting");
    const bad = words[name] === "Take again" || (!waiting && latest && (latest.state === "refused" || latest.state === "failed"));
    const kind = `${bad && !accepted ? "bad" : waiting ? "waiting" : accepted ? "done" : "none"} ${now === name ? "now" : ""}`;
    const counts = accepted && log.chosen_end === name;
    const size = words[name] || (accepted ? centimetres(accepted.diameter_cm) : waiting ? "Measuring" : bad ? "Take again" : "Not yet");
    const inside = [cutFace(pictures[name] || (face && face.picture), name, kind), el("span", {class: "endname"}, `End ${name}`), el("span", {class: counts ? "endsize counts" : "endsize"}, size)];
    return pick ? el("button", {type: "button", class: "endof", "aria-pressed": String(now === name), onclick: () => pick(name)}, ...inside) : el("span", {class: "endof"}, ...inside);
  };
  const length = log && log.length_m;
  return el("div", {class: "logstrip"}, end("A"), el("span", {class: "trunk"}, el("span", {}, length ? metres(length) : "")), end("B"));
}

// One log in a list.
function logRow(log, {pick = null} = {}) {
  const facts = log.cft === null ? "Not measured yet" : `${centimetres(log.diameter_cm)}, ${metres(log.length_m)}`;
  const link = el("a", {class: "logrow", href: log.status === "incomplete" ? `#/log/${log.id}/measure` : `#/log/${log.id}`}, cutFace(log.picture, "–"),
    el("span", {class: "grow stackup"}, el("span", {class: "row spread base"}, el("strong", {class: "code"}, log.code), el("span", {class: "number"}, log.cft === null ? "" : `${cft(log.cft)} CFT`)),
      el("span", {class: "row spread base small"}, el("span", {}, facts), el("span", {class: "cut"}, log.zone || "")),
      el("span", {class: "small"}, statusOf(log), log.species ? el("span", {class: "muted"}, `  ${log.species}`) : null)));
  return pick ? el("div", {class: "pickrow"}, pick, link) : link;
}

// ---- Photos with something drawn on them, in the photo's own pixels
const flat = (points) => points.map(([x, y]) => `${x},${y}`).join(" ");
function around(points, [width, height], margin = 0.12) {
  const xs = points.map(([x]) => x), ys = points.map(([, y]) => y);
  const side = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * margin;
  const x = Math.max(0, Math.min(...xs) - side), y = Math.max(0, Math.min(...ys) - side);
  return [x, y, Math.min(width, Math.max(...xs) + side) - x, Math.min(height, Math.max(...ys) + side) - y];
}
function drawing(address, [width, height], view, label, ...shapes) {
  const layer = svgEl("g", {}, ...shapes);
  const svg = svgEl("svg", {viewBox: view.join(" "), class: "drawing", role: "img", "aria-label": label}, svgEl("image", {href: address, width, height}), layer);
  const at = (event) => {
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    return [Math.max(0, Math.min(width, Math.round(point.x))), Math.max(0, Math.min(height, Math.round(point.y)))];
  };
  return {svg, layer, at};
}
const outlineShapes = (reading) => [
  ...reading.markers.map((marker) => svgEl("polygon", {class: "marker", points: flat(marker.corners)})),
  ...(reading.outline.length ? [svgEl("polygon", {class: "wood", points: flat(reading.outline)})] : [])];

// ---- Home
const TASK_LINK = {weak_face: "#/inventory?weak", unfinished: "#/inventory?unfinished"};
function taskRow(task) {
  const href = task.session_id ? `#/loading/${task.session_id}` : task.log_id ? `#/log/${task.log_id}` : TASK_LINK[task.code] || "#/inventory";
  return el("a", {class: "line", href}, sign("open", ""), el("span", {class: "grow"}, task.text), icon("next", 18));
}
function loadingRow(loading) {
  const words = {open: "", held: "Held", approved: "Released", delivered: "Delivered", cancelled: "Cancelled"}[loading.status];
  return el("a", {class: "line", href: `#/loading/${loading.id}`}, plateTag(loading.truck),
    el("span", {class: "grow stackup"}, el("span", {}, loading.zone ? `From ${loading.zone}` : "From several places", loading.party ? `, for ${loading.party}` : ""),
      el("span", {class: "muted small"}, `${words ? `${words}, ` : ""}started ${clock(loading.started_at)}`)),
    el("span", {class: "number right"}, logs(loading.logs), el("small", {}, `${cft(loading.cft)} CFT`)));
}
// Logs begun on this phone that the computer may not know yet.
const localDrafts = (known) => Outbox.drafts().filter((draft) => !draft.id || known.some((log) => log.id === draft.id));
function unfinishedRow({id, code, picture}) {
  return el("a", {class: "line", href: `#/log/${id}/measure`}, cutFace(picture, "A"), el("span", {class: "grow"}, el("strong", {class: "code"}, code)), el("span", {class: "muted small"}, "Go on"), icon("next", 18));
}
function draftRow(draft) {
  return el("a", {class: "line", href: `#/measure/${draft.key}`}, cutFace(null, "A"), el("span", {class: "grow stackup"}, el("strong", {}, "On this phone"), el("span", {class: "muted small"}, `Begun ${clock(draft.at)}, gets its number once it is sent`)), icon("next", 18));
}

async function homeScreen(isCurrent) {
  const home = await yardApi("/home").catch((problem) => { if (problem.lost) return null; throw problem; });
  if (!isCurrent()) return;
  const start = el("a", {class: "button primary main-action", href: "#/measure"}, icon("ends", 26), "Measure a new log");
  const waiting = localDrafts([]).filter((draft) => !draft.id);
  const account = wide.matches ? null : el("a", {class: "back right", href: "#/account", "aria-label": "Your account, reports and tools"}, icon(session.login ? "person" : "tools", 24));
  const page = {title: "Timber", here: "#/", sub: account};
  if (!home) {
    yardPage(page, start, el("p", {class: "note"}, "The computer cannot be reached. You can still photograph logs: the photos stay on this phone and are sent later."), waiting.length ? section("Not finished", rows(...waiting.map(draftRow))) : null);
    return;
  }
  const {today} = home;
  const stock = el("section", {class: "stock"}, el("div", {}, el("strong", {class: "large-number"}, whole(home.yard_logs)), el("span", {}, home.yard_logs === 1 ? "log in the yard" : "logs in the yard")),
    el("div", {}, el("strong", {class: "large-number"}, cft(home.yard_cft)), el("span", {}, "CFT")));
  const day = el("p", {class: "muted"}, today.registered || today.trucks ? `Today ${several(today.registered, "log was", "logs were")} registered (${cft(today.registered_cft)} CFT)`
    + (today.trucks ? ` and ${several(today.trucks, "truck", "trucks")} left with ${logs(today.logs)} (${cft(today.cft)} CFT).` : ".") : "Nothing was registered or released today.");
  const left = [start, el("div", {}, stock, day),
    section("Loading now", home.loadings.length ? rows(...home.loadings.map(loadingRow)) : el("p", {class: "nothing"}, "No truck is being loaded. ", el("a", {href: "#/dispatch/new"}, "Start one"))),
    home.tasks.length ? section("To check", rows(...home.tasks.map(taskRow))) : null,
    waiting.length || home.unfinished.length ? section("Not finished", rows(...waiting.map(draftRow), ...home.unfinished.map(unfinishedRow))) : null];
  const latest = home.activity.length ? section("Latest", rows(...home.activity.slice(0, wide.matches ? 12 : 6).map((item) => {
    const href = item.log_id ? `#/log/${item.log_id}` : item.session_id ? `#/loading/${item.session_id}` : null;
    return el(href ? "a" : "div", {class: "line slim", href}, el("span", {class: "time"}, clock(item.at)), el("span", {class: "grow"}, item.text), el("span", {class: "muted small cut"}, item.by));
  }))) : null;
  const byStatus = home.counts.length ? section("All logs", el("table", {class: "plain"}, el("tbody", {}, ...home.counts.map((count) => el("tr", {}, el("th", {scope: "row"}, sign(SIGN_OF[count.status], count.name)), el("td", {}, whole(count.logs)), el("td", {}, count.cft ? `${cft(count.cft)} CFT` : "")))))) : null;
  if (wide.matches) yardPage(page, el("div", {class: "sides"}, el("div", {class: "stackup wide"}, ...left.filter(Boolean)), el("div", {class: "stackup wide"}, ...[byStatus, latest].filter(Boolean))));
  else yardPage(page, ...left, latest);
}

// ---- Scan: which log is this, and the other things a camera is for
function scanScreen(isCurrent) {
  const answer = el("div", {class: "stackup wide"});
  const error = errorBox();
  let photo = null;
  async function look(file, tap = null) {
    photo = file;
    error.textContent = "";
    answer.replaceChildren(el("div", {class: "busy", role: "status"}, "Comparing it with the registered logs"));
    try {
      const known = await sendFile("/yard/identify", file, "photo", tap ? {tap_x: tap[0], tap_y: tap[1]} : {});
      if (isCurrent()) answer.replaceChildren(...knownNodes(known, file, (spot) => look(photo, spot)));
    } catch (problem) { answer.replaceChildren(); error.textContent = problem.message; }
  }
  const camera = filePicker([icon("camera", 26), "Which log is this?"], {accept: "image/*", capture: "environment"}, (file) => look(file), "primary main-action");
  const stored = filePicker("Choose a photo", {accept: "image/*"}, (file) => look(file), "plain");
  yardPage({title: "Scan", here: "#/scan"},
    el("div", {class: "stackup"}, ...camera, el("p", {class: "muted"}, "Fill the photo with one cut face. No marker is needed."), el("div", {}, ...stored), error), answer,
    section("Other photos", rows(
      el("a", {class: "line", href: "#/measure"}, icon("ends", 24), el("span", {class: "grow stackup"}, el("strong", {}, "Measure a new log"), el("span", {class: "muted small"}, "Both cut faces, with the marker beside them")), icon("next", 18)),
      el("a", {class: "line", href: "#/dispatch"}, icon("truck", 24), el("span", {class: "grow stackup"}, el("strong", {}, "Photograph a truck"), el("span", {class: "muted small"}, "Choose the loading, then take the photos")), icon("next", 18)),
      el("a", {class: "line", href: "#/stock"}, icon("search", 24), el("span", {class: "grow stackup"}, el("strong", {}, "Check what lies in a zone"), el("span", {class: "muted small"}, "Compare the ground with what is recorded")), icon("next", 18)))));
}

const ANSWER_SIGN = {accepted: "sure", ambiguous: "open", review: "open", unknown: "none", insufficient: "open", low_quality: "open"};
function knownNodes(known, file, onTap) {
  const link = URL.createObjectURL(file);
  const picture = known.photo_size ? drawing(link, known.photo_size, known.outline.length ? around(known.outline, known.photo_size, 0.3) : [0, 0, ...known.photo_size], "Your photo with the outline of the cut face",
    ...(known.outline.length ? [svgEl("polygon", {class: "wood", points: flat(known.outline)})] : [])) : null;
  if (picture) picture.svg.addEventListener("click", (event) => onTap(picture.at(event)));
  const beside = known.candidates.filter((one) => !known.log || one.log.id !== known.log.id);
  return [el("div", {class: "seen"}, picture ? picture.svg : null), el("p", {class: "muted small"}, "Wrong face outlined? Tap on the right one."),
    el("div", {}, el("h2", {}, sign(ANSWER_SIGN[known.state], known.log ? known.log.code : known.name)), el("p", {}, known.reason)),
    known.log ? rows(logRow(known.log)) : null,
    ...known.checks.map((check) => el("p", {class: check.severity === "retake" ? "attention" : "muted"}, check.message)),
    beside.length ? section(known.log ? "Next nearest" : "Nearest", rows(...beside.map((one) => el("a", {class: "line", href: `#/log/${one.log.id}`}, cutFace(one.log.picture, "–"),
      el("strong", {class: "grow code"}, one.log.code), el("span", {class: "muted small"}, `${one.points} points agree`))))) : null,
    known.state === "unknown" ? el("a", {class: "button", href: "#/measure"}, "Measure it as a new log") : null].filter(Boolean);
}

// ---- Inventory
const SHOWN = {yard: ["In the yard", ["available", "allocated", "loading_observed", "loaded_inferred", "verified", "review"]], review: ["Needs review", ["review"]], unfinished: ["Not finished", ["incomplete"]],
  gone: ["Left on a truck", ["dispatched", "delivered"]], void: ["Cancelled", ["void"]]};
const SORTED = {newest: "Newest first", oldest: "Oldest first", diameter: "Thickest first", length: "Longest first", cft: "Most CFT first"};
const PAGE = 50;
const search = {text: "", shown: "yard", zone: "", sort: "newest"};  // kept while moving between screens

function selectBox(label, options, value, onChange) {
  return el("select", {"aria-label": label, onchange: (event) => onChange(event.target.value)}, ...options.map(([key, name]) => el("option", {value: key, selected: String(key) === String(value) ? "" : null}, name)));
}

async function inventoryScreen(isCurrent, wanted = null) {
  if (wanted === "unfinished") search.shown = "unfinished";
  if (wanted === "weak") Object.assign(search, {shown: "yard", text: "", zone: "", sort: "newest"});
  const {zones} = await yardSettings(true);
  if (!isCurrent()) return;
  const list = el("div", {class: "rows"}), total = el("p", {class: "muted", role: "status"}), more = el("div"), error = errorBox();
  const picked = new Set();
  let moving = false, items = [], asked = 0, timer = 0;

  async function load(from = 0) {
    const mine = ++asked;
    const query = new URLSearchParams({sort: search.sort, limit: PAGE, offset: from});
    SHOWN[search.shown][1].forEach((status) => query.append("status", status));
    if (search.text.trim()) query.set("text", search.text.trim());
    if (search.zone) query.set("zone_id", search.zone);
    try {
      const page = await yardApi(`/logs?${query}`);
      if (mine !== asked || !isCurrent()) return;
      items = from ? [...items, ...page.items] : page.items;
      error.textContent = "";
      total.textContent = page.total ? `${logs(page.total)}, ${cft(page.total_cft)} CFT` : "";
      draw(page.total);
    } catch (problem) { error.textContent = problem.message; }
  }
  function draw(count) {
    const shown = wanted === "weak" ? items.filter((log) => log.biometric !== "good") : items;
    const box = (log) => el("input", {type: "checkbox", "aria-label": `Choose ${log.code}`, onchange: (event) => { picked[event.target.checked ? "add" : "delete"](log.id); drawMove(); }});
    if (wide.matches) list.replaceChildren(logTable(shown, moving ? box : null));
    else list.replaceChildren(...shown.map((log) => logRow(log, {pick: moving ? box(log) : null})));
    if (!shown.length) list.replaceChildren(el("p", {class: "nothing"}, search.text || search.zone ? "No log matches. Check the number, or look in all zones." : search.shown === "yard" ? "No logs yet. Measure the first one." : "None."));
    more.replaceChildren(...(items.length < count ? [act(`Show ${Math.min(PAGE, count - items.length)} more`, error, () => load(items.length))] : []));
  }

  const move = el("div", {class: "movebar"});
  function drawMove() {
    if (!moving) {
      move.replaceChildren(el("button", {type: "button", class: "plain", onclick: () => { moving = true; draw(items.length); drawMove(); }}, "Move logs to another zone"));
      return;
    }
    let target = "";
    move.replaceChildren(el("strong", {}, picked.size ? `${logs(picked.size)} chosen` : "Choose the logs that were moved"),
      selectBox("Zone they were moved to", [["", "Moved to…"], ...zones.map((zone) => [zone.id, zone.name])], "", (value) => { target = value; }),
      act("Save the move", error, async () => {
        if (!picked.size) throw new Error("Choose at least one log.");
        if (!target) throw new Error("Choose the zone they were moved to.");
        const {moved} = await yardSend("POST", "/movements", {log_ids: [...picked], zone_id: Number(target)});
        toast(`${logs(moved)} moved`);
        picked.clear();
        moving = false;
        drawMove();
        await load();
      }, "primary"), el("button", {type: "button", onclick: () => { moving = false; picked.clear(); draw(items.length); drawMove(); }}, "Stop"));
  }
  const text = el("input", {type: "search", value: search.text, placeholder: "Log number, tag, species or note", "aria-label": "Find a log", oninput: (event) => {
    search.text = event.target.value;
    clearTimeout(timer);
    timer = setTimeout(load, 250);
  }});
  const choose = (name) => (value) => { search[name] = value; load(); };
  drawMove();
  yardPage({title: "Inventory", here: "#/inventory", under: el("div", {class: "finder"}, el("label", {class: "search"}, icon("search", 20), text),
    el("div", {class: "row"}, selectBox("Show", Object.entries(SHOWN).map(([key, [name]]) => [key, name]), search.shown, choose("shown")),
      selectBox("Zone", [["", "All zones"], ...zones.map((zone) => [zone.id, zone.name])], search.zone, choose("zone")), selectBox("Order", Object.entries(SORTED), search.sort, choose("sort"))))},
  wanted === "weak" ? el("p", {class: "note"}, "These logs have no good photo of both ends. Open one and add a sharper picture, so that a truck photo can recognise it.") : null,
  error, el("div", {class: "row spread wrap base"}, total, move), list, more, zoneNote(zones, () => inventoryScreen(isCurrent)));
  await load();
}

function logTable(items, box) {
  const cell = (value) => el("td", {class: "number"}, value);
  return el("table", {class: "logs"}, el("thead", {}, el("tr", {}, ...["", "Log", "Status", "Zone", "Species", "Tag", "Diameter", "Girth", "Length", "CFT"].map((name, place) => el("th", {class: place > 5 ? "number" : null}, name)))),
    el("tbody", {}, ...items.map((log) => {
      const href = log.status === "incomplete" ? `#/log/${log.id}/measure` : `#/log/${log.id}`;
      return el("tr", {}, el("td", {class: "face"}, box ? box(log) : cutFace(log.picture, "–")), el("th", {scope: "row"}, el("a", {href, class: "code"}, log.code)), el("td", {}, statusOf(log)), el("td", {}, log.zone || ""), el("td", {}, log.species || ""), el("td", {}, log.tag || ""),
        cell(log.diameter_cm === null ? "" : log.diameter_cm.toFixed(1)), cell(log.girth_cm ?? ""), cell(log.length_m === null ? "" : log.length_m.toFixed(2)), cell(log.cft === null ? "" : cft(log.cft)));
    })));
}

// The zones: where logs lie. A truck that loads from one zone only can be checked best.
function zoneNote(zones, redraw) {
  const error = errorBox();
  const name = el("input", {maxlength: "40", placeholder: "For example North", "aria-label": "Name of the new zone"});
  return el("details", {class: "fold"}, el("summary", {}, `Zones (${zones.length})`), el("p", {class: "muted"}, "Parts of the yard. When a truck loads from one zone only, the app can work out which logs are hidden inside the load."),
    rows(...zones.map((zone) => el("div", {class: "line"}, el("span", {class: "grow"}, zone.name), el("span", {class: "number"}, `${logs(zone.logs)}, ${cft(zone.cft)} CFT`),
      isOffice() && !zone.logs ? act("Close", error, async () => { await yardApi(`/zones/${zone.id}`, {method: "DELETE"}); redraw(); }) : null))),
    el("form", {class: "row", onsubmit: async (event) => { event.preventDefault(); error.textContent = ""; try { await yardSend("POST", "/zones", {name: textFrom(name, "name of the zone")}); redraw(); } catch (problem) { error.textContent = problem.message; } }}, el("div", {class: "grow"}, name), el("button", {}, "Add zone")), error);
}

// ---- One log
const BIOMETRIC = {good: ["sure", "Both ends can be recognised again."], weak: ["open", "One end or both show too little of the wood. Add a sharper picture, taken closer."], none: ["open", "There is no picture to recognise this log by. Add one of each end."]};
const KEPT_NAMES = {diameter_cm: "diameter", girth_cm: "girth", cft: "CFT", length_m: "length", species: "species", tag: "tag", note: "note", zone_id: "zone", looks_like: "looks like", end: "end", same_as: "same as", from_zone: "from", to_zone: "to", session: "loading", log: "log", face: "face", truck: "truck",
  party: "buyer", loaded_at: "loaded", video: "count from the video", hand: "count by hand", complete: "complete", photo: "photo", status: "status", name: "name"};
function keptWords(values) {
  return Object.entries(values || {}).filter(([name]) => KEPT_NAMES[name] && name !== "zone_id").map(([name, value]) => {
    const shown = value === null ? "none" : typeof value === "boolean" ? (value ? "yes" : "no") : typeof value === "number" && !Number.isInteger(value) ? value.toFixed(2) : name === "loaded_at" ? clock(value) : value;
    return `${KEPT_NAMES[name]} ${shown}`;
  }).join(", ");
}
const HAPPENED = {verified: "Recognised on a truck", "loaded inferred": "Probably loaded", "loading observed": "Seen being loaded", review: "Needs review", available: "In the yard again", dispatched: "Left on a truck", returned: "Came back", moved: "Moved to another zone"};
function historyRows(history) {
  return rows(...history.map((item) => {
    const change = item.before && Object.keys(item.before).length ? `${keptWords(item.before)} became ${keptWords(item.after)}` : keptWords(item.after);
    return el("div", {class: "line slim top"}, el("span", {class: "time"}, clock(item.at)), el("span", {class: "grow stackup"},
      el("span", {}, HAPPENED[item.what] || `${item.what[0].toUpperCase()}${item.what.slice(1)}`, item.basis === "inferred" ? " (worked out, not seen)" : ""), change ? el("span", {class: "muted small"}, change) : null, item.reason ? el("span", {class: "small"}, `“${item.reason}”`) : null), el("span", {class: "muted small"}, item.by));
  }));
}

const figureRow = (name, value, note = null) => el("tr", {}, el("th", {scope: "row"}, name, note ? el("small", {}, note) : null), el("td", {}, value));
const RULE_NOTE = "The way the diameter is chosen has not been confirmed by the business yet, so these figures are provisional.";
function logFigures(log) {
  const end = log.chosen_end ? `the smaller end, ${log.chosen_end}` : "average of both ends";
  return [el("table", {class: "plain figures-of"}, el("tbody", {}, figureRow("Diameter that counts", centimetres(log.diameter_cm), end), figureRow("Girth", `${log.girth_cm} cm`), figureRow("Length", metres(log.length_m)), figureRow("Volume", el("strong", {class: "large-number"}, `${cft(log.cft)} CFT`), `${log.icbm.toFixed(4)} CBM`))),
    log.rule_confirmed ? null : el("p", {class: "muted small"}, RULE_NOTE)].filter(Boolean);
}

async function logScreen(isCurrent, id) {
  const [log, {zones}] = await Promise.all([yardApi(`/logs/${id}`), yardSettings()]);
  if (!isCurrent()) return;
  if (log.status === "incomplete") { location.replace(`#/log/${id}/measure`); return; }
  drawLog(isCurrent, log, zones);
}

function drawLog(isCurrent, log, zones, problem = "") {
  const error = errorBox();
  error.textContent = problem;
  const path = `/logs/${log.id}`;
  const here = !["dispatched", "delivered", "void"].includes(log.status);
  const update = (next, problem = "") => { if (isCurrent()) drawLog(isCurrent, next, zones, problem); };
  const [kind, words] = BIOMETRIC[log.biometric];
  const endPart = (name) => {
    const {accepted} = log.ends[name];
    if (!accepted) return null;
    const {size} = accepted;
    const photo = accepted.photo_id && accepted.photo_size && accepted.outline.length ? drawing(yardPhoto(accepted.photo_id), accepted.photo_size, around([...accepted.outline, ...accepted.markers.flatMap((marker) => marker.corners)], accepted.photo_size), `End ${name} with its outline`, ...outlineShapes(accepted)).svg : null;
    const how = accepted.source === "tape" ? "Measured with a tape" : {drawn: "Outline drawn by hand", tapped: "Outlined after a tap", found: "Outlined by the app"}[accepted.outlined_by];
    return el("article", {class: "endpart"}, photo ? el("div", {class: "seen"}, photo) : null, el("h3", {}, `End ${name}: ${centimetres(accepted.diameter_cm)}`),
      el("p", {class: "muted small"}, accepted.source === "tape" ? "" : `Circle of the same area ${size.area_cm.toFixed(1)}, by tape ${size.tape_cm.toFixed(1)}, narrowest ${size.narrowest_cm.toFixed(1)}, widest ${size.widest_cm.toFixed(1)} cm. `, `${how}. By ${accepted.by}, ${clock(accepted.at)}.`,
        accepted.error_cm ? ` Give or take ${accepted.error_cm.toFixed(1)} cm from the marker and the outline.` : ""), accepted.reason ? el("p", {class: "small"}, `“${accepted.reason}”`) : null,
      here ? el("a", {href: `#/log/${log.id}/again/${name}`}, `Measure end ${name} again`) : null);
  };
  const add = (name) => filePicker(`End ${name}`, {accept: "image/*", capture: "environment"}, async (file) => {
    error.textContent = "";
    try { update(await sendFile(`/yard${path}/views`, file, "photo", {end: name})); toast("Picture added"); } catch (problem) { error.textContent = problem.message; }
  }, null);
  const side = filePicker("Bark (on trial)", {accept: "image/*", capture: "environment"}, async (file) => {
    error.textContent = "";
    try { update(await sendFile(`/yard${path}/sides`, file, "photo")); toast("Picture added"); } catch (problem) { error.textContent = problem.message; }
  }, null);
  const cancel = act("Cancel this log", error, async () => {
    const same = el("input", {maxlength: "40", placeholder: "Only if it was registered twice", autocapitalize: "characters"});
    const reason = await askWhy({title: `Cancel ${log.code}?`, hint: "It leaves the stock but keeps its number and its history.", usual: ["Registered twice", "Entered by mistake"], button: "Cancel the log", fields: [el("label", {}, "The same log as", same)]});
    if (reason) update(await yardSend("POST", `${path}/void`, {reason, same_as: same.value.trim() || null}));
  }, "plain attention");
  const facts = el("table", {class: "plain"}, el("tbody", {}, figureRow("Status", statusOf(log)), log.truck ? figureRow("Truck", el("a", {href: `#/loading/${log.session_id}`}, plateTag(log.truck))) : null, here || !log.truck ? figureRow("Zone", log.zone || "None") : null, figureRow("Species", log.species || "Not given"), figureRow("Tag", log.tag || "None"), log.note ? figureRow("Note", log.note) : null));
  const main = [log.status === "void" ? el("p", {class: "note"}, "This log was cancelled. It is kept for the history only.") : null, logStrip(log), error, el("div", {class: "sides even"}, el("div", {}, ...logFigures(log)), el("div", {}, facts, here ? el("button", {type: "button", onclick: () => changeLog(log, zones, update)}, "Change these") : null)),
    section("Recognising it again", el("p", {}, sign(kind, words)), here ? el("div", {class: "row wrap"}, el("span", {}, "Add a picture of"), ...add("A"), ...add("B"), ...side) : null,
      log.more_faces.length ? el("div", {class: "row wrap"}, ...log.more_faces.map((face) => el("figure", {class: "extra"}, cutFace(face.picture, "–", face.surface), el("figcaption", {class: "small muted"}, face.surface === "side" ? "Bark" : `End ${face.end}`)))) : null),
    section("How it was measured", el("div", {class: "sides even"}, endPart("A"), endPart("B")))];
  yardPage({title: log.code, back: "#/inventory", heading: el("h1", {class: "code"}, log.code), sub: el("span", {class: "sub"}, log.status_name)}, ...main, section("History", historyRows(log.history)), here && isOffice() ? el("div", {}, cancel) : null);
}

function changeLog(log, zones, done) {
  const length = el("input", {...DIGITS, inputmode: "decimal", value: String(log.length_m)});
  const species = el("input", {maxlength: "60", value: log.species || ""}), tag = el("input", {maxlength: "40", value: log.tag || ""}), note = el("input", {maxlength: "500", value: log.note || ""}), reason = el("input", {maxlength: "500", placeholder: "Needed when the length changes"});
  let zone = log.zone_id;
  const error = errorBox();
  const save = el("button", {class: "grow primary"}, "Save");
  const run = working(save, error, async () => {
    const next = await yardSend("PATCH", `/logs/${log.id}`, {version: log.version, length_m: lengthFrom(length), species: species.value, tag: tag.value, note: note.value, ...(zone ? {zone_id: Number(zone)} : {}), reason: reason.value || null})
      .catch(async (problem) => {
        if (problem.code !== "changed_meanwhile") throw problem;
        done(await yardApi(`/logs/${log.id}`), problem.message);  // someone was quicker: show how it is now
      });
    dialog.close();
    if (!next) return;
    done(next);
    toast("Saved");
  });
  const dialog = el("dialog", {class: "ask"}, el("form", {class: "stackup wide", onsubmit: (event) => { event.preventDefault(); run(); }}, el("h2", {}, `Change ${log.code}`), el("label", {}, "Length in metres", length), el("label", {}, "Why the length changes", reason),
    el("label", {}, "Zone", selectBox("Zone", [["", "None"], ...zones.map((one) => [one.id, one.name])], zone ?? "", (value) => { zone = value; })), el("label", {}, "Species", species), el("label", {}, "Tag, if it has one", tag), el("label", {}, "Note", note), error,
    el("div", {class: "row"}, el("button", {type: "button", class: "grow", onclick: () => dialog.close()}, "Go back"), save)));
  dialog.addEventListener("close", () => dialog.remove());
  document.body.append(dialog);
  dialog.showModal();
}

// ---- Reports, for the office
async function reportsScreen(isCurrent) {
  const names = await yardApi("/reports");
  if (!isCurrent()) return;
  const month = new Date(Date.now() - 30 * 86400000);
  const since = el("input", {type: "date", value: `${month.getFullYear()}-${String(month.getMonth() + 1).padStart(2, "0")}-${String(month.getDate()).padStart(2, "0")}`});
  const WHAT = {inventory: "Every log in the yard now, with the sum in CFT", measurements: "Every attempt, accepted or refused, with all sizes", corrections: "Who changed or decided what, and why", movements: "Where each log came from and went",
    recognition: "Every log end found on a truck, and what it was taken for", loadings: "Trucks with confirmed and provisional CFT", exceptions: "What waits for a person now"};
  const link = (name, kind, text) => el("a", {class: "button", href: "#", onclick: (event) => { event.currentTarget.href = `/yard/reports/${name}.${kind}?since=${since.value || "2000-01-01"}`; }, download: ""}, text);
  yardPage({title: "Reports", here: "#/reports"}, el("label", {class: "short"}, "From this day on", since), el("p", {class: "muted small"}, "The day counts for reports that grow. Logs in the yard and open questions are always as of now."),
    rows(...Object.entries(names).map(([name, title]) => el("div", {class: "line"}, el("span", {class: "grow stackup"}, el("strong", {}, title), el("span", {class: "muted small"}, WHAT[name] || "")), link(name, "xlsx", "Excel"), link(name, "csv", "CSV")))));
}
