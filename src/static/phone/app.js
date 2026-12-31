// The shared parts of all screens, the routes, and the screens of a consignment counted by photo: loads, new load, stack photos,
// marks, log sheet, log length. office.js lays those out for a computer. The yard has its own files: yard.js, measure.js, dispatch.js.
// Text from people or files only ever goes in as text (el, below), never as HTML.
"use strict";

const screen = document.getElementById("screen");
const JSON_HEADERS = {"Content-Type": "application/json"};
const limits = {};  // megabytes, from /health
const photoState = new Map();  // "load/stack" -> {busy} | {problem, session} while a photo is being counted
const wide = matchMedia("(min-width: 1000px)");
const filter = {text: "", kind: "all"};  // kept while moving between screens
let visit = 0;  // goes up on every change of screen, so a late answer cannot draw over a newer one
let unsaved = false;  // marks changed but not saved
let onResize = null;  // set by the screen that shows a photo
let onLoadChanged = null;  // set by a screen of one load: called when one of its photos has been counted
let onLeave = null;  // set by a screen that has something to stop or to keep when it is left

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "value" || key === "disabled" || key === "hidden") node[key] = value;
    else if (value !== null && value !== undefined && value !== false) node.setAttribute(key, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

function svgEl(tag, props = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(props)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

async function api(url, options) {
  let response;
  try { response = await fetch(url, options); }
  catch { throw Object.assign(new Error("The computer did not answer. Check the connection and try again."), {lost: true}); }
  const body = await response.json().catch(() => null);
  if (response.status === 401) {  // the sign-in ended; rings not saved yet stay on the screen
    session = null;
    if (unsaved) throw new Error("You are signed out. Sign in again in another tab, then save.");
    route();
  }
  if (!response.ok) {
    const detail = body && body.detail;
    throw Object.assign(new Error(typeof detail === "string" ? detail : `That did not work (error ${response.status}).`), {code: body && body.code, status: response.status});
  }
  return body;
}
const send = (method, url, data) => api(url, {method, headers: JSON_HEADERS, body: JSON.stringify(data)});
const loadUrl = (id) => `/loads/${encodeURIComponent(id)}`;
const logs = (n) => `${n} ${n === 1 ? "log" : "logs"}`;
const go = (hash) => { if (location.hash === hash) route(); else location.hash = hash; };

const ICONS = {
  back: "M15 5l-7 7 7 7", next: "M9 5l7 7-7 7", home: "M4 11l8-7 8 7v9h-5v-6H9v6H4z", scan: "M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0",
  ends: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M16.5 12a4.5 4.5 0 1 1-9 0 4.5 4.5 0 0 1 9 0M12 12v.1", plus: "M12 5v14M5 12h14", check: "M5 12.5l4.5 4.5L19 7.5", down: "M12 4v11M7 11l5 5 5-5M5 20h14",
  truck: "M2 6h12v11H2zM14 10h4l4 4v3h-8M8 18a2 2 0 1 1-4 0 2 2 0 0 1 4 0M20 18a2 2 0 1 1-4 0 2 2 0 0 1 4 0",
  person: "M16 8a4 4 0 1 1-8 0 4 4 0 0 1 8 0M4 21c0-4 3.5-6.5 8-6.5s8 2.5 8 6.5",
  tools: "M4 7h10M18 7h2M4 17h2M10 17h10M18 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0M10 17a2 2 0 1 1-4 0 2 2 0 0 1 4 0",
  search: "M17 11a6 6 0 1 1-12 0 6 6 0 0 1 12 0M20 20l-4.5-4.5",
  camera: "M3 8h4l2-3h6l2 3h4v11H3zM15.5 13a3.5 3.5 0 1 1-7 0 3.5 3.5 0 0 1 7 0",
  warn: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7.5v5M12 16v.2", sheet: "M5 3h9l5 5v13H5zM9 12h6M9 16h6",
  tag: "M3 4h9l9 9-8 8-10-10zM9.3 9a1.3 1.3 0 1 1-2.6 0 1.3 1.3 0 0 1 2.6 0", video: "M3 6h12v12H3zM15 11l6-4v10l-6-4",
  live: "M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0M6 6a8.5 8.5 0 0 0 0 12M18 6a8.5 8.5 0 0 1 0 12",
};
const icon = (name, size = 22) => svgEl("svg", {width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
  "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true"}, svgEl("path", {d: ICONS[name]}));
const logo = () => el("img", {src: "/phone/icon.svg", alt: "", width: 28, height: 28});
const plateTag = (text, tag = "span") => el(tag, {class: "plate"}, text);

const STEPS = ["Photos", "Marks", "Log sheet", "Sign off"];
const STEP_OF = {photos: 0, marks: 1, sizes: 2, differs: 2, details: 2, ready: 3, signed: 4};
function stepBar(stage) {
  const now = STEP_OF[stage];
  return el("ol", {class: "steps", "aria-label": "Progress of this consignment"}, ...STEPS.map((name, index) =>
    el("li", {class: index < now ? "done" : index === now ? "now" : null, "aria-current": index === now ? "step" : null}, name)));
}

function header(title, sub, back, stage) {
  return el("header", {},
    el("div", {class: "row"}, el("a", {class: "back", href: back, "aria-label": "Back"}, icon("back", 24)),
      el("div", {class: "grow row spread"}, typeof title === "string" ? el("h1", {}, title) : title, el("span", {class: typeof sub === "string" ? "sub cut" : "sub"}, sub))),
    stage ? stepBar(stage) : null);
}

function show(title, ...nodes) {
  document.title = title;
  screen.replaceChildren(...nodes.filter(Boolean));
}

let toastTimer = 0;
function toast(text) {
  const box = document.getElementById("toast");
  box.textContent = text;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.textContent = ""; }, 3500);
}

// Runs a button's work: no double taps, and a failure is said next to the button.
function working(button, box, work) {
  return async () => {
    button.disabled = true;
    box.textContent = "";
    try { await work(); }
    catch (error) { box.textContent = error.message; }
    finally { button.disabled = false; }
  };
}
// Not type="number": its small arrows and the mouse wheel can change a count without anyone noticing.
const DIGITS = {type: "text", inputmode: "numeric", autocomplete: "off", onfocus: (event) => event.target.select()};
function lengthFrom(input) {
  const value = Number(input.value.trim().replace(",", "."));
  if (!(value >= 0.3 && value <= 30)) throw new Error("The log length must be in metres, from 0.3 to 30.");
  return value;
}
// The usual lengths and the one filled in for a new load, from the settings. One bad answer is asked for again.
let usualAnswer = null;
const usualLengths = () => (usualAnswer = usualAnswer || api("/log-lengths").catch(() => { usualAnswer = null; return {usual_m: [], default_m: null}; }));
const metres = (value) => `${value.toFixed(2)} m`;
const LENGTH_FROM = {preset: "usual length", typed: "typed", measured: "from the side photo"};
// A button for each usual length, when there is a choice.
function lengthButtons(onPick, always = false) {
  const row = el("div", {class: "row wrap chips"});
  row.hidden = true;
  usualLengths().then(({usual_m: usual}) => {
    row.hidden = usual.length < (always ? 1 : 2);
    row.replaceChildren(...usual.map((value) => el("button", {type: "button", onclick: () => onPick(value)}, metres(value))));
  });
  return row;
}
function textFrom(input, name) {
  if (!input.value.trim()) { input.focus(); throw new Error(`Enter the ${name}.`); }
  return input.value;
}
function girthFrom(input) {
  const value = Number(input.value.trim());
  if (!Number.isInteger(value) || value < 10 || value > 500) throw new Error("Type the girth in whole centimetres, from 10 to 500.");
  return value;
}
// The CFT of some rings, by the same rules as the server (src/log_sheet.py): girth in whole cm, middle size for rings a person added.
function volumeOf(marks, scale, length, factor, own = []) {
  const sizes = marks.filter((mark) => mark.source === "detected" && mark.diameter_px).map((mark) => mark.diameter_px).sort((a, b) => a - b);
  if (!scale || !length || !sizes.length) return null;
  const half = sizes.length >> 1;
  const middle = sizes.length % 2 ? sizes[half] : (sizes[half - 1] + sizes[half]) / 2;
  return marks.reduce((sum, mark) => {
    const girth = Math.floor(Math.PI * (mark.source === "detected" && mark.diameter_px || middle) * scale + 0.5);
    const other = own.find((log) => Math.hypot(log.x - mark.x, log.y - mark.y) < 0.01);
    return sum + girth * girth * (other ? other.length_m : length) / 160000 * 35.315 * factor;
  }, 0);
}
// What went wrong. It may stand far from the button that was tapped, so it comes into view by itself.
function errorBox() {
  const box = el("div", {class: "error", role: "alert"});
  new MutationObserver(() => {
    const {top, bottom} = box.getBoundingClientRect();
    if (box.textContent && !box.closest("footer") && (top < 0 || bottom > innerHeight - 90)) box.scrollIntoView({block: "center"});  // 90: the bar at the bottom of a phone
  }).observe(box, {childList: true});
  return box;
}

// A file button: the input is only visually hidden, so it still works from the keyboard.
function filePicker(content, attributes, onFile, kind = "grow") {
  const input = el("input", {type: "file", ...attributes});
  const button = el("button", {type: "button", class: kind, onclick: () => input.click()}, ...[content].flat());
  input.tabIndex = -1;
  input.addEventListener("change", () => { if (input.files.length) onFile(input.files[0]); input.value = ""; });
  return [button, input];
}

const bar = (part, kind) => el("span", {class: `bar ${kind}`}, el("i", {style: `width:${Math.max(0, Math.min(1, part)) * 100}%`}));

// The small picture of a stack; a drawn truck stands in when there is no photo.
function picture(address, kind) {
  const empty = () => el("span", {class: `picture none ${kind}`}, icon("truck", 30));
  if (!address) return empty();
  const box = el("span", {class: `picture ${kind}`});
  box.append(el("img", {src: address, alt: "", onerror: () => box.replaceWith(empty())}));
  return box;
}

// ---- What a load in the list looks like, on both screens
const KIND_OF = {photos: "loading", marks: "check", sizes: "check", differs: "check", details: "check", ready: "check", signed: "signed"};
const isToday = (load) => new Date(load.created_at).toDateString() === new Date().toDateString();
function summary(load) {
  const {check} = load;
  // Older loads, whose photos show the whole stack so far, are followed set by set on a page of their own.
  if (load.photo_scope !== "set_only") {
    return {kind: "other", tone: "photos", label: "Older load", href: `#/old/${load.load_id}`, text: `${load.sets} ${load.sets === 1 ? "set" : "sets"}`, part: 0, first: null};
  }
  const counted = check.stacks.reduce((sum, stack) => sum + (stack.count ?? stack.photo_count ?? 0), 0);
  const done = check.stacks.filter((stack) => stack.photo_count !== null).length;
  return {
    kind: KIND_OF[check.stage], tone: check.stage, label: check.label,
    href: `#/load/${load.load_id}${["sizes", "differs", "details", "ready", "signed"].includes(check.stage) ? "/result" : ""}`,
    text: check.total === null ? `${logs(counted)} so far` : logs(check.total), volume: check.cft === null ? null : `${cft(check.cft)} CFT`,
    part: done / (check.stacks.length || 1),
    first: Object.values(load.pictures)[0] || null,
  };
}
const FILTERS = [["all", "All"], ["check", "To check"], ["loading", "Loading"], ["signed", "Signed off"]];
const squash = (text) => text.toLowerCase().replace(/[\s-]/g, "");
const matching = (loads) => loads.filter((load) => squash(load.plate + load.party).includes(squash(filter.text))
  && (filter.kind === "all" || summary(load).kind === filter.kind));
function filterBar(loads, draw) {
  const buttons = FILTERS.map(([kind, name]) => el("button", {type: "button", "aria-pressed": String(filter.kind === kind), onclick: () => {
    filter.kind = kind;
    buttons.forEach((button, index) => button.setAttribute("aria-pressed", String(FILTERS[index][0] === kind)));
    draw();
  }}, `${name} ${kind === "all" ? loads.length : loads.filter((load) => summary(load).kind === kind).length}`));
  return el("div", {class: "filters", role: "group", "aria-label": "Show"}, ...buttons);
}
const searchBox = (draw) => el("label", {class: "search"}, icon("search", 20), el("input", {type: "search", value: filter.text,
  placeholder: "Truck number or party", "aria-label": "Find a truck by number or party", oninput: (event) => { filter.text = event.target.value; draw(); }}));
const nothingFound = (loads) => el("p", {class: "muted empty"}, loads.length ? "No truck matches. Check the number, or start a new consignment."
  : "No consignments yet. Start one when the truck is ready.");

// ---- 1. Loads
async function loadsScreen(isCurrent) {
  const {loads} = await api("/loads");
  if (!isCurrent()) return;
  const list = el("main", {class: "list"});
  function card(load) {
    const {tone, label, href, text, volume, part, first} = summary(load);
    return el("a", {class: "card load", href}, picture(first, "thumb"),
      el("span", {class: "grow stackup"}, el("span", {}, plateTag(load.plate)),
        el("span", {class: "row spread muted"}, el("span", {class: "cut"}, load.party || "No party given"), el("span", {class: `tag ${tone}`}, label)),
        el("span", {class: "small"}, volume ? `${text}, ${volume}` : text), bar(part, tone)));
  }
  function draw() {
    const rows = matching(loads);
    const groups = [["Today", rows.filter(isToday)], ["Earlier", rows.filter((load) => !isToday(load))]];
    list.replaceChildren(...groups.filter(([, items]) => items.length)
      .flatMap(([name, items]) => [el("h2", {class: "group"}, name), ...items.map(card)]));
    if (!rows.length) list.append(nothingFound(loads));
  }
  draw();
  show("Consignments",
    el("header", {}, el("div", {class: "row"}, el("a", {class: "back", href: "#/dispatch", "aria-label": "Back"}, icon("back", 24)), el("h1", {class: "grow"}, "Consignments by photo"),
      isOffice() ? el("a", {class: "back right", href: "#/tools", "aria-label": "Tools"}, icon("tools", 24)) : null), searchBox(draw), filterBar(loads, draw)),
    list, el("footer", {}, el("a", {class: "button primary", href: "#/new"}, icon("plus"), "New consignment")));
}

// ---- 2. New load
const MAX_STACKS = 200;  // as MAX_SETS in loads.py: only there to stop a slip of the finger
function truckDrawing(stacks) {
  const cab = svgEl("svg", {width: 52, height: 66, viewBox: "0 0 52 66"});
  for (const [d, fill] of [["M4 56V26L14 8H48V56Z", "#8e2f22"], ["M11 28L18 14H34V28Z", "#f1f6f8"], ["M4 44h8v6H4z", "#f7c81e"], ["M44 50h8v6h-8z", "#3b2a20"],
    ["M28.5 57a8.5 8.5 0 1 1-17 0 8.5 8.5 0 0 1 17 0", "#22261f"], ["M23.5 57a3.5 3.5 0 1 1-7 0 3.5 3.5 0 0 1 7 0", "#b9c2bb"]]) cab.append(svgEl("path", {d, fill}));
  return el("div", {class: "truck", "aria-hidden": "true"}, cab,
    el("div", {class: "grow"}, el("div", {class: "bed"}, ...Array.from({length: stacks}, () => el("i"))), el("div", {class: "wheels"}, el("i"), el("i"))));
}
// The form's fields and its save button; the phone and the office place them differently.
function newLoadForm(saveText, drawTruck) {
  const plate = el("input", {class: "plate", required: "", maxlength: "20", placeholder: "TN 00 AB 1234", autocapitalize: "characters", autocomplete: "off"});
  const party = el("input", {required: "", maxlength: "60", placeholder: "Who the timber is for", autocomplete: "off"});
  const number = el("input", {...DIGITS, required: "", maxlength: "3", value: "1", "aria-label": "Stacks on the truck"});
  const truck = el("div", {}, drawTruck ? truckDrawing(1) : null);
  const typed = () => (/^\d+$/.test(number.value.trim()) ? Number(number.value) : 0);
  const redraw = () => { if (drawTruck && typed()) truck.replaceChildren(truckDrawing(Math.min(typed(), 12))); };  // more would be too thin to see
  const step = (by) => { number.value = String(Math.min(MAX_STACKS, Math.max(1, typed() + by))); redraw(); };
  number.addEventListener("input", redraw);
  const grade = el("input", {required: "", maxlength: "30", placeholder: "For example K", autocomplete: "off"});
  const length = el("input", {...DIGITS, inputmode: "decimal", required: "", placeholder: "3.8"});
  usualLengths().then(({default_m: usual}) => { if (usual && !length.value) length.value = String(usual); });
  const error = errorBox();
  const save = el("button", {class: "primary"}, saveText);
  const submit = working(save, error, async () => {
    textFrom(party, "party");  // a space is enough for the browser, but not for the sheet
    textFrom(grade, "grade");
    const stacks = typed();
    if (stacks < 1 || stacks > MAX_STACKS) { number.focus(); throw new Error(`Enter the number of stacks, from 1 to ${MAX_STACKS}.`); }
    const created = await send("POST", "/loads", {plate: plate.value.toUpperCase(), party: party.value, grade: grade.value,
      length_m: lengthFrom(length), stacks, photo_scope: "set_only"});
    go(`#/load/${created.load_id}`);
  });
  const fields = [el("label", {}, "Truck number", plate), el("label", {}, "Party", party),
    el("div", {class: "row"}, el("label", {class: "grow"}, "Grade", grade), el("label", {class: "grow"}, "Log length in metres", length)),
    lengthButtons((value) => { length.value = String(value); }),
    el("div", {class: "row spread"},
      el("div", {}, el("div", {class: "strong small"}, "Stacks on the truck"), el("div", {class: "muted small"}, "One photo for each")),
      el("div", {class: "row stepper"},
        el("button", {type: "button", "aria-label": "One stack fewer", onclick: () => step(-1)}, "−"), number,
        el("button", {type: "button", "aria-label": "One stack more", onclick: () => step(1)}, "+"))),
    drawTruck ? truck : null].filter(Boolean);
  return {fields, error, save, onsubmit: (event) => { event.preventDefault(); submit(); }};
}
function newScreen() {
  const form = newLoadForm("Continue to photos", true);
  show("New consignment", header("New consignment", "", "#/consignments"), el("form", {class: "contents", onsubmit: form.onsubmit},
    el("main", {}, ...form.fields), el("footer", {}, form.error, form.save)));
}

// ---- 3. Stack photos
async function upload(id, index, file) {
  const key = `${id}/${index}`;
  // By address: the phone's camera may be open, or another screen showing, while a photo is counted.
  const changed = () => { if (location.hash.startsWith(`#/load/${id}`) && onLoadChanged) onLoadChanged(index); };
  photoState.set(key, {busy: true});
  changed();
  try {
    if (limits.photo && file.size > limits.photo * 1024 * 1024) {
      throw new Error(`This photo is too large (${Math.ceil(file.size / 1048576)} MB). The limit is ${limits.photo} MB.`);
    }
    const body = new FormData();
    body.append("file", file);
    const data = await api(`/analyze/rear-image?load_id=${encodeURIComponent(id)}&set_index=${index}`, {method: "POST", body});
    const mayUse = !data.metadata.stack_rejected && !data.load.same_as_set && data.total_count > 0;
    const problem = data.metadata.stack_rejected
      ? "This does not look like the back of a stack. Stand behind the truck, with the log ends facing the camera, and take it again."
      : data.load.same_as_set ? `This is the same photo as stack ${data.load.same_as_set}. Take the photo of stack ${index}.` : data.load.message;
    photoState.set(key, data.load.attached ? {} : {problem, session: mayUse ? data.session_id : null});
  } catch (problem) {
    photoState.set(key, {problem: problem.message});
  }
  changed();
}
const photoStatus = (load, stack) => photoState.get(`${load.load_id}/${stack.index}`) || {};
function stackTag(load, stack) {
  const state = photoStatus(load, stack);
  const [kind, text] = state.busy ? ["photos", "Counting"]
    : state.problem ? ["differs", stack.photo_count !== null ? "New photo not used" : "Photo not used"]
      : stack.size_problem ? ["differs", `${logs(stack.count)}, no sizes`]
        : stack.count !== null ? ["ready", `${logs(stack.count)}, ${stack.cft === null ? "checked" : "measured"}`]
          : stack.photo_count !== null ? ["differs", `${stack.photo_count} found, not checked`] : ["none", "No photo yet"];
  return el("span", {class: `tag ${kind}`}, text);
}
// What is wrong with a stack's photo, and the buttons to take or choose one.
function photoControls(load, stack, error) {
  const id = load.load_id;
  const state = photoStatus(load, stack);
  if (state.busy) return [el("div", {class: "busy", role: "status"}, "Counting the logs. You can go on with the next stack.")];
  const nodes = [];
  if (state.problem) nodes.push(el("div", {class: "warn", role: "alert"}, state.problem));
  const has = stack.photo_count !== null;
  const {photo} = load.sets.find((item) => item.index === stack.index);
  const retakes = has && !stack.photo_checked ? photo.checks.filter((check) => check.severity === "retake") : [];
  if (retakes.length) {
    nodes.push(el("div", {class: "warn"}, `${retakes.map((check) => check.message).join(" ")} If the truck has left, check the marks with extra care instead.`));
  }
  if (load.signed) return nodes;
  if (state.session) {
    const use = el("button", {type: "button"}, "These are log ends: use this photo");
    use.addEventListener("click", working(use, error, async () => {
      await send("PUT", `${loadUrl(id)}/sets/${stack.index}/photo`, {session_id: state.session});
      photoState.delete(`${id}/${stack.index}`);
      onLoadChanged(stack.index);
    }));
    nodes.push(use);
  }
  const pick = (file) => upload(id, stack.index, file);
  nodes.push(el("div", {class: "row"},
    ...filePicker([icon("camera"), has ? "Take it again" : "Take photo"], {accept: "image/*", capture: "environment"}, pick, has ? "grow camera" : "primary grow camera"),
    ...filePicker(has ? "Use another photo" : "Choose a photo", {accept: "image/*"}, pick)));
  return nodes;
}
// Buttons that add a stack, or remove the last one while it is empty.
function stackButtons(load, error, done) {
  if (load.signed) return [];
  const last = load.check.stacks.at(-1);
  const lastEmpty = last && last.photo_count === null && last.truck_count === null && !photoStatus(load, last).busy;
  const change = (text, method, path) => {
    const button = el("button", {type: "button", class: "grow"}, text);
    button.addEventListener("click", working(button, error, async () => done(await api(loadUrl(load.load_id) + path, {method}))));
    return button;
  };
  return [change("Add a stack", "POST", "/sets"),
    lastEmpty && load.check.stacks.length > 1 ? change(`Remove stack ${last.index}`, "DELETE", `/sets/${last.index}`) : null];
}
async function photosScreen(isCurrent, id) {
  const load = await api(loadUrl(id));
  if (!isCurrent()) return;
  const signed = Boolean(load.signed);
  const error = errorBox();
  const here = () => { if (location.hash === `#/load/${id}`) route(); };
  onLoadChanged = here;
  const cards = load.check.stacks.map((stack) => {
    const has = stack.photo_count !== null;
    const busy = photoStatus(load, stack).busy;
    return el("section", {class: "card stack"},
      el("div", {class: "row"}, has ? picture(load.pictures[stack.index], "thumb") : el("span", {class: "picture none thumb"}, icon("camera", 26)),
        el("div", {class: "stackup start"}, el("h2", {}, `Stack ${stack.index}`), stackTag(load, stack))),
      has && !busy ? el("a", {class: stack.photo_checked || signed ? "button" : "button primary", href: `#/load/${id}/stack/${stack.index}`},
        stack.photo_checked ? "See the marks" : "Check the marks") : null,
      ...photoControls(load, stack, error));
  });
  const all = load.check.stacks;
  const done = all.filter((stack) => stack.photo_count !== null).length;
  show(`${load.plate}: photos`,
    header(plateTag(load.plate, "h1"), load.party, "#/consignments", load.check.stage),
    el("main", {}, signed ? null : el("p", {class: "muted"}, "Hold the size board level with the log ends, stand facing them, and take one photo per stack. ",
      el("a", {href: "/size-board.pdf", target: "_blank"}, "Print a size board")),
      ...cards, el("div", {class: "row"}, ...stackButtons(load, error, here)), error),
    el("footer", {}, el("div", {class: "row small"}, bar(done / (all.length || 1), "ready"), el("span", {}, `${done} of ${all.length} photographed`)),
      el("a", {class: load.check.total !== null ? "button primary" : "button", href: `#/load/${id}/result`}, "See the log sheet")));
}

// Three views of a photo with rings: the stack filling the screen, twice as close, and the whole photo. ``at``: open close to this point.
function photoView(frame, svg, data, typical, at = null) {
  let view = 0;
  const box = (() => {
    if (!data.marks.length) return {x: 0, y: 0, width: data.width, height: data.height};
    const edge = (axis, sign) => data.marks.map((mark) => mark[axis] + sign * (mark.diameter_px || typical));
    const x = Math.max(0, Math.min(...edge("x", -1)));
    const y = Math.max(0, Math.min(...edge("y", -1)));
    return {x, y, width: Math.min(data.width, Math.max(...edge("x", 1))) - x, height: Math.min(data.height, Math.max(...edge("y", 1))) - y};
  })();
  const scaleNow = () => {
    const fit = ({width, height}) => Math.min(frame.clientWidth / width, frame.clientHeight / height);
    return view === 2 ? fit(data) : fit(box) * (view === 1 ? 2 : 1);
  };
  let middle = [box.x + box.width / 2, box.y + box.height / 2];  // photo point to keep in the middle
  if (at) [view, middle] = [1, at];
  function size() {
    const scale = scaleNow();
    svg.setAttribute("width", Math.floor(data.width * scale));
    svg.setAttribute("height", Math.floor(data.height * scale));
    frame.scrollLeft = middle[0] * scale - frame.clientWidth / 2;
    frame.scrollTop = middle[1] * scale - frame.clientHeight / 2;
    zoom.textContent = ["Closer", "Whole photo", "Zoom to stack"][view];
  }
  const zoom = el("button", {type: "button", class: "zoom", onclick: () => {
    if (view === 0) {
      const scale = scaleNow();
      middle = [(frame.scrollLeft + frame.clientWidth / 2) / scale, (frame.scrollTop + frame.clientHeight / 2) / scale];
    } else {
      middle = [box.x + box.width / 2, box.y + box.height / 2];
    }
    view = (view + 1) % 3;
    size();
  }});
  return {zoom, size};
}

// ---- 4. Check the marks
// The photo with its rings, and the count, message and buttons that go with it.
// ``picked``: the number of a log of this stack to point out, as on the log sheet.
function markEditor(load, stack, data, onSaved, onSized, picked = null) {
  const signed = Boolean(load.signed);
  let onTruck = stack.truck_count;
  let {scale, taped} = data;
  let choosing = null;  // what to do with the next log tapped, instead of adding or removing its ring
  const typical = data.typical_diameter_px || Math.min(data.width, data.height) * 0.07;
  let marks = data.marks.map((mark) => ({...mark}));

  const row = picked === null ? null : load.sheet.rows.find((item) => item.stack === stack.index && item.stack_log === picked && item.x !== null);
  const isPicked = (mark) => row && !mark.removed && Math.hypot(row.x - mark.x, row.y - mark.y) < 0.01;
  const about = row && marks.some(isPicked) ? el("div", {class: "note", role: "status"}, el("strong", {}, `Log ${picked} of stack ${stack.index}: `),
    `girth ${row.girth_cm} cm${row.source === "estimate" ? " (estimated)" : ""}, ${metres(row.length_m)}, ${row.icbm.toFixed(3)} ICBM, ${row.jas_cbm.toFixed(3)} JAS CBM, ${cft(row.cft)} CFT. `,
    row.marked_by === "person" ? "Added by hand." : "Found by the app.") : null;

  const layer = svgEl("g");
  const svg = svgEl("svg", {viewBox: `0 0 ${data.width} ${data.height}`, role: "group", "aria-label": `Photo of stack ${stack.index}`},
    svgEl("image", {href: data.image_url, width: data.width, height: data.height}), layer);
  const frame = el("div", {class: signed ? "photo locked" : "photo"}, svg);
  const count = el("output", {class: "big"});
  const beside = el("span", {class: "muted"});
  const tag = el("span");
  const sizes = el("div", {class: "stackup sizes"});
  const lengths = el("div", {class: "stackup sizes"});
  const message = el("div", {role: "status"});
  const error = errorBox();

  function drawCount() {
    const kept = marks.filter((mark) => !mark.removed);
    const extra = stack.count === null ? 0 : load.sets.find((item) => item.index === stack.index).extra_logs.length;
    const gap = onTruck === null ? null : onTruck - kept.length - extra;
    const volume = volumeOf(kept, scale.cm_per_px, data.length_m, data.factor, data.log_lengths);
    count.textContent = String(kept.length);
    beside.textContent = (kept.length === 1 ? "log" : "logs") + (volume === null ? "" : `, ${cft(volume)} CFT`) + (extra ? `, and ${extra} hidden` : "");
    tag.className = gap === null ? "" : `tag ${gap ? "differs" : "ready"}`;
    tag.textContent = gap === null ? "" : gap ? `${onTruck} on the truck` : "Same as on the truck";
    message.textContent = signed ? "Signed off, so the rings cannot be changed." : !gap ? ""
      : gap > 0 ? "Look for a log with no ring and tap it." : "Look for a ring that is not on a log.";
  }
  function choose(then) {
    drawSize();
    drawLength();
    choosing = then;
    frame.classList.add("choosing");
  }
  function stopChoosing() {
    choosing = null;
    frame.classList.remove("choosing");
  }
  // How long the logs are, and the logs that differ from the rest of the stack.
  function drawLength() {
    stopChoosing();
    const now = data.length_m ? `Length ${metres(data.length_m)}` : "No length yet";
    const others = data.log_lengths.map((own) => el("div", {class: "row spread"}, el("span", {}, `One log of ${metres(own.length_m)}`),
      signed ? null : el("button", {type: "button", class: "plain", "aria-label": `Take back the length of ${metres(own.length_m)}`,
        onclick: (event) => working(event.target, error, () => saveLength(own, null))()}, "Remove")));
    const one = el("button", {type: "button", onclick: () => {
      choose(askLength);
      lengths.replaceChildren(el("div", {class: "note", role: "status"}, "Tap the log that is longer or shorter than the others."), el("button", {type: "button", onclick: drawLength}, "Cancel"));
    }}, "One log has another length");
    lengths.replaceChildren(el("div", {class: "row spread wrap"}, el("span", {class: "muted small"}, now),
      el("a", {href: `#/load/${load.load_id}/stack/${stack.index}/length`}, signed ? "Side photo" : "Change the length")), ...others, ...(signed ? [] : [one]));
  }
  function askLength(mark) {
    const ring = layer.children[marks.indexOf(mark)];
    ring.classList.add("chosen");
    const input = el("input", {...DIGITS, inputmode: "decimal"});
    const save = el("button", {type: "button", class: "primary"}, "Use this length");
    save.addEventListener("click", working(save, error, () => saveLength(mark, lengthFrom(input))));
    lengths.replaceChildren(el("div", {class: "row end"}, el("label", {class: "grow"}, "Length of this log in metres", input), save),
      lengthButtons((value) => { input.value = String(value); }),
      el("button", {type: "button", onclick: () => { ring.classList.remove("chosen"); drawLength(); }}, "Cancel"));
    input.focus();
  }
  async function saveLength({x, y}, value) {
    const url = `${loadUrl(load.load_id)}/sets/${stack.index}`;
    await send("PUT", `${url}/log-length`, {session_id: data.session_id, x, y, length_m: value});
    data.log_lengths = (await api(`${url}/marks`)).log_lengths;  // the rings on the screen stay as they are
    draw();
    drawLength();
    if (onSized) onSized();
  }
  // Where the sizes come from, and the way to get them from one log when there is no size board.
  function drawSize() {
    stopChoosing();
    if (signed) { sizes.replaceChildren(); return; }
    const tape = el("button", {type: "button"}, taped ? "Measure another log" : "Measure one log");
    tape.addEventListener("click", () => {
      choose(askGirth);
      sizes.replaceChildren(el("div", {class: "note", role: "status"}, "Measure around one log with a tape, near the end you see. Then tap that log in the photo."),
        el("button", {type: "button", onclick: drawSize}, "Cancel"));
    });
    if (taped) {
      const back = el("button", {type: "button", class: "plain"}, "Remove");
      back.addEventListener("click", working(back, error, () => saveSize("DELETE")));
      sizes.replaceChildren(el("div", {class: "row spread wrap"}, el("span", {}, `Sizes come from one log of ${taped.girth_cm} cm.`), back), tape);
    } else if (scale.cm_per_px) {
      sizes.replaceChildren(el("div", {class: "muted small"}, scale.source === "camera" ? "Sizes come from the camera setup." : "Sizes come from the size board."));
    } else {
      sizes.replaceChildren(el("div", {class: "warn"}, `${scale.problem}, so the logs can be counted but not measured. Take the photo again with the board, or measure one log.`), tape);
    }
  }
  function askGirth(mark) {
    const ring = layer.children[marks.indexOf(mark)];
    ring.classList.add("chosen");
    const input = el("input", {...DIGITS});
    const save = el("button", {type: "button", class: "primary"}, "Use this size");
    save.addEventListener("click", working(save, error, async () => {
      const girth = girthFrom(input);
      await saveSize("PUT", {session_id: data.session_id, x: mark.x, y: mark.y, girth_cm: girth});
    }));
    const leave = () => { ring.classList.remove("chosen"); drawSize(); };
    sizes.replaceChildren(el("div", {class: "row end"}, el("label", {class: "grow"}, "Girth of this log in cm", input), save),
      el("button", {type: "button", onclick: leave}, "Cancel"));
    input.focus();
  }
  async function saveSize(method, body) {
    const url = `${loadUrl(load.load_id)}/sets/${stack.index}`;
    await (body ? send(method, `${url}/scale`, body) : api(`${url}/scale`, {method}));
    ({scale, taped} = await api(`${url}/marks`));  // the rings on the screen stay as they are
    draw();
    drawSize();
    if (onSized) onSized();
  }
  function draw() {
    drawCount();
    layer.replaceChildren(...marks.map((mark, position) => {
      const text = `Log ${position + 1}, ${mark.removed ? "taken out" : "counted"}`;
      const other = data.log_lengths.some((own) => Math.hypot(own.x - mark.x, own.y - mark.y) < 0.01);
      const ring = svgEl("g", {class: `${mark.source}${mark.removed ? " removed" : other ? " otherlength" : ""}${isPicked(mark) ? " picked" : ""}`, role: "button",
        "aria-pressed": String(!mark.removed), "aria-label": text, ...(signed ? {} : {tabindex: 0})},
      svgEl("circle", {cx: mark.x, cy: mark.y, r: (mark.diameter_px || typical) / 2}));
      ring.addEventListener("keydown", (event) => {
        if (signed || (event.key !== "Enter" && event.key !== " ")) return;
        event.preventDefault();
        toggle(mark);
        const next = layer.children[Math.min(position, layer.children.length - 1)];
        if (next) next.focus();
      });
      return ring;
    }));
  }
  function toggle(mark) {
    if (choosing) {
      const byTape = choosing === askGirth;
      if (mark.removed || (byTape && mark.source === "added")) { error.textContent = byTape ? "Choose a log whose ring was found by the app." : "This log is taken out. Choose another."; return; }
      error.textContent = "";
      const then = choosing;
      stopChoosing();
      then(mark);
      return;
    }
    if (mark.source === "added") marks.splice(marks.indexOf(mark), 1);
    else mark.removed = !mark.removed;
    unsaved = true;
    draw();
  }
  svg.addEventListener("click", (event) => {
    if (signed) return;
    const at = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    const reach = (mark) => (mark.diameter_px || typical) / 2;
    const hit = marks.map((mark) => ({mark, gap: Math.hypot(mark.x - at.x, mark.y - at.y)}))
      .filter(({mark, gap}) => gap <= reach(mark))
      .sort((a, b) => a.mark.removed - b.mark.removed || a.gap - b.gap)[0];
    if (hit) { toggle(hit.mark); return; }
    if (choosing || at.x < 0 || at.y < 0 || at.x > data.width || at.y > data.height) return;
    marks.push({id: null, x: at.x, y: at.y, diameter_px: typical, location: "stack", source: "added", removed: false});
    unsaved = true;
    draw();
  });

  const {zoom, size} = photoView(frame, svg, data, typical, about ? [row.x, row.y] : null);

  const save = el("button", {type: "button", class: "primary grow"}, stack.photo_checked ? "Save the changes" : "Save this count");
  save.addEventListener("click", working(save, error, async () => {
    const kept = marks.filter((mark) => !mark.removed);
    await send("POST", "/corrections/rear", {
      session_id: data.session_id,
      marks: kept.map(({x, y, diameter_px, location, source}) => ({x, y, diameter_px, location, source})),
      removed_log_ids: marks.filter((mark) => mark.removed).map((mark) => mark.id),
    });
    unsaved = false;
    toast(`Stack ${stack.index} saved: ${logs(kept.length)}`);
    onSaved();
  }));
  const undo = el("button", {type: "button", onclick: () => {
    marks = data.marks.map((mark) => ({...mark}));
    unsaved = false;
    draw();
  }}, "Undo changes");
  draw();
  drawSize();
  drawLength();
  return {
    frame, zoom, error, size, sizes: el("div", {class: "stackup wide"}, sizes, lengths),
    counts: [el("div", {class: "row spread end"}, el("div", {class: "row base wrap"}, count, beside), tag), message, about].filter(Boolean),
    key: el("div", {class: "key"}, el("span", {}, "Found by the app"), el("span", {class: "added"}, "Added by you"), el("span", {class: "removed"}, "Taken out")),
    buttons: signed ? [] : [undo, save],
    setCounts: (next) => { load = next; stack = next.check.stacks.find((item) => item.index === stack.index); onTruck = stack.truck_count; drawCount(); },
  };
}
async function marksScreen(isCurrent, id, index, picked) {
  let [load, data] = await Promise.all([api(loadUrl(id)), api(`${loadUrl(id)}/sets/${index}/marks`)]);
  if (!isCurrent()) return;
  const stack = load.check.stacks.find((item) => item.index === index);
  const others = load.check.stacks.filter((item) => item.index !== index);
  const part = stackPart(id, index);
  part.draw(load);
  const editor = markEditor(load, stack, data, () => go(`#/load/${id}${others.every((item) => item.count !== null) ? "/result" : ""}`),
    async () => { load = await api(loadUrl(id)); if (isCurrent()) part.draw(load); }, picked);
  show(`${load.plate}: stack ${index}`,
    header(load.signed ? `Stack ${index}` : `Check stack ${index}`, editor.zoom, `#/load/${id}${picked === null ? "" : `/stack/${index}`}`), editor.frame,
    el("main", {class: "sheet"}, ...editor.counts, load.signed ? null : el("div", {class: "muted small"}, "Tap a log to add or remove its ring."), editor.key, editor.sizes, ...part.nodes),
    load.signed ? null : el("footer", {}, editor.error, el("div", {class: "row"}, ...editor.buttons)));
  editor.size();
  onResize = editor.size;
}

// ---- The two levels: a consignment with a line per stack, and one stack with a line per log. draw(load) fills them again.
// ``index``: only this stack; null for the whole consignment.
function levelsCard(id, index = null) {
  const node = el("section", {class: "card levels", "aria-label": index === null ? "Stacks and consignment" : `Figures of stack ${index}`});
  const share = (part, whole, more = "") => [percent(Math.floor(1000 * part / whole) / 10), el("small", {}, `${part} of ${whole}${more}`)];
  const columns = [
    ["Logs", ({count, total}) => String(count ?? total ?? "–")],
    ["Length, m", (_, now) => now && (now.min_length_m === now.max_length_m ? now.min_length_m.toFixed(2) : `${now.min_length_m.toFixed(2)} to ${now.max_length_m.toFixed(2)}`)],
    ["Average girth, cm", (_, now) => now && now.mean_girth_cm.toFixed(1)],
    ["Girth range, cm", (_, now) => now && `${now.min_girth_cm} to ${now.max_girth_cm}`],
    ["ICBM", (_, now) => now && now.icbm.toFixed(3)],
    ["JAS CBM", (_, now) => now && now.jas_cbm.toFixed(3)],
    ["CFT", (_, now) => now && cft(now.cft)],
    ["Found by the app", ({accuracy: held}) => held && share(held.found, held.logs, held.removed ? `, ${held.removed} wrong` : "")],
    ["Girth measured", (_, now) => now && share(now.logs - now.estimated, now.logs)],
  ];
  const line = (name, level, now) => el("tr", {}, el("th", {scope: "row"}, name),
    ...columns.map(([title, read]) => el("td", {"data-name": title}, el("span", {}, ...[read(level, now) || "–"].flat()))));
  function draw({check}) {
    const stacks = check.stacks.filter((stack) => index === null || stack.index === index);
    node.hidden = !stacks.some((stack) => stack.figures || stack.accuracy);
    node.replaceChildren(el("h2", {class: "pad"}, index === null ? "Stacks and consignment" : `Stack ${index}`), el("table", {},
      el("thead", {}, el("tr", {}, ...["", ...columns.map(([title]) => title)].map((title) => el("th", {scope: "col"}, title)))),
      el("tbody", {}, ...stacks.map((stack) => line(index === null ? el("a", {href: `#/load/${id}/stack/${stack.index}`}, `Stack ${stack.index}`) : "All logs", stack, stack.figures))),
      index === null ? el("tfoot", {}, line("Consignment", check, check.totals)) : null),
    el("div", {class: "muted small foot"}, "Girth measured: from the photo or with a tape. The other logs have the middle girth of their stack."));
  }
  return {node, draw};
}
// Every log, in the columns of the team's own sheet. A phone leaves out some of them.
function logsCard(id, index = null) {
  const title = index === null ? "Every log" : `Logs in stack ${index}`;
  const lines = el("tbody");
  const node = el("details", {class: "card every", open: index === null ? null : ""}, el("summary", {}, title),
    el("div", {class: "scroll", tabindex: 0, role: "region", "aria-label": title}, el("table", {},
      el("thead", {}, el("tr", {}, ...[["No.", "more"], ["Stack", index === null ? null : "more"], ["Log"], ["Length, m"], ["Girth, cm"], ["ICBM", "more"], ["JAS CBM", "more"], ["CFT"], ["Girth from"], ["Length from", "more"], ["Marked by", index === null ? "more" : null]]
        .map(([name, kind]) => el("th", {scope: "col", class: kind}, name)))), lines)));
  function draw({sheet}) {
    const rows = sheet.rows.filter((row) => index === null || row.stack === index);
    node.hidden = !rows.length;
    lines.replaceChildren(...rows.map((row) => el("tr", {}, el("td", {class: "more"}, String(row.number)), el("td", {class: index === null ? null : "more"}, String(row.stack)),
      el("th", {scope: "row"}, row.x === null ? String(row.stack_log)
        : el("a", {href: `#/load/${id}/stack/${row.stack}/log/${row.stack_log}`, "aria-label": `Show log ${row.stack_log} of stack ${row.stack} in the photo`}, String(row.stack_log))),
      el("td", {}, row.length_m.toFixed(2)), el("td", {}, String(row.girth_cm)), el("td", {class: "more"}, row.icbm.toFixed(3)),
      el("td", {class: "more"}, row.jas_cbm.toFixed(3)), el("td", {}, row.cft.toFixed(2)), el("td", {}, SOURCES[row.source]),
      el("td", {class: "more"}, {preset: "Usual", typed: "Typed", measured: "Side photo"}[row.length_source]),
      el("td", {class: index === null ? "more" : null}, MARKED_BY[row.marked_by] || "–"))));
  }
  return {node, draw};
}
// How the app's own marks held up, once a person has checked them: for a stack or for the whole consignment.
function accuracyNote(load, now, sets) {
  if (!now) return null;
  const unseen = sets.reduce((sum, item) => sum + item.extra_logs.length, 0);
  const changes = now.added || now.removed ? `${now.added ? `${now.added} missed, added by hand.` : "None missed."} ${now.removed ? `${now.removed} wrong ${now.removed === 1 ? "mark" : "marks"} taken out.` : "No wrong marks."}`
    : "Nothing was added or taken out by hand.";
  return el("div", {class: "card pad row spread"}, el("div", {class: "grow"}, el("div", {class: "strong"}, `The app found ${now.found} of ${logs(now.logs)}`),
    el("div", {class: "muted small"}, changes, unseen ? ` ${logs(unseen)} the photos do not show ${unseen === 1 ? "is" : "are"} left out.` : "")),
  el("strong", {class: "volume"}, `${percent(now.found_pct)} found`));
}
// One stack: its figures, how well it was counted, and its logs.
function stackPart(id, index) {
  const [levels, every] = [levelsCard(id, index), logsCard(id, index)];
  const [accuracy, filmed] = [el("div"), el("div", {class: "muted small", role: "status"})];
  const draw = (load) => {
    const stack = load.check.stacks.find((item) => item.index === index);
    levels.draw(load);
    every.draw(load);
    const {video} = load.sets.find((item) => item.index === index);
    filmed.textContent = video ? `Counted from a video: ${logs(video.count)}. This does not change the count of the stack.` : "";
    accuracy.replaceChildren(accuracyNote(load, stack.accuracy, load.sets.filter((item) => item.index === index))
      || (stack.count === null ? el("div", {class: "muted small"}, "The logs and the accuracy of this stack are shown once its marks are checked and saved.") : ""));
  };
  return {nodes: [accuracy, filmed, levels.node, every.node], draw};
}

// ---- 5. Log sheet
// The sheet of a load, up to its sign-off. update(load) redraws it but leaves the boxes being typed in alone.
const SOURCES = {photo: "Photo", tape: "Tape", estimate: "Estimate"};
const MARKED_BY = {app: "App", person: "Hand", hidden: "Not in photo"};
function resultPanel(first, onChange) {
  let load = first;
  const id = load.load_id;
  const error = errorBox();
  const [verdict, hidden, details, tally, accuracy, sign] = [el("div"), el("div"), el("div"), el("div"), el("div"), el("div", {class: "contents"})];
  const attempt = async (work) => {
    error.textContent = "";
    try {
      const next = await work();
      update(next);
      onChange(next);
    } catch (problem) { error.textContent = problem.message; }
  };
  const readCount = (input) => {
    if (input.value.trim() === "") return null;
    const value = Number(input.value);
    if (!Number.isInteger(value) || value < 0) throw new Error("A count must be a whole number.");
    if (value > 100000) throw new Error(`${input.value} is too large for one stack. Check the number.`);
    return value;
  };

  const table = el("table");
  const [levels, every] = [levelsCard(id), logsCard(id)];
  let rows = [];
  function buildTable() {
    rows = load.check.stacks.map((stack) => {
      const row = {index: stack.index, line: el("tr"), count: el("td"), volume: el("td")};
      row.input = load.signed ? null : el("input", {...DIGITS,
        "aria-label": `Logs of stack ${stack.index} counted on the truck, if you counted them`, value: stack.truck_count ?? "",
        onkeydown: (event) => {  // Enter goes down to the next stack, as in a spreadsheet
          const next = rows[rows.indexOf(row) + 1];
          if (event.key === "Enter") { if (next) next.input.focus(); else event.target.blur(); }
        },
        onchange: (event) => attempt(() => send("PUT", `${loadUrl(id)}/sets/${stack.index}/counts`, {hand_count: readCount(event.target)}))});
      // Tab goes from one box to the next; the stacks are also reached from their tabs or photo cards.
      row.line.append(el("th", {scope: "row"}, el("a", {tabindex: -1, href: stack.photo_count === null ? `#/load/${id}` : `#/load/${id}/stack/${stack.index}`}, `Stack ${stack.index}`)),
        row.count, el("td", {}, row.input || String(stack.truck_count ?? "–")), row.volume);
      return row;
    });
    rows.total = {count: el("td"), volume: el("td")};
    table.replaceChildren(
      el("thead", {}, el("tr", {}, ...["Stack", "Logs", "On truck", "CFT"].map((name) => el("th", {scope: "col"}, name)))),
      el("tbody", {}, ...rows.map((row) => row.line)),
      el("tfoot", {}, el("tr", {}, el("th", {scope: "row"}, "Total"), rows.total.count, el("td"), rows.total.volume)));
  }
  function drawTable() {
    const {check} = load;
    check.stacks.forEach((stack, position) => {
      const row = rows[position];
      row.line.className = stack.difference || stack.size_problem ? "differs" : "";
      row.count.replaceChildren(String(stack.count ?? stack.photo_count ?? "–"), ...(stack.photo_count !== null && stack.count === null ? [el("small", {}, "not checked")] : []));
      row.volume.className = stack.size_problem ? "attention" : "";
      row.volume.textContent = stack.size_problem ? "No sizes" : stack.cft === null ? "–" : cft(stack.cft);
    });
    rows.total.count.textContent = check.total ?? "–";
    rows.total.volume.textContent = check.cft === null ? "–" : cft(check.cft);
  }

  function drawVerdict() {
    const {check, signed} = load;
    const title = {photos: "Photos still to take", marks: "Marks still to check", sizes: "Some logs have no size", differs: "The counts do not agree", details: "Party or grade is missing",
      ready: "Ready to sign off", signed: "Signed off"}[check.stage];
    const text = signed ? `By ${signed.name}, ${new Date(signed.at).toLocaleString([], {dateStyle: "medium", timeStyle: "short"})}`
      : check.problems.join(" ") || "Every log is checked and has a size.";
    const good = ["ready", "signed"].includes(check.stage);
    verdict.className = `verdict ${good ? "ready" : check.stage === "photos" ? "photos" : "differs"}`;
    const unsized = check.stacks.find((stack) => stack.size_problem);
    verdict.replaceChildren(icon(good ? "check" : "warn", 26), el("div", {}, el("h2", {}, title), el("div", {}, text),
      !signed && unsized ? el("a", {href: `#/load/${id}/stack/${unsized.index}`}, `Measure one log of stack ${unsized.index}`) : null));
  }
  // Logs the photos do not show.
  let drawnFor = null;
  function drawHidden() {
    const open = load.signed ? [] : load.check.stacks.filter((stack) => stack.count !== null);
    const added = load.sets.flatMap((item) => item.extra_logs.map((log, position) => ({index: item.index, position, girth: log.girth_cm, long: log.length_m})));
    const state = JSON.stringify([open, added]);
    if (state === drawnFor) return;  // so a girth being typed is not wiped by another photo finishing
    drawnFor = state;
    if (!open.length) { hidden.replaceChildren(); return; }
    const short = open.find((stack) => stack.difference < 0);
    const which = el("select", {}, ...open.map((stack) => el("option", {value: stack.index}, `Stack ${stack.index}`)));
    which.value = String((short || open.at(-1)).index);
    const input = el("input", {...DIGITS});
    const own = el("input", {...DIGITS, inputmode: "decimal", placeholder: "As its stack"});
    const add = (girth) => attempt(() => send("POST", `${loadUrl(id)}/sets/${which.value}/extra-logs`, {girth_cm: girth, length_m: own.value.trim() ? lengthFrom(own) : null}));
    const middle = el("button", {type: "button", onclick: () => add(null)});
    const nameMiddle = () => {
      const size = open.find((stack) => String(stack.index) === which.value).middle_girth_cm;
      middle.hidden = size === null;
      middle.textContent = `Use the middle size, ${size} cm`;
    };
    which.addEventListener("change", nameMiddle);
    nameMiddle();
    const box = el("details", {class: "card hiddenlog"}, el("summary", {}, "Add a log the photo does not show"),
      el("div", {class: "pad stackup wide"},
        el("div", {class: "muted small"}, "Measure around it with a tape. If you cannot reach it, use the middle size of its stack."),
        el("div", {class: "row end"}, el("label", {class: "grow"}, "In", which), el("label", {class: "grow"}, "Girth in cm", input),
          el("button", {type: "button", onclick: () => { try { add(girthFrom(input)); } catch (problem) { error.textContent = problem.message; } }}, "Add")),
        middle, el("label", {}, "Length in metres, only if it differs", own)));
    box.open = Boolean(short);
    hidden.className = "stackup";
    hidden.replaceChildren(...added.map((log) => el("div", {class: "row spread"},
      el("span", {}, `Hidden log in stack ${log.index}, ${log.girth === null ? "middle size" : `${log.girth} cm by tape`}${log.long ? `, ${metres(log.long)} long` : ""}`),
      el("button", {type: "button", class: "plain", "aria-label": `Remove the hidden log of stack ${log.index}`,
        onclick: () => attempt(() => api(`${loadUrl(id)}/sets/${log.index}/extra-logs/${log.position}`, {method: "DELETE"}))}, "Remove"))), box);
  }
  const [boxes, stackLengths] = [el("div", {class: "stackup wide"}), el("div", {class: "card lengths"})];
  details.append(boxes, stackLengths);
  function drawDetails() {
    stackLengths.hidden = Boolean(load.signed) || !load.check.stacks.length;
    stackLengths.replaceChildren(...load.check.stacks.map((stack) => el("a", {class: "row spread", href: `#/load/${id}/stack/${stack.index}/length`},
      el("span", {class: "strong"}, `Stack ${stack.index} length`),
      el("span", {class: stack.length_m ? "muted" : "attention"}, stack.length_m ? `${metres(stack.length_m)}, ${LENGTH_FROM[stack.length_source]}${stack.other_lengths ? `, except ${logs(stack.other_lengths)}` : ""}` : "Not entered"))));
    if (boxes.contains(document.activeElement) && document.activeElement.matches("input")) return;
    details.className = "stackup wide";
    if (load.signed) {
      const all = [...new Set(load.sheet.rows.map((row) => row.length_m))].sort((a, b) => a - b).map(metres);
      boxes.replaceChildren(el("span", {class: "muted"}, [load.grade && `Grade ${load.grade}`, all.length && `logs of ${all.join(", ")}`].filter(Boolean).join(", ")));
      return;
    }
    const change = (name, read) => (event) => attempt(async () => send("PATCH", loadUrl(id), {[name]: read(event.target)}));
    boxes.replaceChildren(el("label", {}, "Party", el("input", {maxlength: "60", autocomplete: "off", value: load.party, onchange: change("party", (input) => textFrom(input, "party"))})),
    el("div", {class: "row"},
      el("label", {class: "grow"}, "Log length in metres", el("input", {...DIGITS, inputmode: "decimal", value: load.length_m ?? "", onchange: change("length_m", lengthFrom)})),
      el("label", {class: "grow"}, "Grade", el("input", {maxlength: "30", autocomplete: "off", value: load.grade, onchange: change("grade", (input) => textFrom(input, "grade"))}))),
    lengthButtons((value) => attempt(() => send("PATCH", loadUrl(id), {length_m: value}))));
  }
  // The hand tally, while both are kept. Only after the sign-off, so that it cannot sway the app's count.
  function drawTally() {
    if (!load.signed || load.check.cft === null) { tally.replaceChildren(); return; }
    const hand = load.check.hand_tally;
    const [button, input] = filePicker([icon("sheet"), hand ? "Replace the hand tally" : "Add the hand tally"], {accept: ".xlsx,.csv"}, (file) => attempt(() => {
      const body = new FormData();
      body.append("file", file);
      return api(`${loadUrl(id)}/tally`, {method: "PUT", body});
    }));
    tally.className = "card pad stackup wide";
    tally.replaceChildren(
      el("div", {}, el("div", {class: "strong"}, "Compared with the hand tally"), el("div", {class: "muted small"}, "While both are kept. It does not change this log sheet.")),
      ...(hand ? [el("table", {class: "compare"}, el("thead", {}, el("tr", {}, ...["", "App", "By hand", "Difference"].map((name) => el("th", {scope: "col"}, name)))),
        el("tbody", {}, el("tr", {}, el("th", {scope: "row"}, "Logs"), el("td", {}, String(load.check.total)), el("td", {}, String(hand.logs)),
          el("td", {}, hand.logs_difference === 0 ? "Same" : signedNumber(hand.logs_difference, 0))),
        hand.girth_difference_pct === null ? null : el("tr", {}, el("th", {scope: "row"}, "Average girth, cm"), el("td", {}, load.check.totals.mean_girth_cm.toFixed(1)),
          el("td", {}, hand.mean_girth_cm.toFixed(1)), el("td", {}, `${signedNumber(hand.girth_difference_pct, 1)}%`)),
        el("tr", {}, el("th", {scope: "row"}, "CFT"), el("td", {}, cft(load.check.cft)), el("td", {}, cft(hand.cft)),
          el("td", {}, hand.cft_difference_pct === null ? "–" : `${signedNumber(hand.cft_difference_pct, 1)}%`)))),
      ...load.tally.warnings.map((text) => el("div", {class: "warn"}, text))] : []),
      el("div", {class: "row"}, button, input,
        hand ? el("button", {type: "button", onclick: () => attempt(() => api(`${loadUrl(id)}/tally`, {method: "DELETE"}))}, "Remove") : null));
  }
  function drawSign() {
    if (load.signed) {
      const reopen = el("button", {type: "button"}, "Reopen the consignment");
      reopen.addEventListener("click", () => {
        if (confirm("Reopen this consignment? It will have to be signed off again.")) attempt(() => api(`${loadUrl(id)}/sign-off`, {method: "DELETE"}));
      });
      sign.replaceChildren(...(load.check.cft === null ? [el("div", {class: "muted small"}, "Signed before the app measured logs. Reopen it to make its log sheet.")]
        : [el("a", {class: "button primary", href: `${loadUrl(id)}/summary.xlsx`, download: ""}, icon("down"), "Download tally sheet")]), ...(isOffice() ? [reopen] : []));
      return;
    }
    const ready = load.check.stage === "ready";
    let known = "";
    try { known = localStorage.getItem("timber.signer") || ""; } catch { /* private browsing */ }
    const person = session.person;
    const name = el("input", {maxlength: "60", autocomplete: "name", value: person ? person.name : known});
    const button = el("button", {type: "button", class: "primary"}, "Sign off this consignment");
    button.addEventListener("click", working(button, error, () => attempt(async () => {
      if (unsaved) throw new Error("Save the rings you changed first.");
      if (!name.value.trim()) throw new Error("Type your name to sign off.");
      const next = await send("PUT", `${loadUrl(id)}/sign-off`, {name: name.value});
      try { if (!person) localStorage.setItem("timber.signer", name.value.trim()); } catch { /* private browsing */ }
      return next;
    })));
    button.disabled = !ready;
    sign.replaceChildren(...(ready ? [person ? el("div", {class: "small"}, "Signing as ", el("strong", {}, person.name)) : el("label", {}, "Your name", name)] : []), button);
  }
  function update(next) {
    const rebuild = !rows.length || Boolean(next.signed) !== Boolean(load.signed) || next.check.stacks.length !== rows.length;
    load = next;
    if (rebuild) buildTable();
    drawTable();
    drawVerdict();
    drawHidden();
    drawDetails();
    drawTally();
    accuracy.replaceChildren(accuracyNote(load, load.check.accuracy, load.sets) || "");
    levels.draw(load);
    every.draw(load);
    drawSign();
  }
  update(load);
  return {verdict, table: el("div", {class: "stackup"}, el("div", {class: "card"}, table),
    first.signed ? null : el("div", {class: "muted small"}, "On truck: only if someone counted the logs there. Otherwise leave it empty.")), hidden, details, tally, accuracy, levels: levels.node, every: every.node, sign, error, update};
}
function signedNumber(value, digits) {
  const shown = Number(value.toFixed(digits));  // so a tiny difference is 0.0 and not −0.0
  return `${shown > 0 ? "+" : shown < 0 ? "−" : ""}${Math.abs(shown).toFixed(digits)}`;
}
const percent = (value) => `${value.toFixed(value === 100 ? 0 : 1)}%`;
const cft = (value) => value.toLocaleString("en-IN", {minimumFractionDigits: 2, maximumFractionDigits: 2});

async function resultScreen(isCurrent, id) {
  const load = await api(loadUrl(id));
  if (!isCurrent()) return;
  const top = el("div", {class: "contents"});
  const drawTop = (now) => top.replaceChildren(header(plateTag(now.plate, "h1"), now.party, "#/consignments", now.check.stage));
  const panel = resultPanel(load, drawTop);
  drawTop(load);
  onLoadChanged = async () => { const next = await api(loadUrl(id)); if (isCurrent()) { panel.update(next); drawTop(next); } };
  show(`${load.plate}: log sheet`, top,
    el("main", {}, panel.verdict, panel.table, panel.hidden, panel.accuracy, panel.levels, panel.tally, panel.details, panel.every, el("a", {class: "button", href: `#/load/${id}`}, "Stack photos")),
    el("footer", {}, panel.error, panel.sign));
}

// ---- 6. The length of a stack's logs: a usual one, typed, or measured in a photo of the side
async function lengthScreen(isCurrent, id, index) {
  let load = await api(loadUrl(id));
  if (!isCurrent()) return;
  if (!load.check.stacks.some((stack) => stack.index === index)) throw new Error(`This consignment has no stack ${index}.`);
  const url = `${loadUrl(id)}/sets/${index}`;
  const error = errorBox();
  const [now, side] = [el("div", {class: "stackup"}), el("div", {class: "stackup wide"})];
  const save = async (work, text) => {
    load = await work();
    if (!isCurrent()) return;
    draw();
    toast(text);
  };
  const type = (value) => save(() => send("PUT", `${url}/length`, {length_m: value}), `Stack ${index}: ${metres(value)}`);
  const input = el("input", {...DIGITS, inputmode: "decimal"});
  const use = el("button", {type: "button"}, "Use it");
  use.addEventListener("click", working(use, error, () => type(lengthFrom(input))));

  function draw() {
    const stack = load.check.stacks.find((item) => item.index === index);
    const item = load.sets.find((entry) => entry.index === index);
    const margin = item.length && item.length.margin_cm;
    now.replaceChildren(el("div", {class: "big"}, stack.length_m ? metres(stack.length_m) : "No length"),
      el("div", {class: "muted"}, !stack.length_m ? "Type it, or measure it in a side photo." : `${item.length ? "Only this stack" : "As the whole consignment"}, ${LENGTH_FROM[stack.length_source]}${margin ? `, give or take ${margin} cm` : ""}`));
    if (item.length && !load.signed) {
      const back = el("button", {type: "button", class: "plain"}, load.length_m ? `Use the consignment's length, ${metres(load.length_m)}` : "Remove this length");
      back.addEventListener("click", working(back, error, () => save(() => api(`${url}/length`, {method: "DELETE"}), `Stack ${index} has the length of the consignment`)));
      now.append(back);
    }
    const tools = [];
    if (!load.signed) {
      const state = el("div", {role: "status"});
      const send1 = async (file) => {
        error.textContent = "";
        if (limits.photo && file.size > limits.photo * 1024 * 1024) { error.textContent = `This photo is too large. The limit is ${limits.photo} MB.`; return; }
        state.className = "busy";
        state.textContent = "Looking for the size board.";
        try {
          const body = new FormData();
          body.append("file", file);
          const next = await api(`${url}/side-photo`, {method: "PUT", body});
          if (!isCurrent()) return;
          load = next;
          draw();
        } catch (problem) { error.textContent = problem.message; state.className = ""; state.textContent = ""; }
      };
      tools.push(el("div", {class: "row"},
        ...filePicker([icon("camera"), item.side_photo ? "Take it again" : "Take side photo"], {accept: "image/*", capture: "environment"}, send1, "grow camera"),
        ...filePicker(item.side_photo ? "Use another photo" : "Choose a photo", {accept: "image/*"}, send1)), state);
    }
    side.replaceChildren(...(item.side_photo ? sideViewer(item) : []), ...tools);
  }
  // The side photo: tap both ends of one log, then set each end exactly in its close-up.
  function sideViewer(item) {
    const photo = item.side_photo;
    const {width, height} = photo;
    if (!photo.board.length) {
      return [el("img", {class: "sidephoto", src: load.side_pictures[index], alt: `Side of stack ${index}`}),
        el("div", {class: "warn"}, "No size board was found in this photo, so no length can be measured. Take it again with the board flat against the log, or type the length.")];
    }
    let ends = item.length && item.length.ends ? item.length.ends.map((end) => [...end]) : [];
    let asked = 0;  // a late answer about older points is dropped
    const thin = Math.max(width, height);
    const drawing = (label) => {
      const layer = svgEl("g");
      return {layer, svg: svgEl("svg", {role: "img", "aria-label": label}, svgEl("image", {href: load.side_pictures[index], width, height}), layer)};
    };
    const whole = drawing(`Side of stack ${index}. Tap both ends of one log.`);
    whole.svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const near = ["Left end", "Right end"].map((label) => ({...drawing(`${label}, close up`), label}));
    const closeups = el("div", {class: "row closeups"}, ...near.map(({svg, label}) => el("div", {class: "grow"}, el("div", {class: "small strong"}, label), svg)));
    const answer = el("div", {class: "stackup answer", role: "status"});
    const at = (svg, event) => {
      const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
      return [Math.max(0, Math.min(width, point.x)), Math.max(0, Math.min(height, point.y))];
    };
    const cross = ([x, y], size) => svgEl("path", {class: "end", d: `M${x - size} ${y}H${x + size}M${x} ${y - size}V${y + size}`});
    function drawEnds() {
      ends.sort((a, b) => a[0] - b[0]);
      whole.layer.replaceChildren(...photo.board.map((spot) => svgEl("rect", {class: "board", x: spot.x - spot.side_px / 2, y: spot.y - spot.side_px / 2, width: spot.side_px, height: spot.side_px})),
        ...(ends.length === 2 ? [svgEl("line", {x1: ends[0][0], y1: ends[0][1], x2: ends[1][0], y2: ends[1][1]})] : []), ...ends.map((end) => cross(end, thin / 50)));
      closeups.hidden = ends.length < 2;
      if (closeups.hidden) return;
      const part = Math.hypot(ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]) / 6;
      near.forEach(({svg, layer}, which) => {
        svg.setAttribute("viewBox", `${ends[which][0] - part / 2} ${ends[which][1] - part / 2} ${part} ${part}`);
        layer.replaceChildren(cross(ends[which], part / 8));
      });
    }
    async function measure() {
      const mine = ++asked;
      answer.replaceChildren();
      if (load.signed) return;
      if (ends.length < 2) {
        answer.replaceChildren(el("div", {class: "note"}, ends.length ? "Now tap the other end of the same log." : "Tap one end of the log the board is held against."));
        return;
      }
      const body = {photo_id: photo.photo_id, ends};
      try {
        const read = await send("POST", `${url}/measure-length`, body);
        if (mine !== asked) return;
        if (read.problem) { answer.replaceChildren(el("div", {class: "warn"}, read.problem)); return; }
        const button = (text, kind, work) => {
          const node = el("button", {type: "button", class: kind}, text);
          node.addEventListener("click", working(node, error, work));
          return node;
        };
        const measured = (kind) => button(`Use ${metres(read.length_m)}`, kind, () => save(() => send("PUT", `${url}/length`, body), `Stack ${index}: ${metres(read.length_m)}`));
        answer.replaceChildren(el("div", {class: "strong"}, `This log measures ${metres(read.length_m)}, give or take ${read.margin_cm} cm.`),
          el("div", {class: "muted small"}, "Tap in a close-up to move that end. The board must touch the log."),
          ...(read.usual_m ? [button(`Use the usual ${metres(read.usual_m)}`, "primary", () => type(read.usual_m)), measured("")] : [measured("primary")]));
      } catch (problem) { if (mine === asked) answer.replaceChildren(el("div", {class: "error"}, problem.message)); }
    }
    if (!load.signed) {
      whole.svg.addEventListener("click", (event) => {
        if (ends.length === 2) ends = [];
        ends.push(at(whole.svg, event));
        drawEnds();
        measure();
      });
      near.forEach(({svg}, which) => svg.addEventListener("click", (event) => { ends[which] = at(svg, event); drawEnds(); measure(); }));
    }
    drawEnds();
    measure();
    return [el("div", {class: "sidephoto"}, whole.svg), closeups, answer];
  }
  draw();
  show(`${load.plate}: length of stack ${index}`, header(`Length of stack ${index}`, load.plate, `#/load/${id}/result`),
    el("main", {class: "lengthpage"}, el("section", {class: "card pad stackup wide"}, now,
      ...(load.signed ? [] : [el("div", {class: "row end"}, el("label", {class: "grow"}, "Type the length in metres", input), use),
        lengthButtons((value) => type(value).catch((problem) => { error.textContent = problem.message; }), true)]), error),
    el("section", {class: "card pad stackup wide"}, el("h2", {}, "Measure in a side photo"),
      load.signed ? null : el("ol", {class: "small how"}, ...["Stand square to the side of the stack, so that both ends of one log are in the photo.",
        "Hold the size board flat against that log, at its middle.", "Take the photo at full size, then tap both ends of the log."].map((text) => el("li", {}, text))), side)));
}

// ---- Moving between screens
const ROUTES = [
  [/^#\/account$/, accountScreen, accountScreen],
  [/^#\/people$/, peopleScreen, peopleScreen],
  ...[[/^#\/tools\/photo$/, photoScreen], [/^#\/tools\/tags$/, tagsScreen], [/^#\/tools\/video$/, (isCurrent) => videoScreen(isCurrent, false)],
    [/^#\/tools\/live$/, (isCurrent) => videoScreen(isCurrent, true)], [/^#\/tools\/?$/, toolsScreen], [/^#\/old\/([\w.-]+)$/, oldLoadScreen]]
    .map(([pattern, draw]) => [pattern, officeOnly(draw), officeOnly(draw)]),
  [/^#\/new$/, (isCurrent) => newScreen(isCurrent), (isCurrent) => officeLoads(isCurrent, true)],
  [/^#\/load\/([\w.-]+)$/, photosScreen, officeLoad],
  [/^#\/load\/([\w.-]+)\/stack\/(\d+)$/, (isCurrent, id, index) => marksScreen(isCurrent, id, Number(index), null), officeLoad],
  [/^#\/load\/([\w.-]+)\/stack\/(\d+)\/log\/(\d+)$/, (isCurrent, id, index, log) => marksScreen(isCurrent, id, Number(index), Number(log)), officeLoad],
  [/^#\/load\/([\w.-]+)\/result$/, resultScreen, officeConsignment],
  [/^#\/load\/([\w.-]+)\/stack\/(\d+)\/length$/, ...[0, 1].map(() => (isCurrent, id, index) => lengthScreen(isCurrent, id, Number(index)))],
  [/^#\/consignments$/, loadsScreen, (isCurrent) => officeLoads(isCurrent, false)],
  // The yard. Its screens lay themselves out for a phone or a computer.
  ...[[/^#\/scan$/, scanScreen], [/^#\/inventory(?:\?(weak|unfinished))?$/, inventoryScreen], [/^#\/dispatch$/, dispatchScreen], [/^#\/dispatch\/new$/, newLoadingScreen], [/^#\/loading\/(\d+)$/, loadingScreen],
    [/^#\/ground\/(\d+)$/, groundScreen], [/^#\/stock$/, stockScreen], [/^#\/face\/(\d+)$/, faceScreen], [/^#\/log\/(\d+)$/, logScreen], [/^#\/measure$/, newMeasureScreen],
    [/^#\/measure\/([\w-]{8,64})$/, (isCurrent, key) => measureScreen(isCurrent, {key})], [/^#\/log\/(\d+)\/measure$/, (isCurrent, id) => measureScreen(isCurrent, {id: Number(id)})],
    [/^#\/log\/(\d+)\/again\/([AB])$/, (isCurrent, id, end) => measureScreen(isCurrent, {id: Number(id), again: end})], [/^#\/outbox$/, outboxScreen], [/^#\/reports$/, officeOnly(reportsScreen)],
    [/^#\/study$/, studyScreen], [/^#\/study\/(\d+)$/, studyLogScreen], [/^/, homeScreen]].map(([pattern, draw]) => [pattern, draw, draw]),
];
let shownHash = null;
async function route() {
  if (unsaved && location.hash !== shownHash) {
    if (!confirm("Leave without saving the rings you changed?")) {
      history.replaceState(null, "", shownHash);
      return;
    }
    unsaved = false;
  }
  const mine = ++visit;
  const isCurrent = () => mine === visit;
  const moved = location.hash !== shownHash;
  shownHash = location.hash || "#/";
  onResize = null;
  onLoadChanged = null;
  if (onLeave) onLeave();
  onLeave = null;
  const office = wide.matches;
  document.body.className = office ? "office" : "phone";
  const slow = setTimeout(() => { if (isCurrent()) document.body.classList.add("waiting"); }, 300);
  const [pattern, onPhone, inOffice] = ROUTES.find(([candidate]) => candidate.test(location.hash));
  try {
    if (!session) {
      const next = await api("/session").catch((problem) => { if (problem.lost && lastSession()) return lastSession(); throw problem; });
      if (!isCurrent()) return;
      setSession(next);
      Outbox.run();
    }
    if (session.login && !session.person) { signInScreen(); return; }
    if (office) officeMenu();
    await (office ? inOffice : onPhone)(isCurrent, ...location.hash.match(pattern).slice(1));
    if (moved && isCurrent()) scrollTo(0, 0);
  } catch (error) {
    if (isCurrent()) {
      show("Timber", header("Something went wrong", "", "#/"),
        el("main", {}, el("p", {class: "error", role: "alert"}, error.message),
          el("button", {type: "button", onclick: route}, "Try again")));
    }
  } finally {
    clearTimeout(slow);
    if (isCurrent()) document.body.classList.remove("waiting");
  }
}
addEventListener("hashchange", route);
addEventListener("resize", () => { if (onResize) onResize(); });
wide.addEventListener("change", () => { if (!unsaved) route(); });  // rings not saved yet stay on the screen
addEventListener("beforeunload", (event) => {  // rings not saved, or a photo still being counted
  if (unsaved || [...photoState.values()].some((state) => state.busy)) event.preventDefault();
});
Outbox.listen(drawSync);
Outbox.start();
if (navigator.serviceWorker) navigator.serviceWorker.register("/sw.js").catch(() => {});  // only there on https and on this computer itself
api("/health").then((data) => { limits.photo = data.max_photo_mb; limits.video = data.max_video_mb; }).catch(() => {});
route();
