// Trucks: starting a loading, photographing the truck and what is left on the ground, looking at doubtful log ends, releasing.
// What was seen, what a person said and what was only worked out are always shown apart.
// Loaded before app.js, whose shared parts it uses.
"use strict";

const VIEW_NAMES = {rear: "From behind", front: "From the front", side: "From the side", close: "Close-up", ground: "The ground"};
const FACE_SIGN = {accepted: "sure", ambiguous: "open", review: "open", unknown: "none", insufficient: "none", low_quality: "none"};
const signOfFace = (face) => (face.decision === "confirmed" ? (face.by_person ? "said" : "sure") : face.decision === "rejected" ? "none" : face.decision === "left_open" && face.state === "accepted" ? "open" : FACE_SIGN[face.state]);
// Every log end once, however many photos show it.
const endsOf = (faces) => new Set(faces.map((face) => face.same_as || face.id)).size;
// Photos are read while people go on. The screen is not drawn anew under somebody who is typing.
const isTyping = () => Boolean(document.activeElement) && document.activeElement.matches("main input:not([type=file]), main textarea, footer input");
const STANDING = [["verified", "sure", "Recognised by the wood"], ["confirmed", "said", "Confirmed by a person"], ["inferred", "maybe", "Worked out, not seen"], ["unresolved", "open", "Not settled"]];
const isOpen = (loading) => loading.status === "open" || loading.status === "held";
const shortCode = (code) => String(Number(code.replace(/\D/g, "")) || code);

async function dispatchScreen(isCurrent) {
  const [now, past] = await Promise.all([yardApi("/loadings"), yardApi("/loadings?status=approved&status=delivered&status=cancelled&limit=30")]);
  if (!isCurrent()) return;
  yardPage({title: "Dispatch", here: "#/dispatch"}, el("a", {class: "button primary main-action", href: "#/dispatch/new"}, icon("truck", 26), "Start loading a truck"),
    section("Loading now", now.length ? rows(...now.map(loadingRow)) : el("p", {class: "nothing"}, "No truck is being loaded.")),
    past.length ? section("Earlier", rows(...past.map(loadingRow))) : null,
    section("Without measured logs", el("p", {class: "muted"}, "For a truck whose logs were never measured on the ground, count them from one photo for each stack."), el("div", {}, el("a", {class: "button", href: "#/consignments"}, "Consignments by photo"))));
}

async function newLoadingScreen(isCurrent) {
  const {zones} = await yardSettings(true);
  if (!isCurrent()) return;
  const key = Outbox.newKey();
  const plate = el("input", {class: "plate", required: "", maxlength: "20", placeholder: "TN 00 AB 1234", autocapitalize: "characters", autocomplete: "off", "aria-label": "Number plate"});
  const party = el("input", {maxlength: "80", placeholder: "Who the timber is for", autocomplete: "off"}), note = el("input", {maxlength: "500"});
  let zone = "";
  const error = errorBox(), save = el("button", {class: "primary"}, "Start loading");
  const run = working(save, error, async () => {
    const loading = await yardSend("POST", "/loadings", {client_key: key, truck: plate.value, zone_id: zone ? Number(zone) : null, party: party.value || null, note: note.value || null});
    location.replace(`#/loading/${loading.id}`);
  });
  show("Start loading a truck", header("Start loading a truck", "", "#/dispatch"), el("form", {class: "contents", onsubmit: (event) => { event.preventDefault(); run(); }}, el("main", {class: "yard narrow"},
    el("label", {}, "Number plate", plate),
    el("label", {}, "Where it loads from", selectBox("Where it loads from", [["", "Several places, or not sure"], ...zones.map((one) => [one.id, `${one.name}: ${logs(one.logs)}`])], "", (value) => { zone = value; })),
    el("p", {class: "muted small"}, "Choose a zone only if every log comes from there and no other truck loads from it. Then the app can work out which logs are hidden inside the load, from what is left on the ground."),
    el("label", {}, "Buyer", party), el("label", {}, "Note", note)), el("footer", {}, error, save)));
  plate.focus();
}

// ---- A photo of many log ends, with a ring round each
const RING = 5;
function ringPhoto(photo, {onFace, onMissed = null, at = null}) {
  const width = photo.width, height = photo.height, typical = Math.max(30, ...photo.faces.map((face) => face.d));
  const image = svgEl("image", {href: yardPhoto(photo.photo_id), width, height});
  const svg = svgEl("svg", {viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": `Photo ${VIEW_NAMES[photo.view].toLowerCase()} with ${several(photo.faces.length, "log end", "log ends")}`}, image);
  for (const face of photo.faces) {
    const kind = signOfFace(face);
    const words = face.code ? `${face.code}, ${face.name}` : face.name;
    const group = svgEl("g", {class: `face ${kind}`, tabindex: "0", role: "button", "aria-label": words}, svgEl("circle", {cx: face.x, cy: face.y, r: face.d / 2}));
    if (face.code) { const text = svgEl("text", {x: face.x, y: face.y, "font-size": face.d * 0.36}); text.textContent = shortCode(face.code); group.append(text); }
    const open = () => { if (!missing) onFace(face); };
    group.addEventListener("click", open);
    group.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); open(); } });
    svg.append(group);
  }
  let missing = false;
  const frame = el("div", {class: "photo rings", style: `aspect-ratio:${width}/${height}`}, svg);
  const view = photoView(frame, svg, {marks: photo.faces.map((face) => ({x: face.x, y: face.y, diameter_px: face.d})), width, height}, typical, at);
  view.zoom.addEventListener("click", () => image.setAttribute("href", yardPhoto(photo.photo_id, 2560)));  // sharper once it is looked at closely
  const add = onMissed ? el("button", {type: "button", onclick: () => {
    missing = !missing;
    frame.classList.toggle("choosing", missing);
    add.textContent = missing ? "Stop marking" : "Mark an end that was missed";
    if (missing) toast("Tap in the middle of the log end");
  }}, "Mark an end that was missed") : null;
  svg.addEventListener("click", (event) => {
    if (!missing) return;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    onMissed(point.x, point.y);
  });
  return {frame, tools: el("div", {class: "row wrap"}, view.zoom, add), size: view.size};
}
const ringKey = () => el("div", {class: "signs small"}, sign("sure", "Recognised"), sign("said", "Confirmed by a person"), sign("open", "To check"), sign("none", "Belongs to no registered log"));

// The photos of a truck or of the ground: one large, the others small beside it. Those not sent yet are listed first.
function photoSet(scan, {editable, error, reload, chosen}) {
  const about = `scan-${scan.id}`;
  const waiting = Outbox.items().filter((item) => item.about === about);
  const shown = scan.photos.filter((photo) => photo.state !== "removed");
  const removed = scan.photos.length - shown.length;
  const nodes = waiting.map((item) => el("p", {class: item.state === "refused" ? "attention" : "busy", role: "status"}, item.state === "refused" ? `${item.what}: ${item.problem}` : `${item.what}: ${Outbox.connected() ? "being sent" : "kept on this phone until there is a connection"}`));
  if (!shown.length) return {nodes, size: null};
  const photo = shown.find((one) => one.id === chosen.id) || shown[shown.length - 1];
  chosen.id = photo.id;
  let size = null;
  if (shown.length > 1) nodes.push(el("div", {class: "small-photos"}, ...shown.map((one) => el("button", {type: "button", "aria-pressed": String(one === photo), "aria-label": VIEW_NAMES[one.view], onclick: () => { chosen.id = one.id; reload(false); }},
    el("img", {src: yardPhoto(one.photo_id, 320), alt: ""}), el("span", {}, one.state === "waiting" ? "Reading" : one.state === "failed" ? "Not read" : several(one.faces.length, "end", "ends"))))));
  const title = el("h3", {}, VIEW_NAMES[photo.view], el("span", {class: "muted small"}, `  ${clock(photo.at)}, ${photo.by}`));
  if (photo.state === "read") {
    const view = ringPhoto(photo, {onFace: (face) => go(`#/face/${face.id}`), onMissed: editable ? async (x, y) => {
      error.textContent = "";
      try { const made = await yardSend("POST", `/scan-photos/${photo.id}/faces`, {x, y}); go(`#/face/${made.face.id}`); } catch (problem) { error.textContent = problem.message; }
    } : null});
    size = view.size;
    nodes.push(title, view.frame, view.tools, ringKey());
    if (photo.problem) nodes.push(el("p", {class: "attention"}, photo.problem));
  } else {
    nodes.push(title, el("img", {class: "preview", src: yardPhoto(photo.photo_id), alt: VIEW_NAMES[photo.view]}), photo.state === "waiting" ? el("div", {class: "busy", role: "status"}, "Looking for log ends. This takes a minute or two; you can go on.") : el("p", {class: "attention"}, photo.problem));
    if (photo.state === "failed" && editable) nodes.push(act("Read it again", error, async () => { await yardApi(`/scan-photos/${photo.id}/read-again`, {method: "POST"}); reload(); }));
  }
  if (editable) nodes.push(el("div", {}, act("Leave this photo out", error, async () => {
    const reason = await askWhy({title: "Leave this photo out?", hint: "It is kept, but no longer counts.", usual: ["It shows another truck", "Too blurred"], button: "Leave it out"});
    if (reason) { await yardSend("POST", `/scan-photos/${photo.id}/remove`, {reason}); reload(); }
  }, "plain")));
  if (removed) nodes.push(el("p", {class: "muted small"}, `${several(removed, "photo was", "photos were")} left out.`));
  return {nodes, size};
}
function photoButtons(scan, views, what, error, kind = null) {
  const send1 = (view) => async (file) => {
    error.textContent = "";
    try { await Outbox.add({path: `/yard/scans/${scan.id}/photos`, form: {view}, file, what: `${what}, ${VIEW_NAMES[view].toLowerCase()}`, about: `scan-${scan.id}`}); } catch (problem) { error.textContent = problem.message; }
  };
  return el("div", {class: "stackup"}, el("div", {class: "shots"}, ...views.flatMap((view, place) => filePicker([icon("camera"), VIEW_NAMES[view]], {accept: "image/*", capture: "environment"}, send1(view), place ? null : kind))),
    el("div", {}, ...filePicker("Choose a stored photo", {accept: "image/*"}, send1(views[0]), "plain")));
}

// ---- One loading
function evidence(view) {
  const lines = (standing) => view.result.lines.filter((line) => line.standing === standing);
  const sum = (some) => some.reduce((total, line) => total + (line.cft || 0), 0);
  const {totals} = view.result, all = view.result.lines.length || 1;
  const row = (kind, name, count, volume, strong = false) => el("tr", {class: strong ? "sum" : null}, el("th", {scope: "row"}, kind ? sign(kind, name) : name), el("td", {}, whole(count)), el("td", {}, volume === null ? "" : cft(volume)));
  return el("div", {class: "stackup wide"}, view.result.lines.length ? el("div", {class: "evidence", "aria-hidden": "true"}, ...STANDING.map(([standing, kind]) => [lines(standing).length, kind]).filter(([count]) => count).map(([count, kind]) => el("i", {class: kind, style: `flex-grow:${count / all}`}))) : null,
    el("table", {class: "plain"}, el("thead", {}, el("tr", {}, el("th", {}, "On the truck"), el("th", {}, "Logs"), el("th", {}, "CFT"))), el("tbody", {},
      ...STANDING.slice(0, 2).map(([standing, kind, name]) => row(kind, name, lines(standing).length, sum(lines(standing)))), row(null, "Confirmed", totals.verified_logs + totals.confirmed_logs, totals.confirmed_cft, true),
      row("maybe", "Provisional: worked out, not seen", totals.inferred_logs, totals.provisional_cft), totals.unresolved_logs ? row("open", "Not settled, not counted", totals.unresolved_logs, sum(lines("unresolved"))) : null,
      totals.open_faces ? row("none", "Log ends without a log", totals.open_faces, null) : null)));
}

function lineRow(line, view, error, update) {
  const say = (claim, title, usual) => act(claim === "on_truck" ? "It is on the truck" : "It is not", error, async () => {
    const reason = await askWhy({title, usual});
    if (reason) update(await yardSend("POST", `/loadings/${view.id}/claims`, {logs: [line.code], claim, reason}));
  });
  const kind = STANDING.find(([standing]) => standing === line.standing)[1];
  const open = isOpen(view) && line.standing !== "verified";
  return el("div", {class: "line top"}, el("span", {class: "grow stackup"}, el("span", {class: "row spread base"}, el("a", {class: "code", href: `#/log/${line.log_id}`}, line.code), el("span", {class: "number"}, line.cft === null ? "" : `${cft(line.cft)} CFT`)),
    el("span", {class: "small"}, sign(kind, line.name)), ...line.why.map((why) => el("span", {class: "muted small"}, why)),
    open ? el("span", {class: "row wrap"}, line.standing === "confirmed" ? act("Take it back", error, async () => update(await yardSend("POST", `/loadings/${view.id}/claims`, {logs: [line.code], claim: null})), "plain") : say("on_truck", `How do you know that ${line.code} is on the truck?`, ["I read its tag or number on the truck", "I saw it being loaded"]),
      line.standing === "confirmed" ? null : say("not_on_truck", `How do you know that ${line.code} is not on the truck?`, ["It still lies in the yard", "It went on another truck"])) : null));
}

const LOADING_WORDS = {open: "Loading", held: "Held", approved: "Released", delivered: "Delivered", cancelled: "Cancelled"};
async function loadingScreen(isCurrent, id) {
  let view = await yardApi(`/loadings/${id}`);
  if (!isCurrent()) return;
  const chosen = {}, error = errorBox();
  const number = el("input", {maxlength: "40", placeholder: "Log number or tag", autocapitalize: "characters", "aria-label": "Log number or tag"});
  let timer = 0;
  async function reload(ask = true) {
    clearTimeout(timer);
    if (isTyping()) { timer = setTimeout(reload, 3000); return; }
    if (ask) { const next = await yardApi(`/loadings/${id}`).catch(() => null); if (next) view = next; }
    if (isCurrent()) draw();
  }
  const update = (next) => { view = next; if (isCurrent()) draw(); };
  const stop = Outbox.listen((event) => { if (isCurrent() && (!event || event.sent.about === `scan-${view.truck_scan.id}`)) reload(Boolean(event)); });
  onLeave = () => { stop(); clearTimeout(timer); };
  const save = (data) => async () => update(await yardSend("PATCH", `/loadings/${id}`, data()));

  function draw() {
    const open = isOpen(view), office = isOffice(), {result} = view;
    clearTimeout(timer);
    if (view.reading) timer = setTimeout(reload, 3000);
    const photos = photoSet(view.truck_scan, {editable: open, error, reload, chosen});
    onResize = photos.size;
    const camera = open ? photoButtons(view.truck_scan, ["rear", "front", "side", "close"], `Truck ${view.truck}`, error, view.truck_scan.photos.length ? null : "primary") : null;
    const faces = view.truck_scan.photos.flatMap((photo) => photo.faces);
    const doubtful = result.open_faces.map((face) => faces.find((one) => one.id === face.face_id)).filter((face) => face && face.decision === "none");
    const first = doubtful.filter((face) => FACE_SIGN[face.state] === "open"), rest = doubtful.filter((face) => FACE_SIGN[face.state] !== "open");
    const faceLink = (face) => el("a", {class: "faceof", href: `#/face/${face.id}`}, cutFace(face.picture, "?", signOfFace(face)), el("span", {class: "small"}, face.name));
    const check = doubtful.length ? section(`Log ends without a log (${doubtful.length})`, first.length ? el("p", {}, "These look like registered logs. Compare them and decide.") : null, first.length ? el("div", {class: "faces"}, ...first.map(faceLink)) : null,
      rest.length ? el("details", {class: "fold"}, el("summary", {}, `${several(rest.length, "end matches", "ends match")} no registered log`), el("div", {class: "faces"}, ...rest.map(faceLink))) : null) : null;
    const claim = open ? el("form", {class: "row", onsubmit: async (event) => {
      event.preventDefault();
      error.textContent = "";
      try {
        const code = textFrom(number, "log number or tag");
        const reason = await askWhy({title: `How do you know that ${code} is on the truck?`, usual: ["I read its tag or number on the truck", "I saw it being loaded"]});
        if (!reason) return;
        const next = await yardSend("POST", `/loadings/${id}/claims`, {logs: [code], claim: "on_truck", reason});
        number.value = "";
        update(next);
      } catch (problem) { error.textContent = problem.message; }
    }}, el("div", {class: "grow"}, number), el("button", {}, "Add it")) : null;
    const lineList = STANDING.map(([standing, , name]) => [name, result.lines.filter((line) => line.standing === standing)]).filter(([, some]) => some.length).reverse()
      .map(([name, some]) => el("details", {class: "fold", open: some[0].standing === "unresolved" ? "" : null}, el("summary", {}, `${name} (${some.length})`), rows(...some.map((line) => lineRow(line, view, error, update)))));
    const zone = view.zone ? section(`What is left in ${view.zone}`, el("p", {}, groundWords(view)),
      open || view.ground_scan ? el("div", {class: "row wrap"}, view.ground_scan ? el("a", {class: "button", href: `#/ground/${view.ground_scan.id}`}, "See the photos of the ground") : null,
        open ? act(view.ground_scan ? "Photograph the ground anew" : "Photograph what is left", error, async () => { const scan = await yardApi(`/loadings/${id}/ground-scan`, {method: "POST"}); go(`#/ground/${scan.id}`); }) : null) : null) : null;
    const count = (name, text) => {
      const input = el("input", {...DIGITS, value: view.counts[name] === undefined ? "" : String(view.counts[name]), disabled: !open});
      input.addEventListener("change", working(input, error, save(() => ({[`${name}_count`]: input.value.trim() === "" ? null : Number(input.value)}))));
      return el("label", {class: "grow"}, text, input);
    };
    const counts = el("details", {class: "fold", open: Object.keys(view.counts).length ? "" : null}, el("summary", {}, "Counts made another way"), el("p", {class: "muted small"}, "They never replace a recognised log, but show when some are missing."), el("div", {class: "row"}, count("hand", "Counted by hand"), count("video", "From the video")));
    const questions = result.problems.length ? section(open ? "Open questions" : "What was open at the release", el("ul", {class: "questions"}, ...result.problems.map((problem) => el("li", {}, problem.text)))) : null;
    const lead = el("p", {class: "muted"}, `${view.zone ? `From ${view.zone}` : "From several places"}${view.party ? `, for ${view.party}` : ""}. Started ${clock(view.started_at)} by ${view.started_by}.${view.reason ? ` ${LOADING_WORDS[view.status]}: “${view.reason}”` : ""}`);
    const files = view.manifest ? section(`Manifest ${view.manifest}`, el("p", {class: "muted"}, `Released ${clock(view.ended_at)} by ${view.ended_by}. It does not change any more.`), el("div", {class: "row wrap"}, ...[["manifest.xlsx", "Manifest, Excel"], ["manifest.csv", "Manifest, CSV"], ["tally.xlsx", "Tally sheet, Excel"]].map(([file, text]) => el("a", {class: "button", href: `/yard/loadings/${id}/${file}`, download: ""}, text)))) : null;
    const byLog = lineList.length ? section("Log by log", el("div", {}, ...lineList)) : null;
    const {main = null, others = [], note = null} = loadingActions(view, error, update, office);
    const more = el("div", {}, counts, el("details", {class: "fold"}, el("summary", {}, "History"), historyRows(view.history)));
    const ending = wide.matches && main ? null : el("div", {class: "stackup wide"}, note ? el("p", {class: "muted"}, note) : null, others.length ? el("div", {class: "row wrap"}, ...others) : null);
    const summary1 = section(null, evidence(view));
    const left = [camera, ...photos.nodes], right = [summary1, files, questions, check, byLog, claim ? section("Add a log by its number", claim) : null, zone, more, ending];
    const page = {title: `Truck ${view.truck}`, heading: plateTag(view.truck, "h1"), sub: el("span", {class: "sub"}, view.status === "open" ? view.code : LOADING_WORDS[view.status]), back: "#/dispatch", foot: main ? [error, el("div", {class: "row"}, main, ...(wide.matches ? others : []))] : null};
    if (wide.matches) yardPage(page, lead, main ? null : error, el("div", {class: "sides"}, el("div", {class: "stackup wide"}, section("The truck", ...left)), el("div", {class: "stackup wide"}, ...right.filter(Boolean))));
    else yardPage(page, lead, main ? null : error, view.truck_scan.photos.length ? summary1 : null, section("The truck", ...left), ...right.slice(1));
    if (photos.size) photos.size();
  }
  draw();
}

function groundWords(view) {
  const scan = view.ground_scan;
  if (!scan) return `${logs(view.before)} lay there when loading began. Photograph what is left once the machines have stopped: only then can the app work out what is hidden inside the load.`;
  if (!scan.finished_at) return "The photos of the ground are not finished.";
  return scan.complete ? `Photographed, ${clock(scan.finished_at)}, and ${logs(scan.counted)} counted there.` : "Photographed, but not completely. So nothing is worked out from what is missing.";
}

// What can be done with the loading as a whole: the main thing, and the rest.
function loadingActions(view, error, update, office) {
  const post = async (what, data = {}) => {
    try { return await yardSend("POST", `/loadings/${view.id}/${what}`, data); }
    catch (problem) {
      if (problem.status === 409) await yardApi(`/loadings/${view.id}`).then(update, () => {});  // someone was quicker: show how it is now
      throw problem;
    }
  };
  const why = (what, text, title, usual) => act(text, error, async () => { const reason = await askWhy({title, usual}); if (reason) update(await post(what, {reason})); });
  if (view.status === "cancelled") return {};
  if (!isOpen(view)) {
    if (!office) return {};
    const back = why("reopen", "Take the release back", "Why is the release taken back?", ["A log was missed", "The truck was unloaded"]);
    return view.status === "approved" ? {main: act("Mark as delivered", error, async () => update(await post("deliver")), "grow primary"), others: [back]} : {others: [back]};
  }
  const release = act("Release the truck", error, async () => {
    const {totals, problems} = view.result;
    const name = el("input", {maxlength: "60", autocomplete: "name"});
    const reason = await askWhy({title: `Release ${view.truck}?`, needed: Boolean(problems.length), button: "Release", hint: `${logs(totals.verified_logs + totals.confirmed_logs)} confirmed with ${cft(totals.confirmed_cft)} CFT, ${logs(totals.inferred_logs)} provisional with ${cft(totals.provisional_cft)} CFT.`,
      fields: [problems.length ? el("div", {}, el("p", {class: "strong"}, "Still open. Say why it may leave all the same:"), el("ul", {class: "questions"}, ...problems.map((problem) => el("li", {}, problem.text)))) : null, session.login ? null : el("label", {}, "Your name", name)].filter(Boolean)});
    if (reason === null) return;
    update(await post("approve", {version: view.version, reason: reason || null, name: name.value || null}));
    toast("Released");
  }, "grow primary");
  const pause = view.status === "held" ? act("Go on loading", error, async () => update(await post("resume"))) : why("hold", "Hold the truck", "Why is the truck held?", ["Logs still have to be checked", "The count does not agree"]);
  const cancel = why("cancel", "Cancel", "Why is this loading cancelled?", ["The truck left empty", "Started by mistake"]);
  return {main: office && view.truck_scan.photos.length ? release : null, others: [pause, cancel], note: office ? null : "The office releases the truck when nothing is open any more."};
}

// ---- What lies on the ground: after a loading, or to take stock of a zone
async function groundScreen(isCurrent, id) {
  let scan = await yardApi(`/scans/${id}`);
  if (!isCurrent()) return;
  const chosen = {}, error = errorBox();
  const count = el("input", {...DIGITS, maxlength: "4", "aria-label": `Logs left in ${scan.zone}`, value: scan.counted === null ? "" : String(scan.counted)});
  let timer = 0;
  async function reload(ask = true) {
    clearTimeout(timer);
    if (isTyping()) { timer = setTimeout(reload, 3000); return; }
    if (ask) { const next = await yardApi(`/scans/${id}`).catch(() => null); if (next) scan = next; }
    if (isCurrent()) draw();
  }
  const stop = Outbox.listen((event) => { if (isCurrent() && (!event || event.sent.about === `scan-${id}`)) reload(Boolean(event)); });
  onLeave = () => { stop(); clearTimeout(timer); };
  function draw() {
    clearTimeout(timer);
    const waiting = scan.photos.filter((photo) => photo.state === "waiting").length, faces = scan.photos.filter((photo) => photo.state === "read").flatMap((photo) => photo.faces);
    if (waiting) timer = setTimeout(reload, 3000);
    const photos = photoSet(scan, {editable: true, error, reload, chosen});
    onResize = photos.size;
    const unread = endsOf(faces.filter((face) => !face.code && face.decision !== "rejected")), others = endsOf(faces.filter((face) => face.decision === "rejected"));
    const finish = (complete, text, kind) => act(text, error, async () => {
      const typed = /^\d+$/.test(count.value.trim()) ? Number(count.value) : null;
      if (complete && typed === null) count.focus();
      scan = await yardSend("POST", `/scans/${id}/finish`, {complete, counted: typed});
      if (!scan.doubt) toast("Saved");
      if (scan.session_id && !scan.doubt) go(`#/loading/${scan.session_id}`);
      else { draw(); scrollTo(0, 0); }
    }, kind);
    const finishing = scan.finished_at && !scan.session_id && !scan.doubt ? null : [error, el("label", {class: "counting"}, el("span", {}, `How many of your logs are left in ${scan.zone}?`, others ? el("span", {class: "muted small"}, ` Leave out the ${others} marked as not yours.`) : null), count),
      el("div", {class: "row even"}, finish(false, "Not all are in the photos"), finish(true, "All are in the photos", "primary"))];
    const list = (title, words, some) => (some.length ? el("details", {class: "fold"}, el("summary", {}, `${title} (${some.length})`), el("p", {class: "muted"}, words), rows(...some.map((log) => logRow(log)))) : null);
    yardPage({title: `The ground in ${scan.zone}`, back: scan.session_id ? `#/loading/${scan.session_id}` : "#/scan", foot: finishing},
      scan.doubt ? el("p", {class: "attention"}, `${scan.doubt} Mark the log ends that have no ring, photograph those that are missing, or count again.${scan.session_id ? " Until then no missing log is taken for loaded." : ""}`) : scan.finished_at ? el("p", {class: "note"}, scan.complete ? `Finished ${clock(scan.finished_at)}: every log is in the photos.` : `Finished ${clock(scan.finished_at)}: not every log is in the photos.`) : el("p", {}, "Photograph the cut faces of all logs in the zone, a few at a time and from close enough to see the wood. Wait until no machine is moving."),
      photoButtons(scan, ["ground"], `The ground in ${scan.zone}`, error, scan.photos.length ? null : "primary"), ...photos.nodes,
      faces.length ? el("p", {}, `${several(endsOf(faces), "log end", "log ends")} found, ${unread ? `${unread} of them not recognised. While any is left open, a missing log may simply be one of these.` : others ? "and none is left open." : "all of them recognised."}`) : null,
      list("In a photo, but on a manifest", "The records say that they left the yard. If one never left, open it and have its release taken back.", scan.gone),
      list("Recorded here, but in no photo", "They may be hidden, not recognised, or gone.", scan.not_seen), list("In a photo, but recorded elsewhere", "Move them here if they really lie in this zone.", scan.not_recorded));
    if (photos.size) photos.size();
  }
  draw();
}

async function stockScreen(isCurrent) {
  const {zones} = await yardSettings(true);
  if (!isCurrent()) return;
  const error = errorBox();
  yardPage({title: "Check a zone", back: "#/scan"}, el("p", {}, "Choose the zone, then photograph the logs in it. The app says which recorded logs it did not see, and which ones it saw that are recorded elsewhere."), error,
    zones.length ? rows(...zones.map((zone) => el("div", {class: "line"}, el("strong", {class: "grow"}, zone.name), el("span", {class: "number"}, logs(zone.logs)), act("Start", error, async () => { const scan = await yardSend("POST", "/scans", {zone_id: zone.id}); go(`#/ground/${scan.id}`); }))))
      : el("p", {class: "nothing"}, "There are no zones yet. Add them under ", el("a", {href: "#/inventory"}, "Inventory"), "."));
}

// ---- One log end beside the logs it could be
const SIDE_PX = 360;  // both pictures are this wide, see closeup.py
const SHOWN_PAIRS = 40;  // more lines than this hide the wood
async function faceScreen(isCurrent, id) {
  const review = await yardApi(`/faces/${id}`);
  if (!isCurrent()) return;
  drawFace(isCurrent, review);
}

function pairPicture(face, candidate) {
  const gap = 24, right = SIDE_PX + gap;
  const lines = svgEl("g", {class: "pairs"});
  const some = candidate.pairs.filter((pair, index) => index % Math.ceil(candidate.pairs.length / SHOWN_PAIRS) === 0);
  for (const [x1, y1, x2, y2] of some) lines.append(svgEl("path", {d: `M${x1} ${y1}L${right + x2} ${y2}`}), svgEl("circle", {cx: x1, cy: y1, r: 5}), svgEl("circle", {cx: right + x2, cy: y2, r: 5}));
  const svg = svgEl("svg", {viewBox: `0 0 ${2 * SIDE_PX + gap} ${SIDE_PX}`, class: "compare2", role: "img", "aria-label": `The log end from the photo, and end ${candidate.end} of ${candidate.log.code} as registered. ${candidate.points} points agree.`},
    svgEl("image", {href: face.picture, width: SIDE_PX, height: SIDE_PX}), svgEl("image", {href: candidate.picture, x: right, width: SIDE_PX, height: SIDE_PX}), lines);
  const button = el("button", {type: "button", class: "plain", onclick: () => { const hide = !lines.hasAttribute("hidden"); lines.toggleAttribute("hidden", hide); button.textContent = hide ? "Show the matching points" : "Hide the matching points"; }}, "Hide the matching points");
  return el("div", {class: "stackup"}, svg, el("div", {class: "row spread small"}, el("span", {}, "In the photo"), el("span", {}, `${candidate.log.code}, end ${candidate.end}`)),
    some.length ? el("div", {class: "row spread wrap small"}, el("span", {class: "muted"}, some.length < candidate.pairs.length ? `${some.length} of the matching points are drawn` : ""), button) : null);
}

// ``place``: the registered log shown beside it. None is offered by itself when too little of the wood agrees.
function drawFace(isCurrent, review, place = null) {
  const {face, photo, candidates} = review;
  const likely = (one) => Boolean(one) && one.points >= review.review_points;
  if (place === null && likely(candidates[0])) place = 0;
  const error = errorBox();
  const back = review.ground_scan ? `#/ground/${review.ground_scan}` : `#/loading/${review.session_id}`;
  const candidate = place === null ? null : candidates[place];
  // The next end to look at, so that a whole truck can be settled in one go.
  async function next() {
    const scan = review.ground_scan ? await yardApi(`/scans/${review.ground_scan}`) : (await yardApi(`/loadings/${review.session_id}`)).truck_scan;
    const seen = new Set([face.same_as || face.id]);
    const open = scan.photos.filter((one) => one.state === "read").flatMap((one) => one.faces).filter((one) => {
      const end = one.same_as || one.id;
      if (one.decision !== "none" || FACE_SIGN[one.state] !== "open" || seen.has(end)) return false;
      return Boolean(seen.add(end));
    });
    if (open.length) { toast(`${several(open.length, "log end", "log ends")} left to check`); go(`#/face/${open[0].id}`); } else go(back);
  }
  const decide = async (decision, log = null, reason = null) => {
    try { await yardSend("POST", `/faces/${face.id}/decision`, {decision, log, reason}); }
    catch (problem) {
      if (problem.code !== "reason_needed" || reason) throw problem;
      const why = await askWhy({title: decision === "confirmed" ? `How do you know that it is ${log}?` : decision === "rejected" ? "Why is this match refused?" : "Why does it stay open?",
        usual: {confirmed: ["I read its tag or number", "I compared the wood myself"], rejected: ["The wood is different", "Its number says otherwise"], left_open: ["Too little can be seen", "Will be checked at unloading"]}[decision]});
      if (!why) return;
      await decide(decision, log, why);
      return;
    }
    await next();
  };
  const number = el("input", {maxlength: "40", placeholder: "Log number or tag", autocapitalize: "characters", "aria-label": "Log number or tag"});
  const settled = face.decision !== "none" ? el("p", {class: "note"}, `${face.name}${face.code ? ` as ${face.code}` : ""} (${face.decided_by}).${face.note ? ` “${face.note}”` : ""}`) : null;
  const where = drawing(yardPhoto(photo.photo_id), [photo.width, photo.height], around([[face.x - face.d / 2, face.y - face.d / 2], [face.x + face.d / 2, face.y + face.d / 2]], [photo.width, photo.height], 1.1), "Where it lies in the photo", svgEl("circle", {class: "wood", cx: face.x, cy: face.y, r: face.d / 2}));
  const facts = candidate ? el("table", {class: "plain"}, el("tbody", {}, figureRow("Points that agree", String(candidate.points), `${review.accept_points} are enough without a person, fewer than ${review.review_points} say nothing`), figureRow("Diameter, length", `${centimetres(candidate.log.diameter_cm)}, ${metres(candidate.log.length_m)}`), figureRow("Status", statusOf(candidate.log)), figureRow("Zone", candidate.log.zone || "None"))) : null;
  const beside = candidates.filter((one, index) => index !== place).length;
  const others = beside ? section(candidate ? "Other logs it was compared with" : "The nearest, but too different", rows(...candidates.map((one, index) => (index === place ? null : el("button", {type: "button", class: "line pickline", onclick: () => { drawFace(isCurrent, review, index); scrollTo(0, 0); }}, cutFace(one.picture, "–"), el("span", {class: "grow code"}, one.log.code), el("span", {class: "muted small"}, `${one.points} points agree`)))).filter(Boolean))) : null;
  const main = [settled, el("div", {}, el("h2", {}, sign(signOfFace(face), face.name)), el("p", {}, face.reason), review.also ? el("p", {class: "muted"}, `This log end is on ${several(review.also, "other photo", "other photos")} too. Your answer holds there as well.`) : null),
    candidate ? pairPicture(face, candidate) : el("div", {class: "row"}, cutFace(face.picture, "?", "large"), el("p", {class: "grow muted"}, "No registered log shares enough of this wood to compare."))].filter(Boolean);
  const side = [facts, error, el("div", {class: "stackup"}, candidate && !(face.decision === "confirmed" && face.code === candidate.log.code) ? act(`It is ${candidate.log.code}`, error, () => decide("confirmed", candidate.log.code), likely(candidate) ? "primary" : null) : null,
    el("div", {class: "row even"}, act(likely(candidates[0]) ? "None of these logs" : "Not one of our logs", error, () => decide("rejected")), act("Leave it open", error, () => decide("left_open")))),
    el("form", {class: "row", onsubmit: async (event) => { event.preventDefault(); error.textContent = ""; try { await decide("confirmed", textFrom(number, "log number or tag").toUpperCase()); } catch (problem) { error.textContent = problem.message; } }}, el("div", {class: "grow"}, number), el("button", {}, "It is this one")), others];
  const spot = section("Where it lies", el("div", {class: "seen low"}, where.svg));
  yardPage({title: "Which log is it?", back, sub: el("span", {class: "sub"}, VIEW_NAMES[photo.view])}, ...(wide.matches ? [el("div", {class: "sides"}, el("div", {class: "stackup wide"}, ...main.filter(Boolean), spot), el("div", {class: "stackup wide"}, ...side.filter(Boolean)))] : [...main, ...side, spot]));
}
