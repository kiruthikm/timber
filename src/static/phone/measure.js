// Measuring one log: a photo of end A, a photo of end B, the length. The person can walk on while a photo is measured.
// Photos go through the outbox, so all of it also works without a connection; only registering needs the computer.
// Loaded before app.js, whose shared parts it uses.
"use strict";

const ENDS = ["A", "B"];
const STEP_WORDS = {A: "End A", B: "End B", length: "Length"};
const WHY_TAPE = ["No marker at hand", "The end cannot be photographed", "The end is broken or covered"];
const WHY_DRAWN = ["The line ran past the wood", "The line left out some wood", "Part of the face is covered"];
const WHY_AGAIN = ["The outline was wrong", "The log was cut again", "Checked with a better photo"];

// What a good photo looks like, drawn once instead of described at length.
function guidePicture() {
  const face = (x, y, r) => [svgEl("circle", {cx: x, cy: y, r, class: "g-wood"}), ...[0.72, 0.46, 0.2].map((part) => svgEl("circle", {cx: x, cy: y, r: r * part, class: "g-ring"}))];
  const board = (x, y, turn = "") => svgEl("g", {transform: `translate(${x} ${y}) ${turn}`}, svgEl("rect", {x: -15, y: -15, width: 30, height: 30, class: "g-paper"}), svgEl("path", {d: "M-11-11h22v22h-22zM-5-5v5h5v-5zM3 1v5h4v-5z", class: "g-marker", "fill-rule": "evenodd"}));
  const panel = (x, good, words, ...shapes) => svgEl("g", {transform: `translate(${x} 0)`}, ...shapes, svgEl("path", {d: "M4 84h112", class: "g-ground"}),
    svgEl("text", {x: 60, y: 103, class: good ? "g-good" : "g-bad"}, words));
  return svgEl("svg", {viewBox: "0 0 380 108", class: "guide", role: "img", "aria-label": "Hold the marker flat beside the cut face at the height of its middle. Not on the ground, and not turned."},
    panel(0, true, "Flat beside it", ...face(42, 50, 33), board(93, 50)), panel(130, false, "Not on the ground", ...face(42, 50, 33), board(96, 74, "skewX(-38) scale(1 .5)")), panel(260, false, "Not turned", ...face(42, 50, 33), board(93, 50, "scale(.42 1)")));
}

// The figures as they will be, worked out like on the server (src/yard/commercial.py). What counts is what the server saves.
function likelyFigures(log, length, settings) {
  const sizes = ENDS.map((name) => log && log.ends[name].accepted && log.ends[name].accepted.diameter_cm);
  if (sizes.some((size) => !size)) return null;
  const diameter = settings.rule_end === "average" ? (sizes[0] + sizes[1]) / 2 : Math.min(...sizes);
  const girth = Math.floor(Math.PI * diameter + 0.5);
  return {diameter, girth, end: settings.rule_end === "average" ? null : sizes[0] <= sizes[1] ? "A" : "B", cft: length ? girth * girth * length / 160000 * 35.315 : null};
}

function newMeasureScreen() { location.replace(`#/measure/${Outbox.newKey()}`); }

// ``key``: a log begun on this phone. ``id``: one the computer knows. ``again``: the one end of a registered log to measure anew.
async function measureScreen(isCurrent, {key = null, id = null, again = null}) {
  let draft = key ? Outbox.draft(key) : Outbox.drafts().find((one) => one.id === id) || null;
  if (draft) { key = draft.key; id = draft.id; }
  const lostIsFine = (problem) => { if (problem.lost) return null; throw problem; };
  const [found, answer] = await Promise.all([id ? yardApi(`/logs/${id}`).catch(lostIsFine) : null, yardSettings().catch(lostIsFine)]);
  if (!isCurrent()) return;
  let log = found;
  if (log && log.status !== "incomplete" && !again) { if (key) Outbox.forgetDraft(key); location.replace(`#/log/${log.id}`); return; }
  const settings = answer || {zones: [], species: [], usual_lengths_m: [], rule_end: "lower", rule_confirmed: false, marker_cm: null};
  const saved = {...(log ? {length_m: log.length_m, species: log.species, zone_id: log.zone_id, tag: log.tag, note: log.note} : {}), ...(draft ? draft.fields : {})};
  const about = (name) => `${key || id}/${name}`;
  let mode = null;  // "tap" or "draw" while the outline is being put right
  let drawnPoints = [];
  let timer = 0;
  let reason = null;  // for measuring a registered log again
  let shownPart = "";  // what the panel was drawn from, so that polling does not redraw it under a finger
  const links = new Map();  // photos still on the phone, as addresses

  const strip = el("div"), panel = el("div", {class: "stackup wide"}), error = errorBox(), foot = el("div", {class: "stackup"}), where = el("span", {class: "sub"}), name = el("h1", {});
  const local = (end) => Outbox.items().find((item) => item.about === about(end));
  function localPicture(end) {
    const item = local(end);
    if (!item) return null;
    if (!links.has(item.key)) links.set(item.key, URL.createObjectURL(item.file));
    return links.get(item.key);
  }
  const under = (end) => Boolean(local(end)) || Boolean(log && (log.ends[end].accepted || (log.ends[end].latest && log.ends[end].latest.state === "waiting")));
  let step = again || ENDS.find((end) => !under(end)) || "length";
  const partOf = (end) => (log ? log.ends[end].latest || log.ends[end].accepted : null);

  // --- sending
  async function take(end, file) {
    error.textContent = "";
    mode = null;
    try {
      if (again && !reason) { reason = await askWhy({title: `Why is end ${end} of ${log.code} measured again?`, usual: WHY_AGAIN}); if (!reason) return; }
      if (key && !again) await Outbox.saveDraft(key, fieldsNow());
      for (const old of Outbox.items().filter((item) => item.about === about(end) && item.key !== Outbox.sending())) await Outbox.forget(old.key);  // the new photo takes its place
      await Outbox.add({path: `/yard/logs/${key && !again ? "{log}" : id}/ends/${end}/photo`, form: {reason}, file, what: `End ${end} of ${log ? log.code : "a new log"}`, draft: again ? null : key, about: about(end)});
    } catch (problem) { error.textContent = problem.message; }
    draw(true);
  }
  // Outlining again, or a tape: small requests that go straight to the computer.
  async function ask(end, way, data) {
    error.textContent = "";
    if (again && !data.reason) { reason = reason || await askWhy({title: `Why is end ${end} of ${log.code} measured again?`, usual: WHY_AGAIN}); if (!reason) return; }
    log = await yardSend("POST", `/logs/${log.id}/ends/${end}/${way}`, {client_key: Outbox.newKey(), ...data, reason: data.reason || reason});
    mode = null;
    drawnPoints = [];
    draw(true);
    poll();
  }
  function poll() {
    clearTimeout(timer);
    if (!isCurrent() || !log || !ENDS.some((end) => log.ends[end].latest && log.ends[end].latest.state === "waiting")) return;
    timer = setTimeout(async () => {
      const next = await yardApi(`/logs/${log.id}`).catch(() => null);
      if (!isCurrent()) return;
      if (next && next.version >= log.version) { log = next; draw(); }  // not one that was asked for before the last save
      poll();
    }, 1200);
  }

  // --- the panel of one end
  const camera = (end, text, kind) => filePicker([icon("camera"), text], {accept: "image/*", capture: "environment"}, (file) => take(end, file), kind);
  const stored = (end) => filePicker("Choose a photo", {accept: "image/*"}, (file) => take(end, file), "plain");
  const tapeButton = (end) => act("Use a tape instead", error, async () => {
    if (!log) throw new Error("Take a photo first. It is what the log is recognised by later; the size can then come from the tape.");
    const girth = el("input", {...DIGITS, inputmode: "decimal", placeholder: "For example 118"});
    const why = await askWhy({title: `Girth of end ${end} from a tape`, hint: "Pull the tape tight round the wood at the end.", fields: [el("label", {}, "Girth in centimetres", girth)], usual: WHY_TAPE});
    if (why === null) return;
    const value = Number(girth.value.trim().replace(",", "."));
    if (!(value >= 25 && value <= 500)) throw new Error("The girth must be between 25 and 500 cm.");
    await ask(end, "tape", {girth_cm: value, reason: why});
  }, "plain");
  const goOn = (kind = "primary") => {
    if (again) return el("a", {class: `button ${kind}`, href: `#/log/${id}`}, "Back to the log");
    const next = step === "A" ? "B" : "length";
    return el("button", {type: "button", class: kind, onclick: () => goTo(next)}, step === "A" ? "Go to end B" : "Enter the length");
  };

  function endPanel(end) {
    const picture = localPicture(end), part = partOf(end);
    if (picture) {
      const item = local(end);
      if (item.state === "refused") return [[el("img", {class: "preview", src: picture, alt: `Your photo of end ${end}`}), el("p", {class: "attention"}, item.problem)], [...camera(end, "Take it again", "primary"), act("Delete this photo", error, () => Outbox.forget(item.key), "plain")]];
      return [[el("img", {class: "preview", src: picture, alt: `Your photo of end ${end}`}), el("div", {class: "busy", role: "status"}, Outbox.connected() ? "Sending the photo" : "Kept on this phone until there is a connection"), el("p", {class: "muted small"}, "You can walk on meanwhile."), el("div", {}, ...camera(end, "Take it again", "plain"))], [goOn()]];
    }
    if (!part || (part.source === "tape" && !part.photo_id)) {
      const open = remembered("guide") !== "short";
      return [[part ? el("p", {}, `Measured with a tape: ${centimetres(part.diameter_cm)}. There is no photo to recognise this end by.`) : null,
        el("details", {class: "howto", open: open ? "" : null, ontoggle: (event) => remember("guide", event.target.open ? "" : "short")}, el("summary", {}, "How to take the photo"), guidePicture(),
          el("ol", {class: "how"}, ...[`Stand square to the end, about 3 metres away. Zoom in until it fills the photo.`, `Hold the ${settings.marker_cm ? `${settings.marker_cm} cm ` : ""}marker flat beside the face, at the height of its middle.`, "All of the face and all of the marker must show."].map((text) => el("li", {}, text))),
          el("p", {class: "small"}, "Never go near a moving machine or a loose pile for a photo.")),
        el("div", {class: "row wrap links"}, ...stored(end), tapeButton(end))], camera(end, `Take the photo of end ${end}`, "primary")];
    }
    if (part.state === "waiting") return [[el("img", {class: "preview", src: yardPhoto(part.photo_id), alt: `Photo of end ${end}`}), el("div", {class: "busy", role: "status"}, `Measuring end ${end}`), el("p", {class: "muted small"}, "You can walk on meanwhile.")], [goOn()]];
    return measuredPanel(end, part);
  }

  function measuredPanel(end, part) {
    if (mode) return mode === "tap" ? tapPanel(end, part) : drawPanel(end, part);
    const good = part.state === "accepted";
    const nodes = [];
    if (part.photo_size) {
      const points = [...part.outline, ...part.markers.flatMap((marker) => marker.corners)];
      nodes.push(el("div", {class: "seen"}, photoOf(end, part, points.length ? around(points, part.photo_size) : [0, 0, ...part.photo_size]).svg));
    }
    else if (part.photo_id) nodes.push(el("img", {class: "preview", src: yardPhoto(part.photo_id), alt: `Photo of end ${end}`}));
    const retake = part.checks.filter((check) => check.severity === "retake"), notes = part.checks.filter((check) => check.severity !== "retake");
    const kept = good ? null : log.ends[end].accepted;  // a photo that is refused takes nothing away
    if (!good) nodes.push(el("div", {class: "stackup"}, el("h2", {}, sign("open", kept ? "This photo does not count" : `End ${end} is not measured yet`)), ...retake.map((check) => el("p", {}, check.message)),
      kept ? el("p", {class: "muted"}, `End ${end} stays at ${centimetres(kept.diameter_cm)}.`) : null));
    else nodes.push(el("div", {class: "stackup"}, el("div", {class: "row spread base"}, el("h2", {}, sign("sure", `End ${end}`)), el("strong", {class: "large-number"}, centimetres(part.diameter_cm))),
      el("p", {class: "muted small"}, part.source === "tape" ? "From the tape." : `Give or take ${part.error_cm.toFixed(1)} cm. Check that the line follows the edge of the wood.`), ...notes.map((check) => el("p", {class: "small"}, check.message))));
    if (part.twin) nodes.push(el("a", {class: "note twin", href: `#/log/${part.twin.log_id}`}, el("strong", {}, `This looks like ${part.twin.code}.`), ` ${part.twin.points} points of the wood agree. Check that the log is not registered already.`));
    const fix = part.photo_size ? [act("The outline is wrong", error, async () => { mode = "tap"; draw(true); }, "plain")] : [];
    if (retake.some((check) => check.code === "other_log") && !(part.twin && part.twin.state === "accepted")) fix.push(act(`It is ${log.code} all the same`, error, async () => {
      const why = await askWhy({title: `How do you know that it is ${log.code}?`, hint: "If it was cut again, change its length too.", usual: ["I read its number or tag", "The log was cut again", "Its ends have dried and cracked"]});
      if (why) await ask(end, "outline", {same_log: true, reason: why});
    }, "plain"));
    nodes.push(el("div", {class: "row wrap links"}, ...fix, ...(good ? camera(end, "Take it again", "plain") : stored(end)), good && part.source === "tape" ? null : tapeButton(end)));
    return [nodes, good ? [goOn()] : [...camera(end, "Take it again", "primary"), again ? null : goOn("plain")]];
  }

  // Two ways to put a wrong outline right: tap on the right face, or draw round it.
  const photoOf = (end, part, view) => drawing(yardPhoto(part.photo_id), part.photo_size, view, `End ${end} with the outline that was measured`, ...outlineShapes(part));
  const leaveIt = () => act("Leave it as it was", error, async () => { mode = null; draw(true); }, "plain");
  function tapPanel(end, part) {
    const photo = photoOf(end, part, [0, 0, ...part.photo_size]);
    part.choices.forEach((choice) => photo.layer.append(svgEl("polygon", {class: "other", points: flat(choice.outline)})));
    photo.svg.addEventListener("click", (event) => working(photo.svg, error, () => ask(end, "outline", {tap: photo.at(event)}))());
    return [[el("div", {class: "seen choosing"}, photo.svg), el("p", {role: "status"}, "Tap in the middle of the cut face that belongs to this log.")],
      [act("Draw the outline by hand", error, async () => { mode = "draw"; drawnPoints = []; draw(true); }), leaveIt()]];
  }
  function drawPanel(end, part) {
    const photo = photoOf(end, part, part.outline.length ? around(part.outline, part.photo_size, 0.35) : [0, 0, ...part.photo_size]);
    const dots = svgEl("g"), count = el("p", {role: "status"}), size = Number(photo.svg.getAttribute("viewBox").split(" ")[2]) / 110;
    const undo = act("Take back the last point", error, async () => { drawnPoints.pop(); redraw(); });
    const done = act("Measure this outline", error, async () => {
      const why = await askWhy({title: "Why is it drawn by hand?", usual: WHY_DRAWN});
      if (why) await ask(end, "outline", {drawn: drawnPoints, reason: why});
    }, "primary");
    function redraw() {
      dots.replaceChildren(svgEl(drawnPoints.length > 2 ? "polygon" : "polyline", {class: "wood", points: flat(drawnPoints)}), ...drawnPoints.map(([x, y]) => svgEl("circle", {class: "dot", cx: x, cy: y, r: size})));
      count.textContent = drawnPoints.length < 8 ? `Tap round the edge of the wood, in order. ${drawnPoints.length} of at least 8 points.` : `${drawnPoints.length} points. Tap more, or measure it.`;
      done.disabled = drawnPoints.length < 8;
      undo.hidden = !drawnPoints.length;
    }
    photo.layer.replaceChildren(...part.markers.map((marker) => svgEl("polygon", {class: "marker", points: flat(marker.corners)})), dots);
    photo.svg.addEventListener("click", (event) => { drawnPoints.push(photo.at(event)); redraw(); });
    redraw();
    return [[el("div", {class: "seen choosing"}, photo.svg), count, el("div", {}, undo)], [done, leaveIt()]];
  }

  // --- the last part: length and what else is known
  const last = {length: remembered("length"), species: remembered("species"), zone: remembered("zone")};  // logs come in series
  const length = el("input", {...DIGITS, inputmode: "decimal", placeholder: "3.80", value: String(saved.length_m || last.length || (settings.usual_lengths_m.length === 1 ? settings.usual_lengths_m[0] : ""))});
  const species = el("input", {maxlength: "60", list: "species-known", placeholder: "Teak", value: saved.species || last.species || ""});
  const tag = el("input", {maxlength: "40", placeholder: "Only if it carries one", value: saved.tag || ""}), note = el("input", {maxlength: "500", value: saved.note || ""});
  let zone = saved.zone_id || (settings.zones.some((one) => String(one.id) === last.zone) ? Number(last.zone) : null);
  const figures = el("div", {role: "status"});
  const typedLength = () => { const value = Number(length.value.trim().replace(",", ".")); return value >= 0.3 && value <= 20 ? value : null; };
  function fieldsNow() {
    return {length_m: typedLength(), species: species.value.trim() || null, tag: tag.value.trim() || null, note: note.value.trim() || null, ...(zone ? {zone_id: zone} : {})};
  }
  let saving = 0, lastSave = Promise.resolve();
  function changed() {
    drawFigures();
    clearTimeout(saving);
    saving = setTimeout(keep, 700);
  }
  function keep() {
    clearTimeout(saving);
    if (again || !(log || draft || (key && Outbox.draft(key)))) return Promise.resolve();
    if (key) return Outbox.saveDraft(key, fieldsNow()).catch((problem) => { error.textContent = problem.message; });
    // One after the other. On a slow connection a person's own last change would look like somebody else's.
    lastSave = lastSave.then(() => yardSend("PATCH", `/logs/${id}`, {version: log.version, ...fieldsNow()})).then((next) => { log = next; }).catch(async (problem) => {
      error.textContent = problem.message;
      if (problem.code === "changed_meanwhile") log = await yardApi(`/logs/${id}`).catch(() => log);
    });
    return lastSave;
  }
  const form = el("div", {class: "stackup wide"}, el("label", {}, "Length in metres", length), el("div", {class: "row wrap chips"}, ...(settings.usual_lengths_m.length > 1 ? settings.usual_lengths_m.map((value) => el("button", {type: "button", onclick: () => { length.value = String(value); changed(); }}, metres(value))) : [])),
    figures, el("div", {class: "pair"}, el("label", {}, "Species", species), el("label", {}, "Zone", selectBox("Zone", [["", "None"], ...settings.zones.map((one) => [one.id, one.name])], zone ?? "", (value) => { zone = value ? Number(value) : null; changed(); }))),
    el("datalist", {id: "species-known"}, ...settings.species.map((value) => el("option", {value}))),
    el("details", {class: "fold", open: saved.tag || saved.note ? "" : null}, el("summary", {}, "Tag and note"), el("div", {class: "stackup wide"}, el("label", {}, "Tag", tag), el("label", {}, "Note", note))));
  for (const input of [length, species, tag, note]) input.addEventListener("input", changed);
  function drawFigures() {
    const likely = likelyFigures(log, typedLength(), settings);
    if (!likely) { figures.replaceChildren(); return; }
    figures.replaceChildren(el("table", {class: "plain figures-of"}, el("tbody", {}, figureRow("Diameter that counts", centimetres(likely.diameter), likely.end ? `the smaller end, ${likely.end}` : "average of both ends"), figureRow("Girth", `${likely.girth} cm`),
      figureRow("Volume", el("strong", {class: "large-number"}, likely.cft ? `${cft(likely.cft)} CFT` : "Enter the length")))), ...(settings.rule_confirmed ? [] : [el("p", {class: "muted small"}, RULE_NOTE)]));
  }
  function lastPanel() {
    drawFigures();
    const missing = ENDS.filter((end) => !(log && log.ends[end].accepted));
    const busy = ENDS.filter((end) => local(end) || (log && log.ends[end].latest && log.ends[end].latest.state === "waiting"));
    const redo = missing.filter((end) => !busy.includes(end));
    const weak = log && !missing.length && log.biometric !== "good" ? ENDS.filter((end) => !log.ends[end].face || !log.ends[end].face.good) : [];
    const words = redo.length ? el("p", {class: "attention"}, sign("open", `${redo.map((end) => `End ${end}`).join(" and ")} still ${redo.length > 1 ? "have" : "has"} to be measured.`))
      : busy.length ? el("p", {class: "muted"}, Outbox.connected() ? `${busy.map((end) => `End ${end}`).join(" and ")} ${busy.length > 1 ? "are" : "is"} still being measured. You can go on with the next log and register this one from the start page.`
        : "The photos wait for a connection. Go on with the next log. This one stays under “Not finished” on the start page.")
        : weak.length ? el("p", {class: "small"}, sign("open", `End ${weak.join(" and ")} shows too little of the wood to recognise the log by later. A sharper photo from closer helps, but you can register it as it is.`)) : null;
    const nextLog = act("Go on with the next log", error, async () => { await keep(); newMeasureScreen(); }, "primary");
    const register = act(log ? `Register ${log.code}` : "Register", error, () => registerNow(), "primary");
    return [[form, words], redo.length ? [el("button", {type: "button", class: "primary", onclick: () => goTo(redo[0])}, `Go to end ${redo[0]}`)] : busy.length ? [nextLog] : [register]];
  }
  async function registerNow(reasons = {}) {
    const fields = fieldsNow();
    if (!fields.length_m) { length.focus(); throw new Error("Enter the length in metres, from 0.3 to 20."); }
    clearTimeout(saving);
    await lastSave;
    try { log = await yardSend("POST", `/logs/${log.id}/register`, {...fields, ...reasons}); }
    catch (problem) {
      if (problem.code === "ends_differ") {
        const why = await askWhy({title: problem.message, hint: "If one of them is the end of another log, go back and take its photo again.", usual: ["Both ends were checked", "It is much thicker at the root"], button: "Register it"});
        if (why) await registerNow({...reasons, ends_reason: why});
        return;
      }
      if (problem.code !== "twin") throw problem;
      const twin = ENDS.map((end) => log.ends[end].accepted && log.ends[end].accepted.twin).find(Boolean);
      const reason2 = await askWhy({title: problem.message, hint: "If it is the same log, go back and cancel this one. If not, say how you know.", usual: ["I compared both logs, they are different"], button: "Register it",
        fields: twin ? [el("div", {class: "row"}, ...ENDS.map((end) => cutFace(log.ends[end].face && log.ends[end].face.picture, end)), el("a", {class: "grow", href: `#/log/${twin.log_id}`, target: "_blank"}, `Look at ${twin.code}`))] : []});
      if (reason2) await registerNow({...reasons, twin_reason: reason2});
      return;
    }
    remember("length", String(fields.length_m));
    remember("species", fields.species || "");
    remember("zone", String(fields.zone_id || ""));
    if (key) await Outbox.forgetDraft(key);
    registered();
  }
  function registered() {
    cleanUp();
    onLeave = null;  // nothing is left to keep
    yardPage({title: "Registered", back: "#/", foot: [el("a", {class: "button primary", href: "#/measure"}, "Measure the next log"), el("a", {class: "button plain", href: `#/log/${log.id}`}, `Open ${log.code}`)]},
      logStrip(log), el("div", {class: "stackup wide"}, el("h2", {}, sign("sure", `${log.code} is in the yard`)), el("strong", {class: "large-number"}, `${cft(log.cft)} CFT`)), el("p", {}, sign(...BIOMETRIC[log.biometric])));
  }
  async function giveUp() {
    const why = await askWhy({title: "Give up this log?", hint: "Its number is not used again. The photos stay in the history.", usual: ["Begun by mistake", "Registered already"], button: "Give it up"});
    if (!why) return;
    if (log) await yardSend("POST", `/logs/${log.id}/void`, {reason: why});
    for (const item of Outbox.items().filter((one) => one.draft === key && key)) await Outbox.forget(item.key);
    cleanUp();
    onLeave = null;
    if (key) await Outbox.forgetDraft(key);
    go("#/");
  }

  // --- drawing
  function goTo(next) { step = next; mode = null; draw(true); scrollTo(0, 0); }
  function draw(always = false) {
    if (!isCurrent()) return;
    name.textContent = log ? log.code : "A new log";
    name.className = log ? "code" : "";
    where.textContent = again ? "Measure again" : STEP_WORDS[step];
    const known = log && {...log, length_m: typedLength(), chosen_end: (likelyFigures(log, null, settings) || {}).end};
    strip.replaceChildren(logStrip(known || {length_m: typedLength()}, {now: step === "length" ? null : step, pictures: Object.fromEntries(ENDS.map((end) => [end, localPicture(end)]).filter(([, address]) => address)), words: Object.fromEntries(ENDS.filter(local).map((end) => [end, local(end).state === "refused" ? "Take again" : Outbox.connected() ? "Sending" : "Not sent yet"])), pick: again ? null : goTo}));
    const part = JSON.stringify([step, mode, step === "length" ? [log && log.biometric, ...ENDS.map((end) => [local(end) && local(end).state, partOf(end) && [partOf(end).id, partOf(end).state]]), Outbox.connected()]
      : [local(step) && [local(step).key, local(step).state, Outbox.connected()], partOf(step) && [partOf(step).id, partOf(step).state]]]);
    if (!always && part === shownPart) return;
    shownPart = part;
    const [nodes, buttons] = step === "length" ? lastPanel() : endPanel(step);
    panel.replaceChildren(...nodes.filter(Boolean));
    foot.replaceChildren(...buttons.filter(Boolean));
  }
  const stopListening = Outbox.listen((event) => {
    if (!isCurrent()) return;
    if (event && event.sent.about && ENDS.some((end) => about(end) === event.sent.about)) { log = event.answer; id = log.id; poll(); }
    draw();
  });
  function cleanUp() { stopListening(); clearTimeout(timer); links.forEach((link) => URL.revokeObjectURL(link)); links.clear(); }
  onLeave = () => { cleanUp(); if (saving) keep(); };
  yardPage({title: "Measure a log", heading: name, sub: where, back: again ? `#/log/${id}` : "#/", foot: [error, foot]}, strip, panel, again ? null : el("div", {}, act("Give up this log", error, giveUp, "plain muted")));
  draw(true);
  poll();
}
