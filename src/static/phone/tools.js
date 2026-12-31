// The office's tools: count one photo, read yard tags, count from a video or a camera; and older loads, followed set by set.
// Loaded before app.js, whose shared parts it uses.
"use strict";

const TOOLS = [
  ["photo", "camera", "Single photo", "Count the logs in one photo and make a tally sheet, without a consignment."],
  ["tags", "tag", "Yard tags", "Read the numbers on the yellow tags in a yard photo."],
  ["video", "video", "Loading video", "Count the logs loaded in a recorded video."],
  ["live", "live", "Live camera", "Count from a camera while the truck is loaded."],
];

// A page of the office. Somebody from the yard who follows a link to one goes back to the list.
const officeOnly = (draw) => (...args) => {
  if (isOffice()) return draw(...args);
  toast("Only the office can use this page.");
  location.replace("#/");
};

function toolPage(title, ...nodes) {
  show(title, wide.matches ? el("header", {}, el("div", {class: "row"}, el("a", {class: "back", href: "#/tools", "aria-label": "Back"}, icon("back", 24)), el("h1", {class: "large"}, title))) : header(title, "", "#/tools"), el("main", {}, ...nodes.filter(Boolean)));
}

function toolsScreen() {
  const line = (href, name, title, text, props = {}) => el("a", {class: "card toolcard", href, ...props}, icon(name, 26),
    el("span", {class: "stackup"}, el("span", {class: "strong"}, title), el("span", {class: "muted small"}, text)));
  show("Tools", header("Tools", "", "#/"), el("main", {class: "toollist"}, ...TOOLS.map(([tab, name, title, text]) => line(`#/tools/${tab}`, name, title, text)),
    line("#/study", "ends", "Field study", "Measure logs with a tape and photograph them again, to find out how good the app is."),
    line("/size-board.pdf", "sheet", "Marker to print", "The size board. Hold it level with the log ends in every photo.", {target: "_blank"}),
    line("#/people", "person", "People and phones", "Who may sign in, and how to open the app on a phone.")));
}

// ---- Shared parts
const warning = (text) => el("div", {class: "warn"}, text);
const shot = (src, alt) => el("a", {class: "shot", href: src, target: "_blank"}, el("img", {src, alt}));
const fact = (value, text) => el("div", {}, el("strong", {}, value), el("span", {}, text));
const newTab = (href, text) => el("a", {href, target: "_blank"}, text);
const fold = (title, ...nodes) => el("details", {class: "card"}, el("summary", {}, title), el("div", {class: "pad stackup wide"}, ...nodes));
const countdown = (text) => el("div", {class: "card pad busy", role: "status"}, text);

// The box to choose a file with. set(file) shows which one was chosen.
function dropBox(name, title, hint, attributes, onFile) {
  const [strong, muted] = [el("strong", {}, title), el("span", {}, hint)];
  const [button, input] = filePicker([icon(name, 26), el("span", {class: "stackup"}, strong, muted)], attributes, onFile, "drop");
  const set = (file) => {
    button.classList.toggle("chosen", Boolean(file));
    strong.textContent = file ? file.name : title;
    muted.textContent = file ? "Choose another one" : hint;
  };
  return {nodes: [button, input], button, set};
}

// The server drops an upload that is too large half-way, which a browser reports as a lost connection: say why first.
async function sendFile(url, file, kind, more = {}) {
  const limit = limits[kind];
  if (limit && file.size > limit * 1048576) throw new Error(`This file is too large (${Math.ceil(file.size / 1048576)} MB). The limit is ${limit} MB.`);
  const body = new FormData();
  body.append("file", file);
  for (const [key, value] of Object.entries(more)) body.append(key, value);
  return api(url, {method: "POST", body});
}

const remembered = (key) => { try { return localStorage.getItem(`timber.${key}`) || ""; } catch { return ""; } };  // a private window may refuse
const remember = (key, value) => { try { localStorage.setItem(`timber.${key}`, value); } catch { /* only a convenience */ } };

// ---- Single photo
function photoScreen(isCurrent) {
  const result = el("div", {class: "stackup wide"});
  const error = errorBox();
  async function count(file, force = false) {
    if (unsaved && !confirm("Leave the rings you changed without saving them?")) return;
    unsaved = false;
    onResize = null;
    error.textContent = "";
    picker.set(file);
    picker.button.disabled = true;
    result.replaceChildren(countdown("Counting the logs. This takes about 15 seconds."));
    try {
      const data = await sendFile(`/analyze/rear-image?force=${force}`, file, "photo");
      if (!isCurrent()) return;
      if (data.metadata.stack_rejected) result.replaceChildren(...noStack(data, () => count(file, true)));
      else if (data.metadata.too_few_to_tell) result.replaceChildren(...noStack(data, () => showPhotoResult(result, data)));
      else showPhotoResult(result, data);
    } catch (problem) {
      result.replaceChildren();
      error.textContent = problem.message;
    } finally { picker.button.disabled = false; }
  }
  const picker = dropBox("camera", "Choose or take a photo", "The loaded truck from behind, with the cut ends facing you.", {accept: "image/*"}, (file) => count(file));
  toolPage("Single photo", el("div", {class: "toolform stackup"}, ...picker.nodes, error), result);
}

// Such a photo is often a yard shot, so the server also sends any yard tags it finds.
function noStack(data, again) {
  const sideView = (data.metadata.photo_checks || []).find((check) => check.code === "wrong_view");
  const few = data.metadata.too_few_to_tell && `Only ${data.total_count} round ${data.total_count === 1 ? "shape was" : "shapes were"} found. That is too few to tell whether this is a stack of logs.`;
  return [
    el("div", {class: "verdict"}, icon("warn", 26), el("div", {}, el("h2", {}, "No count for this photo"),
      el("div", {}, few || (sideView ? sideView.message : "No stack of logs was found. Take the photo from behind the truck, with the cut ends facing you.")))),
    el("div", {}, el("button", {type: "button", onclick: again}, "It is a stack, count it anyway")),
    ...(data.yard_tags ? [el("p", {}, "This photo has yard tags. Only logs with a tag are counted here."), ...tagNodes(data.yard_tags)]
      : [shot(data.source_image_url, "The photo you chose")]),
  ];
}

// Draws the count of a photo into ``place``: the photo with its rings, and beside it what to know, the sizes and the tally sheet.
function showPhotoResult(place, data, onSaved = null) {
  const editor = photoEditor(data, onSaved);
  const notes = photoNotes(data);
  if (!wide.matches && notes[0].matches(".verdict")) editor.under.splice(2, 0, notes.shift());  // on a phone, right under the count
  place.replaceChildren(el("div", {class: wide.matches ? "columns check" : "stackup wide"},
    el("section", {class: "card viewer", "aria-label": "Photo with its rings"}, editor.frame, el("div", {class: "pad stackup wide"}, ...editor.under)),
    el("div", {class: "stackup wide"}, ...notes, ...editor.beside)));
  editor.size();
  onResize = editor.size;
}

function photoNotes(data) {
  const {photo_checks: checks = [], detection_method: found, model_skipped: skipped, looks_like_stack: stack} = data.metadata;
  const again = (checks || []).filter((check) => check.severity === "retake");
  const notes = (checks || []).filter((check) => check.severity !== "retake").map((check) => check.message);
  const byModel = found.primary + (found.outline || 0);
  const nodes = [];
  if (stack === false) nodes.push(warning("The rings differ a lot in size and overlap, which log ends do not. The count is probably wrong. Check that this is a truck from behind."));
  if (skipped) nodes.push(warning("This computer was low on memory, so the logs were found by their round shape only. Close other programs and count the photo again."));
  else if (found.total > 0 && !byModel) nodes.push(warning(`The model found no logs. All ${found.total} rings come from round shapes, which need not be logs.`));
  if (again.length) {
    nodes.unshift(el("div", {class: "verdict"}, icon("warn", 26), el("div", {class: "stackup"}, el("h2", {}, "Take this photo again"), ...again.map((check) => el("div", {}, check.message)))));
  }
  nodes.push(fold("About this photo", ...(notes.length ? notes : again.length ? [] : ["No problems found: not blurred, dark or cut off."]).map((text) => el("p", {}, text)),
    el("p", {class: "muted small"}, skipped ? "The model did not run." : `${byModel} found by the model, ${found.total - byModel} by round shape only.`),
    el("div", {class: "row wrap small"}, newTab(data.annotated_image_path, "Photo with the first rings"), newTab(data.report_path, "Technical report"))));
  return nodes;
}

// The rings of one photo, to correct; the sizes and volumes they give; and the tally sheet made from them.
function photoEditor(data, onSaved) {
  const {image_width: width, image_height: height, scale: seen = null, count_floor_logs: floorSetting} = data.metadata;
  const typical = data.median_diameter_px || Math.min(width, height) * 0.07;
  const first = () => data.logs.map((log) => ({id: log.log_id, x: log.center_xy[0], y: log.center_xy[1], diameter_px: log.diameter_px,
    location: log.location, thin: log.size_flag === "THIN", source: "detected", removed: false}));
  let marks = first();
  let ref = null;  // the measuring line, in photo pixels
  let mode = "tap";
  let state = "found by the app";
  const kept = () => marks.filter((mark) => !mark.removed);

  const layer = svgEl("g");
  const refLine = svgEl("line", {visibility: "hidden"});
  const ghost = svgEl("circle", {r: 0});
  const ghostLine = svgEl("line", {visibility: "hidden"});
  const svg = svgEl("svg", {viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": "Photo with a ring on every log"},
    svgEl("image", {href: data.source_image_url, width, height}), layer, refLine, svgEl("g", {class: "added"}, ghost), ghostLine);
  const frame = el("div", {class: "photo"}, svg);
  const view = photoView(frame, svg, {width, height, marks}, typical);

  // ---- Sizes. The arithmetic is the tally sheet's own (src/export_xlsx.py): the girth in whole cm, and the volumes from it.
  const SHEET_ICBM_DIVISOR = 160000;
  const SHEET_JAS_DIVISOR = 0.7854;
  const SHEET_CFT_PER_CBM = 35.315;
  const FT_PER_M = 3.280839895;
  const factor = data.metadata.volume_correction_factor > 0 ? data.metadata.volume_correction_factor : 1;
  const errorPct = data.metadata.volume_error_pct;
  const number = (props) => el("input", {type: "text", inputmode: "decimal", autocomplete: "off", ...props});
  const value = (input) => Number(input.value.trim().replace(",", ".")) || 0;
  const lengthBox = number({value: data.metadata.log_length_m || remembered("length")});
  const unit = el("select", {"aria-label": "Unit of the length"}, el("option", {value: "m"}, "metres"), el("option", {value: "ft"}, "feet"));
  if (!data.metadata.log_length_m && remembered("length")) unit.value = remembered("unit") || "m";
  if (!lengthBox.value) usualLengths().then(({default_m: usual}) => { if (usual && !lengthBox.value) { lengthBox.value = usual; draw(); } });
  const board = seen && seen.source === "reference_board" ? seen : null;
  const from = el("select", {}, board ? el("option", {value: "board"}, "Size board in the photo") : null,
    data.metadata.pixel_to_cm ? el("option", {value: "camera"}, "Fixed camera setup") : null,
    el("option", {value: "typical"}, "Width of a middle-sized log"), el("option", {value: "reference"}, "Line I draw on the photo"));
  const scaleBox = number({});
  const scaleName = el("span");
  const scaleLabel = el("label", {}, scaleName, scaleBox);
  const sizeNote = el("div", {class: "muted small"});
  const middleOf = (sizes) => {
    const sorted = [...sizes].sort((a, b) => a - b);
    const half = sorted.length >> 1;
    return !sorted.length ? null : sorted.length % 2 ? sorted[half] : (sorted[half - 1] + sorted[half]) / 2;
  };
  function scaleNow() {
    const middle = middleOf(kept().filter((mark) => mark.location === "stack" && mark.diameter_px).map((mark) => mark.diameter_px));
    const typed = value(scaleBox);
    const cmPerPx = from.value === "board" ? board.cm_per_px : from.value === "camera" ? data.metadata.pixel_to_cm
      : !(typed > 0) ? null : from.value === "typical" ? middle && typed / middle
        : ref && typed / (Math.hypot(ref.x2 - ref.x1, ref.y2 - ref.y1) || NaN);
    return {cmPerPx: cmPerPx > 0 ? cmPerPx : null, middle};
  }
  // Every log from its own ring; only one without a ring round it has the middle size.
  function sheetNow() {
    const length = value(lengthBox) / (unit.value === "ft" ? FT_PER_M : 1);
    const {cmPerPx, middle} = scaleNow();
    const all = kept();
    if (!(length > 0) || !cmPerPx || !all.length || (all.some((mark) => !mark.diameter_px) && !middle)) return null;
    const rows = all.map((mark) => {
      const item = {mark, cm: (mark.diameter_px || middle) * cmPerPx, estimated: !mark.diameter_px};
      const girth = Math.floor(Math.PI * item.cm + 0.5);
      const icbm = girth * girth * length / SHEET_ICBM_DIVISOR * factor;
      return {...item, girth, icbm, jas: icbm / SHEET_JAS_DIVISOR, cft: icbm * SHEET_CFT_PER_CBM};
    });
    const sum = (key) => rows.reduce((total, row) => total + row[key], 0);
    return {length, cmPerPx, middle: middle && middle * cmPerPx, rows, icbm: sum("icbm"), jas: sum("jas"), cft: sum("cft")};
  }
  function drawSizes(sheet) {
    scaleLabel.hidden = ["board", "camera"].includes(from.value);
    scaleName.textContent = from.value === "typical" ? "Its width, cm" : "Real length of the line, cm";
    const lines = [];
    if (sheet) {
      const guessed = sheet.rows.filter((row) => row.estimated).length;
      if (sheet.middle) lines.push(`Middle log: ${sheet.middle.toFixed(1)} cm wide.`);
      if (errorPct > 0) lines.push(`Likely between ${cft(sheet.cft * (1 - errorPct / 100))} and ${cft(sheet.cft * (1 + errorPct / 100))} CFT.`);
      if (factor !== 1) lines.push(`Volumes are multiplied by ${factor}, from loads measured with a tape.`);
      if (guessed) lines.push(`${logs(guessed)} without a ring round ${guessed === 1 ? "it has" : "them have"} the middle size.`);
    } else if (from.value === "reference" && !ref) lines.push("Choose Measuring line under the photo and drag along something of known length, level with the log ends.");
    else lines.push("Type the length and the size to get the girths and the CFT.");
    if (from.value === "typical") lines.push("A size board in the photo is more exact than a typed width.");
    if (seen && seen.warning && (from.value === "board" || !board)) lines.push(seen.warning);
    sizeNote.replaceChildren(...lines.map((text) => el("p", {}, text)));
  }
  const sizesCard = el("section", {class: "card pad stackup wide"}, el("h2", {class: "minor"}, "Sizes"),
    el("div", {class: "row end"}, el("label", {class: "grow"}, "Log length", lengthBox), el("div", {class: "grow"}, unit)),
    el("label", {}, "Size taken from", from), scaleLabel, sizeNote);
  from.addEventListener("input", () => { scaleBox.value = ""; });
  for (const control of [lengthBox, unit, from, scaleBox]) {
    control.addEventListener("input", () => { remember("length", lengthBox.value); remember("unit", unit.value); draw(); });
  }

  // ---- Tally sheet
  const party = el("input", {maxlength: "40", value: remembered("party")});
  const truck = el("input", {maxlength: "40", placeholder: "TN 00 AB 1234", autocapitalize: "characters"});
  const today = new Date();
  const day = el("input", {type: "date", value: [today.getFullYear(), today.getMonth() + 1, today.getDate()].map((part) => String(part).padStart(2, "0")).join("-")});
  const sheetError = errorBox();
  const download = el("button", {type: "button", class: "primary"}, icon("down"), "Download tally sheet");
  const lines = el("tbody");
  const sums = el("tr");
  const sheetTitle = el("summary");
  const sheetCard = el("details", {class: "card every", open: ""}, sheetTitle,
    el("div", {class: "pad stackup wide"}, el("div", {class: "row wrap"}, el("label", {class: "grow"}, "Truck number", truck), el("label", {class: "grow"}, "Party", party)),
      el("label", {}, "Date", day), sheetError, download),
    el("div", {class: "scroll", tabindex: 0, role: "region", "aria-label": "Every log"}, el("table", {},
      el("thead", {}, el("tr", {}, ...["No.", "Girth, cm", "ICBM", "JAS CBM", "CFT", "Girth from"].map((name) => el("th", {scope: "col"}, name)))), lines, el("tfoot", {}, sums))));
  function drawSheet(sheet) {
    sheetCard.hidden = !sheet;
    if (!sheet) return;
    sheetTitle.textContent = `Tally sheet: ${logs(sheet.rows.length)} of ${metres(sheet.length)}, ${cft(sheet.cft)} CFT`;
    lines.replaceChildren(...sheet.rows.map((row, index) => el("tr", {}, el("th", {scope: "row"}, String(index + 1)), el("td", {}, String(row.girth)),
      el("td", {}, row.icbm.toFixed(3)), el("td", {}, row.jas.toFixed(3)), el("td", {}, row.cft.toFixed(2)), el("td", {}, SOURCES[row.estimated ? "estimate" : "photo"]))));
    sums.replaceChildren(el("th", {scope: "row"}, "Total"), el("td"), el("td", {}, sheet.icbm.toFixed(3)), el("td", {}, sheet.jas.toFixed(3)), el("td", {}, sheet.cft.toFixed(2)), el("td"));
  }
  download.addEventListener("click", working(download, sheetError, async () => {
    const sheet = sheetNow();
    if (!sheet) return;
    const [year, month, date] = day.value.split("-");
    const response = await fetch("/export/rear-xlsx", {method: "POST", headers: JSON_HEADERS, body: JSON.stringify({
      logs: sheet.rows.map(({cm, estimated}) => ({diameter_cm: cm, estimated})), log_length_m: sheet.length,
      vehicle: truck.value, party: party.value, date: date ? `${date}.${month}.${year}` : ""})});
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new Error(body && typeof body.detail === "string" ? body.detail : `The sheet could not be made (error ${response.status}).`);
    }
    const name = (/filename="([^"]+)"/.exec(response.headers.get("Content-Disposition") || "") || [])[1] || "logs.xlsx";
    const link = el("a", {href: URL.createObjectURL(await response.blob()), download: name});
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    remember("party", party.value);
    toast(`Saved ${name}`);
  }));

  // ---- The team's own sheet of this truck, compared with the rings as they are now
  const compareError = errorBox();
  const compared = el("div", {class: "stackup wide"});
  const [compareButton, compareInput] = filePicker([icon("sheet"), "Choose the hand tally"], {accept: ".xlsx,.csv"}, async (file) => {
    const inStack = kept().filter((mark) => mark.location === "stack");
    const sizes = inStack.filter((mark) => mark.diameter_px).map((mark) => mark.diameter_px);
    const {cmPerPx} = scaleNow();
    compared.replaceChildren();
    await working(compareButton, compareError, async () => {
      if (!sizes.length) throw new Error("No log has a ring yet, so there is nothing to compare.");
      const answer = await sendFile("/compare/tally", file, "photo", {diameters_px: JSON.stringify(sizes), photo_count: String(inStack.length), ...(cmPerPx ? {cm_per_px: String(cmPerPx)} : {})});
      compared.replaceChildren(...tallyNodes(answer), cmPerPx ? "" : el("p", {class: "muted small"}, "No size is set, so the volume is not compared."));
    })();
  }, null);
  const compareCard = fold("Compare with the hand tally", el("p", {class: "muted small"}, "The tally does not say where a log lies in the photo, so the logs are compared as a group: how many, how their sizes spread and, once a size is set, the volume."),
    compareButton, compareInput, compareError, compared);

  // ---- The rings
  const count = el("div", {class: "big"});
  const beside = el("div", {class: "muted"});
  const message = el("div", {class: "small", role: "status"});
  const key = el("div", {class: "key"});
  function draw() {
    const sheet = sheetNow();
    const all = kept();
    const info = new Map((sheet ? sheet.rows : []).map((row) => [row.mark, row]));
    let place = 0;  // only rings that count have a number, so the last number is the count
    layer.replaceChildren(...marks.map((mark) => {
      const label = svgEl("text", {x: mark.x, y: mark.y, "font-size": typical * 0.3});
      label.textContent = mark.removed ? "✕" : String(++place);
      const row = info.get(mark);
      return svgEl("g", {class: [mark.removed ? "removed" : mark.source === "added" ? "added" : mark.thin ? "thin" : "", mark.diameter_px ? "" : "dot"].join(" ")},
        svgEl("circle", {cx: mark.x, cy: mark.y, r: mark.diameter_px ? mark.diameter_px / 2 : typical * 0.16}), label,
        ...(row ? [svgEl("title", {}, `Log ${place}: girth ${row.girth} cm, ${row.cft.toFixed(2)} CFT${row.estimated ? " (middle size)" : ""}`)] : []));
    }));
    refLine.setAttribute("visibility", ref ? "visible" : "hidden");
    if (ref) for (const [name, at] of Object.entries(ref)) refLine.setAttribute(name, at);
    count.textContent = all.length;
    const onFloor = all.filter((mark) => mark.location === "floor").length;
    beside.textContent = `${all.length === 1 ? "log" : "logs"}${onFloor ? `, ${onFloor} on the floor` : ""}${sheet ? `, ${cft(sheet.cft)} CFT` : ""}`;
    const added = all.filter((mark) => mark.source === "added").length;
    const removed = marks.length - all.length;
    message.textContent = unsaved ? `Not saved yet: ${added} added, ${removed} taken out.` : state === "checked" ? "Checked and saved." : "Counted by the app. Check the rings, then save.";
    message.className = `small ${unsaved ? "attention" : state === "checked" ? "good" : "muted"}`;
    const thin = all.filter((mark) => mark.thin).length;
    key.replaceChildren(el("span", {}, "Found by the app"), el("span", {class: "added"}, "Added by you"), el("span", {class: "removed"}, "Taken out"), ...(thin ? [el("span", {class: "thin"}, `Thin (${thin})`)] : []));
    drawSizes(sheet);
    drawSheet(sheet);
  }
  const changed = () => { unsaved = true; draw(); };
  const pointOf = (event) => new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const inside = (at) => at.x >= 0 && at.y >= 0 && at.x <= width && at.y <= height;
  const add = (at, diameter) => marks.push({id: null, x: at.x, y: at.y, diameter_px: diameter, location: mode === "floor" ? "floor" : "stack", thin: false, source: "added", removed: false});
  function tap(at) {
    const hit = marks.map((mark) => ({mark, gap: Math.hypot(mark.x - at.x, mark.y - at.y)}))
      .filter(({mark, gap}) => gap <= Math.max((mark.diameter_px || 0) / 2, typical * 0.3))
      .sort((a, b) => a.mark.removed - b.mark.removed || a.gap - b.gap)[0];
    if (!hit) add(at, mode === "floor" ? null : typical);
    else if (hit.mark.source === "added") marks.splice(marks.indexOf(hit.mark), 1);
    else hit.mark.removed = !hit.mark.removed;
    changed();
  }
  // Dragging draws: a ring from the middle of a log to its edge, or the measuring line. A finger moves the photo unless one of the two is chosen.
  let start = null;
  const clear = () => { ghost.setAttribute("r", 0); ghostLine.setAttribute("visibility", "hidden"); };
  const line = (from, to) => ({x1: from.x, y1: from.y, x2: to.x, y2: to.y});
  svg.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    start = {at: pointOf(event), x: event.clientX, y: event.clientY, drawn: false};
    if (mode === "ring" || mode === "line" || event.pointerType === "mouse") svg.setPointerCapture(event.pointerId);
  });
  svg.addEventListener("pointermove", (event) => {
    if (!start) return;
    start.drawn = start.drawn || Math.hypot(event.clientX - start.x, event.clientY - start.y) > 6;
    if (!start.drawn) return;
    const at = pointOf(event);
    if (mode === "line") {
      ghostLine.setAttribute("visibility", "visible");
      for (const [name, value] of Object.entries(line(start.at, at))) ghostLine.setAttribute(name, value);
      return;
    }
    for (const [name, value] of [["cx", start.at.x], ["cy", start.at.y], ["r", Math.hypot(at.x - start.at.x, at.y - start.at.y)]]) ghost.setAttribute(name, value);
  });
  svg.addEventListener("pointercancel", () => { start = null; clear(); });
  svg.addEventListener("pointerup", (event) => {
    if (!start) return;
    const {at, drawn} = start;
    start = null;
    clear();
    if (!inside(at)) return;
    if (mode === "line") {  // sets the size; it is not a log, so the count has not changed
      if (!drawn) return;
      ref = line(at, pointOf(event));
      if (from.value !== "reference") scaleBox.value = "";  // a log's width is not the line's length
      from.value = "reference";
      draw();
      scaleBox.focus({preventScroll: true});
    } else if (drawn) {
      const end = pointOf(event);
      add(at, 2 * Math.hypot(end.x - at.x, end.y - at.y));
      changed();
    } else tap(at);
  });

  const HINTS = {tap: "Tap a log to add or remove its ring.", ring: "Drag from the middle of a log to its edge.", floor: "Tap a log on the truck floor.", line: "Drag along something of known length, level with the log ends."};
  const hint = el("div", {class: "muted small"});
  const modes = [["tap", "Tap logs"], ["ring", "Draw a ring"], ...(floorSetting === false ? [] : [["floor", "Floor log"]]), ["line", "Measuring line"]];
  const pick = (next) => {
    mode = next;
    hint.textContent = HINTS[next];
    frame.classList.toggle("drawing", next === "ring" || next === "line");
    buttons.forEach((button, index) => button.setAttribute("aria-pressed", String(modes[index][0] === next)));
  };
  const buttons = modes.map(([name, text]) => el("button", {type: "button", onclick: () => pick(name)}, text));
  pick("tap");

  const error = errorBox();
  const after = el("div", {class: "muted small"});
  const save = el("button", {type: "button", class: "primary grow"}, "Save this count");
  save.addEventListener("click", working(save, error, async () => {
    const sheet = sheetNow();
    const saved = await send("POST", "/corrections/rear", {session_id: data.session_id, removed_log_ids: marks.filter((mark) => mark.removed).map((mark) => mark.id),
      marks: kept().map(({x, y, diameter_px, location, source}) => ({x, y, diameter_px, location, source})),
      ...(sheet ? {cm_per_px: sheet.cmPerPx, log_length_m: sheet.length, scale_source: {board: "reference_board", camera: "camera", reference: "reference", typical: "typical_diameter"}[from.value]} : {})});
    unsaved = false;
    state = "checked";
    draw();
    toast(`Saved: ${logs(saved.total)}`);
    after.replaceChildren(newTab(saved.saved_url, "Open the saved record"),
      saved.unsized ? ` ${logs(saved.unsized)} ${saved.unsized === 1 ? "has" : "have"} no ring round the edge. Tap the dot to remove it, then draw a ring.` : "");
    if (onSaved) await onSaved(saved);
  }));
  const undo = el("button", {type: "button", onclick: () => { marks = first(); unsaved = false; state = "found by the app"; after.replaceChildren(); draw(); }}, "Undo changes");
  draw();
  return {frame, size: view.size, beside: [sizesCard, sheetCard, compareCard],
    under: [el("div", {class: "row spread end wrap"}, el("div", {class: "row base wrap"}, count, beside), view.zoom), message,
      el("div", {class: "filters modes", role: "group", "aria-label": "What a tap on the photo does"}, ...buttons), hint, key, error, el("div", {class: "row"}, undo, save), after]};
}

// A photo compared with the team's tally sheet, as src/tally_compare.py worked it out. The server writes the sentences.
function tallyNodes({sheet, comparison}) {
  return [
    el("div", {}, el("div", {class: "strong"}, sheet.filename), el("div", {class: "muted small"}, [logs(sheet.logs), ...sheet.heading, `${cft(sheet.total_cft)} CFT`, `middle girth ${sheet.girth_median_cm} cm`].join(", "))),
    ...sheet.warnings.map(warning), ...comparison.notes.map((note) => el("p", {}, note)),
    el("table", {class: "compare"}, el("thead", {}, el("tr", {}, ...["Small to large", "By hand", "Photo"].map((name) => el("th", {scope: "col"}, name)))),
      el("tbody", {}, ...comparison.quantiles.map((q) => el("tr", {}, el("th", {scope: "row"}, `${q.percent}%`), el("td", {}, q.tally.toFixed(3)), el("td", {}, q.photo.toFixed(3)))))),
    el("p", {class: "muted small"}, `Each size is divided by the middle size of its own group, so no scale is needed. ${comparison.implied.cm_per_px_matching_medians} cm per pixel would make the middle sizes equal, `
      + `${comparison.implied.cm_per_px_matching_cft} the volumes. That is what the sheet implies, not a check.`),
  ];
}

// ---- Yard tags
function tagNodes(data) {
  const noReader = data.metadata.ocr_backend === "none";
  return [
    el("section", {class: "card figures"}, fact(String(data.tagged_log_count), data.tagged_log_count === 1 ? "tag found" : "tags found")),
    noReader ? warning("Reading text is not installed on this computer, so the tags are shown as pictures only.") : data.tags.length ? warning("Check each number against its picture before you use it.") : "",
    el("div", {class: "tiles"}, ...data.tags.map((tag) => {
      const text = [tag.tag_ocr_text, tag.painted_id_ocr_text].filter(Boolean).join(", ");
      return el("section", {class: "card tile"}, el("div", {class: "crops"}, ...[tag.crop_path, tag.painted_id_crop_path].filter(Boolean).map((src) => el("img", {src, alt: `Picture of tag ${tag.tag_id}`}))),
        el("div", {class: "pad"}, el("div", {class: "muted small"}, `Tag ${tag.tag_id}`), text ? el("div", {class: "volume"}, text) : noReader ? "" : el("div", {class: "attention"}, "Number not read")));
    })),
    shot(data.annotated_image_path, "Yard photo with the tags marked"),
  ].filter(Boolean);
}

function tagsScreen(isCurrent) {
  const result = el("div", {class: "stackup wide"});
  const error = errorBox();
  const picker = dropBox("tag", "Choose or take a photo", "A yard photo that shows the yellow round tags on the log ends.", {accept: "image/*"}, async (file) => {
    picker.set(file);
    result.replaceChildren(countdown("Looking for tags and reading their numbers."));
    await working(picker.button, error, async () => {
      try {
        const data = await sendFile("/analyze/tags", file, "photo");
        if (isCurrent()) result.replaceChildren(...tagNodes(data));
      } catch (problem) { result.replaceChildren(); throw problem; }
    })();
  });
  toolPage("Yard tags", el("div", {class: "toolform stackup"}, ...picker.nodes, error), result);
}

// ---- Loading video and live camera
const ANGLES = [["", "Fixed camera, as set up"], ["auto", "Held in the hand"], ["landscape_side", "From the side, wide picture"], ["portrait_side", "From the side, tall picture"], ["overhead", "From above"]];
const DOING = {IDLE: "Waiting", LOADING: "Loading", CLEAR: "Logs placed"};

// The count can go straight to a stack of a consignment that is not signed off.
function countForBoxes(loads) {
  const open = loads.filter((load) => load.sets > 0 && !(load.check && load.check.stage === "signed"));
  const load = el("select", {}, el("option", {value: ""}, "No consignment"), ...open.map((item) => el("option", {value: item.load_id}, `${item.plate}${item.party ? `, ${item.party}` : ""}`)));
  const stack = el("select");
  const label = el("label", {class: "grow"}, "Stack", stack);
  label.hidden = true;
  load.addEventListener("change", () => {
    const item = open.find((other) => other.load_id === load.value);
    label.hidden = !item;
    if (item) stack.replaceChildren(...Array.from({length: item.sets}, (_, index) => el("option", {value: index + 1}, String(index + 1))));
  });
  return {node: el("div", {class: "row wrap"}, el("label", {class: "grow"}, "Keep the count with", load), label),
    target: () => (load.value ? {load_id: load.value, set_index: Number(stack.value)} : {})};
}

async function videoScreen(isCurrent, live) {
  const [{loads}, health, now] = await Promise.all([api("/loads"), api("/health").catch(() => ({})), api("/live")]);
  if (!isCurrent()) return;
  const error = errorBox();
  const angle = el("select", {}, ...ANGLES.map(([value, name]) => el("option", {value}, name)));
  const keep = countForBoxes(loads);
  const start = el("button", {class: "primary"}, live ? "Start counting" : "Count this video");
  const address = el("input", {required: "", autocomplete: "off", spellcheck: "false", placeholder: "rtsp://camera-address:554/stream"});
  let film = null;
  const picker = dropBox("video", "Choose a video", "The truck being loaded, from a camera that does not move if possible.", {accept: "video/*"}, (file) => { film = file; picker.set(file); });
  const monitor = videoMonitor(isCurrent);
  const run = working(start, error, async () => {
    const roi = angle.value;
    if (live) { monitor.watch(await send("POST", "/live/stream", {rtsp_url: address.value, roi_profile: roi || null, ...keep.target()})); return; }
    if (!film) throw new Error("Choose a video first.");
    const query = new URLSearchParams({...(roi ? {roi_profile: roi} : {}), ...keep.target()});
    monitor.watch(await sendFile(`/live/video?${query}`, film, "video"));
  });
  toolPage(live ? "Live camera" : "Loading video",
    warning("This count has not been tested against real loads yet. Check it by hand."),
    health.video_model_ready === false ? warning("The trained video model is missing on this computer, so logs may not be counted.") : null,
    el("form", {class: "card pad stackup wide toolform", onsubmit: (event) => { event.preventDefault(); run(); }},
      ...(live ? [el("label", {}, "Camera address", address), el("p", {class: "muted small"}, "An RTSP or HTTP address. A phone app that sends its camera to an address also works. If the camera has a password: rtsp://name:password@address.")] : picker.nodes),
      el("label", {}, "How the camera sees the truck", angle), keep.node, error, start),
    monitor.node);
  if (["starting", "running"].includes(now.status)) monitor.watch(now);  // opened again while one is being counted
}

// Follows the video being counted until it ends or the screen is left.
function videoMonitor(isCurrent) {
  const [count, doing, time] = ["0", "–", "0 s"].map((text) => el("strong", {}, text));
  const status = el("div", {class: "grow strong", role: "status"});
  const error = errorBox();
  const stop = el("button", {type: "button"}, "Stop");
  const frame = el("img", {class: "shot", alt: "Latest picture from the video", hidden: true});
  const report = el("div", {class: "stackup wide"});
  const node = el("div", {class: "stackup wide", hidden: true},
    el("section", {class: "card figures three"}, el("div", {}, count, el("span", {}, "logs counted")), el("div", {}, doing, el("span", {}, "now")), el("div", {}, time, el("span", {}, "of video"))),
    el("div", {class: "row spread"}, status, stop), error, report, frame);
  let shown = -1;
  let round = 0;  // a new video ends the watching of the one before
  function draw(now) {
    const running = now.status === "starting" || now.status === "running";
    if (!("count" in now)) return running;
    count.textContent = now.count;
    doing.textContent = running ? DOING[now.state] || now.state : "Ended";
    time.textContent = `${Math.round(now.timestamp_sec)} s`;
    stop.hidden = !running;
    status.textContent = {starting: `Opening ${now.source}`, running: `Counting ${now.source}`, done: `Finished ${now.source}`, error: `Stopped: ${now.error}`}[now.status];
    status.classList.toggle("busy", running);
    if (now.frames > 0 && now.frames !== shown) {
      shown = now.frames;
      frame.src = `/live/frame.jpg?n=${now.frames}&t=${Date.now()}`;
      frame.hidden = false;
    }
    if (now.status === "done") report.replaceChildren(...ending(now));
    return running;
  }
  function ending({report: end, frames}) {
    const {metadata: more} = end;
    return [
      el("div", {class: `verdict ${end.total_count ? "ready" : ""}`}, icon(end.total_count ? "check" : "warn", 26), el("h2", {}, end.total_count ? `${logs(end.total_count)} counted` : "No logs were counted")),
      frames === 0 ? warning("No picture could be read from this video.") : more.live && !more.stopped_by_request ? warning("The camera stopped sending pictures. Start again to reconnect.") : "",
      !end.load ? "" : end.load.attached ? el("div", {class: "good"}, `Kept with stack ${end.load.set_index} of the consignment.`) : warning(end.load.message),
      frames > 0 && !end.total_count && more.clear_events_count ? warning(`The grapple left the truck ${more.clear_events_count} ${more.clear_events_count === 1 ? "time" : "times"}, but no logs were recognised.`) : "",
      end.snapshot_paths.length ? el("div", {class: "tiles"}, ...end.snapshot_paths.map((src) => shot(src, "Logs being counted"))) : "",
      el("div", {class: "small"}, newTab(end.report_path, "Technical report")),
    ].filter(Boolean);
  }
  async function watch(first) {
    const mine = ++round;
    shown = -1;
    frame.hidden = true;
    stop.disabled = false;
    error.textContent = "";
    report.replaceChildren();
    node.hidden = false;
    let now = first;
    try {
      while (draw(now)) {
        await new Promise((resolve) => setTimeout(resolve, 500));
        if (!isCurrent() || mine !== round) return;
        now = await api("/live");
        if (!isCurrent() || mine !== round) return;
      }
    } catch (problem) { error.textContent = problem.message; }
  }
  stop.addEventListener("click", async () => {
    stop.disabled = true;
    status.textContent = "Stopping";
    try { await api("/live/stop", {method: "POST"}); }
    catch (problem) { error.textContent = problem.message; stop.disabled = false; }
  });
  return {node, watch: (first) => { watch(first); }};
}

// ---- Older loads: every photo shows the whole stack so far, and a camera counts each set. None are started here any more.
const OLD_STATUS = {empty: ["photos", "No sets yet"], in_progress: ["photos", "In progress"], needs_review: ["differs", "Needs a look"], ok: ["ready", "All sets agree"]};
const SET_STATUS = {ok: "Agree", mismatch: "Check", check_photo: "Check the photo", no_video: "No camera count", no_photo: "Waiting for a photo", covered: "In a later photo", empty: "Empty"};
const withSign = (n) => (n === null || n === undefined ? "–" : n > 0 ? `+${n}` : String(n));
const tenth = (n) => (n === null || n === undefined ? "–" : n.toFixed(1));

async function oldLoadScreen(isCurrent, id) {
  const base = loadUrl(id);
  const first = await api(base);
  if (!isCurrent()) return;
  const view = el("div", {class: "stackup wide"});
  const photo = el("div", {class: "stackup wide"});
  const error = errorBox();
  const draw = (data) => { if (isCurrent()) view.replaceChildren(...oldLoadNodes(data, actions)); };
  const attempt = async (work) => {
    error.textContent = "";
    try { await work(); draw(await api(base)); }
    catch (problem) { error.textContent = problem.message; }
  };
  const say = (title, text) => [el("h2", {}, title), warning(text)];
  const actions = {
    addSet: () => attempt(() => api(`${base}/sets`, {method: "POST"})),
    saveVideo: (index, text) => attempt(async () => {
      const count = Number(text.trim() || NaN);
      if (!Number.isInteger(count) || count < 0) throw new Error("Type the number of logs the camera counted.");
      await send("PUT", `${base}/sets/${index}/video`, {count});
    }),
    chooseSize: (index, log, reading) => attempt(() => send("PUT", `${base}/sets/${index}/size-pick`, {index: log, reading})),
    uploadPhoto: (index, file) => attempt(async () => {
      if (unsaved && !confirm("Leave the rings you changed without saving them?")) return;
      unsaved = false;
      onResize = null;
      photo.replaceChildren(countdown(`Counting the logs of set ${index}.`));
      let data;
      try { data = await sendFile(`/analyze/rear-image?load_id=${encodeURIComponent(id)}&set_index=${index}`, file, "photo"); }
      catch (problem) { photo.replaceChildren(); throw problem; }
      if (!isCurrent()) return;
      if (data.metadata.stack_rejected) { photo.replaceChildren(...say(`Set ${index}: photo not used`, "No stack of logs was found. Take the photo again from behind the truck.")); return; }
      if (data.load.same_as_set) { photo.replaceChildren(...say(`Set ${index}: photo not used`, data.load.message)); return; }
      const use = async () => {  // saving the count is what makes a doubtful photo count
        if (!data.load.attached) await send("PUT", `${base}/sets/${index}/photo`, {session_id: data.session_id});
        draw(await api(base));
      };
      const again = (data.metadata.photo_checks || []).some((check) => check.severity === "retake");
      const result = el("div");
      photo.replaceChildren(...(!data.load.attached ? say(`Set ${index}: photo not used yet`, `${data.load.message} Take it again, or correct the rings and save the count to use it.`)
        : say(`Set ${index}: check the photo`, again ? "This photo has a problem. Take it again if the truck is still here, or correct the rings and save the count." : "Correct the rings, then save the count.")), result);
      showPhotoResult(result, data, use);
      photo.scrollIntoView({block: "start"});
    }),
  };
  draw(first);
  show(`${first.plate}: older load`, header(plateTag(first.plate, "h1"), "Older load", "#/consignments"), el("main", {}, error, view, photo));
}

function oldLoadNodes(data, actions) {
  const {report} = data;
  const [tone, title] = OLD_STATUS[report.status] || ["photos", report.status];
  const cell = (name, ...nodes) => el("td", {"data-name": name}, el("div", {class: "stackup start"}, ...nodes.filter(Boolean)));
  const small = (...text) => el("div", {class: "muted small"}, ...text);
  const lines = data.sets.map((set) => {
    const now = report.sets.find((item) => item.index === set.index) || {};
    const count = el("input", {...DIGITS, "aria-label": `Camera count of set ${set.index}`, value: set.video ? set.video.count : ""});
    const again = set.photo ? (set.photo.checks || []).filter((check) => check.severity === "retake") : [];
    return el("tr", {}, el("th", {scope: "row"}, `Set ${set.index}`),
      cell("Camera", el("div", {class: "row"}, count, el("button", {type: "button", onclick: () => actions.saveVideo(set.index, count.value)}, "Save")), set.video && set.video.source === "session" ? small("From a video") : null),
      cell("Photo", el("div", {}, ...filePicker(set.photo ? "Take again" : "Add photo", {accept: "image/*"}, (file) => actions.uploadPhoto(set.index, file), null)),
        small(set.photo ? `${logs(set.photo.count)}, ${set.photo.checked ? "checked" : "not checked yet"}` : "No photo yet"),
        again.length ? el("div", {class: "attention small"}, again.map((check) => check.message).join(" ")) : null, ...oldSizes(now, set, actions)),
      cell("New logs", el("div", {class: "strong"}, String(now.photo_new_count ?? "–")), now.photo_new_volume_cft == null ? null : small(`${tenth(now.photo_new_volume_cft)} CFT`),
        now.new_by === "match" ? small("By matching the two photos", now.new_by_subtraction != null && now.new_by_subtraction !== now.photo_new_count ? ` (the counts alone give ${now.new_by_subtraction})` : "") : now.new_by === "subtraction" ? small("One count less the other") : null,
        now.lost_count ? small(`${logs(now.lost_count)} of the earlier photo not found again`) : null, set.match && set.match.overlay ? el("div", {class: "small"}, newTab(`/outputs/${set.match.overlay}`, "Show the new logs")) : null),
      cell("Photo less camera", el("div", {class: "strong"}, withSign(now.difference))),
      cell("Status", el("span", {class: `tag ${now.status === "ok" || now.status === "covered" ? "ready" : ["mismatch", "check_photo"].includes(now.status) ? "" : "none"}`}, SET_STATUS[now.status || "empty"] || now.status), now.message ? small(now.message) : null));
  });
  return [
    el("div", {class: `verdict ${tone}`}, icon(tone === "ready" ? "check" : "warn", 26), el("div", {}, el("h2", {}, title), el("div", {}, report.message))),
    el("section", {class: "card figures"}, fact(String(report.photo_total), "logs by photo"), fact(String(report.video_total), "logs by camera"), fact(withSign(report.difference), "photo less camera"),
      fact(tenth(report.volume_size_checked_cft ?? report.volume_cft), report.volume_size_checked_cft == null ? "CFT by photo" : "CFT, sizes corrected")),
    data.sets.length ? el("section", {class: "card sets"}, el("table", {}, el("thead", {}, el("tr", {}, ...["Set", "Camera", "Photo", "New logs", "Photo less camera", "Status"].map((name) => el("th", {scope: "col"}, name)))), el("tbody", {}, ...lines))) : "",
    el("div", {class: "row wrap"}, el("button", {type: "button", onclick: actions.addSet}, icon("plus"), "Add a set"),
      el("span", {class: "muted small grow"}, data.photo_scope === "cumulative" ? "Every photo shows the whole stack so far, so a set's new logs are those not in the photo before." : "Every photo shows only the logs of its own set.")),
  ].filter(Boolean);
}

// The same log in several photos should have one size. Where the photos disagree, a person chooses.
function oldSizes(now, set, actions) {
  const {sizes} = set;
  if (!sizes) return [];
  const parts = [[sizes.corrected.length, "corrected"], [sizes.picked.length, "chosen by you"], [sizes.disagree.length, "where the photos disagree"]].filter(([n]) => n).map(([n, text]) => `${n} ${text}`);
  const nodes = [el("div", {class: "muted small"}, `Sizes checked against ${sizes.photos - 1} other ${sizes.photos === 2 ? "photo" : "photos"}: ${parts.join(", ") || "all agree"}.`,
    now.photo_volume_checked_cft == null ? "" : ` ${tenth(now.photo_volume_checked_cft)} CFT with those sizes.`)];
  if (sizes.overlay) nodes.push(el("div", {class: "small"}, newTab(`/outputs/${sizes.overlay}`, "Show the size checks")));
  const all = [...sizes.disagree, ...sizes.picked].sort((a, b) => a.index - b.index);
  if (all.length) {
    nodes.push(el("details", {class: "sizepick", open: sizes.disagree.length ? "" : null}, el("summary", {}, sizes.disagree.length ? `Choose the size of ${logs(sizes.disagree.length)}` : "Sizes you chose"),
      ...all.map((log, place) => {
        const mine = sizes.picked.includes(log);
        return el("div", {class: "stackup"}, el("div", {class: "small"}, `Log ${place + 1}: ${mine ? "you chose its size" : "the photos disagree"}`),
          log.picture ? el("img", {src: `/outputs/${log.picture}`, alt: `Log ${place + 1} with the size from each photo`}) : null,
          el("div", {class: "row wrap"}, ...log.readings_px.map((_, reading) => el("button", {type: "button", class: mine && log.chosen === reading ? "primary" : null, onclick: () => actions.chooseSize(set.index, log.index, reading)}, `Set ${log.sets[reading]}`)),
            mine ? el("button", {type: "button", class: "plain", onclick: () => actions.chooseSize(set.index, log.index, null)}, "Undo") : null));
      })));
  }
  return nodes;
}
