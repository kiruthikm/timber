// The same screens laid out for a computer: a menu at the side, the day's trucks, and one load with its photo beside its log sheet.
// Uses the shared parts in app.js, which is loaded after this file and starts everything.
"use strict";

// Which entry of the menu a page belongs to.
const PLACE_OF = [["#/scan", "#/scan"], ["#/stock", "#/scan"], ["#/inventory", "#/inventory"], ["#/log/", "#/inventory"], ["#/dispatch", "#/dispatch"], ["#/loading/", "#/dispatch"], ["#/ground/", "#/dispatch"], ["#/face/", "#/dispatch"], ["#/reports", "#/reports"],
  ["#/consignments", "#/consignments"], ["#/load/", "#/consignments"], ["#/new", "#/consignments"], ["#/old/", "#/consignments"], ["#/tools", "#/tools"], ["#/study", "#/tools"], ["#/people", "#/people"], ["#/account", "#/account"]];
function officeMenu() {
  const side = document.getElementById("side");
  if (!side.children.length) side.append(el("div", {class: "brand"}, logo(), "Timber"),
    ...PLACES.map(([href, name, text]) => el("a", {href}, icon(name), text)),
    ...(isOffice() ? [el("div", {class: "heading"}, "Office"), el("a", {href: "#/reports"}, icon("sheet"), "Reports"), el("a", {href: "#/consignments"}, icon("camera"), "Consignments by photo"),
      el("a", {href: "#/tools"}, icon("tools"), "Tools"), el("a", {href: "#/people"}, icon("person"), "People and phones")] : []),
    el("a", {href: "/size-board.pdf", target: "_blank"}, icon("tag"), "Marker to print"),
    ...(session.login ? [el("div", {class: "heading"}, "Signed in"), el("a", {href: "#/account"}, icon("person"), session.person.name)] : []));
  const here = PLACE_OF.find(([start]) => location.hash.startsWith(start));
  for (const link of side.querySelectorAll("a")) {
    if (link.getAttribute("href") === (here ? here[1] : "#/")) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}

// Every checked load together. A percentage from a few loads says little, so it waits for enough of them.
const LOADS_FOR_ACCURACY = 20;
function accuracyCard(now) {
  if (!now || now.loads < LOADS_FOR_ACCURACY) {
    return el("section", {class: "card pad", "aria-label": "Counting accuracy"}, !now ? "No consignment has been checked yet. "
      : `The app found ${now.found.toLocaleString("en-IN")} of ${now.logs.toLocaleString("en-IN")} logs in ${now.loads} checked ${now.loads === 1 ? "consignment" : "consignments"}, with ${now.removed || "no"} wrong ${now.removed === 1 ? "mark" : "marks"}. `,
    el("span", {class: "muted"}, `The percentage is shown from ${LOADS_FOR_ACCURACY} consignments.`));
  }
  const figure = (value, text) => el("div", {}, el("strong", {}, value), el("span", {}, text));
  return el("section", {class: "card figures", "aria-label": "Counting accuracy"},
    figure(percent(now.found_pct), `of ${now.logs.toLocaleString("en-IN")} logs found`),
    figure(String(now.removed), now.removed === 1 ? "wrong mark" : "wrong marks"),
    figure(`${now.unchanged_loads} of ${now.loads}`, "needed no change"),
    now.tally_loads ? figure(`${now.tally_same} of ${now.tally_loads}`, "match the hand tally") : figure("–", "no hand tally yet"));
}

// Sizes can only be judged against a hand tally. ICBM and JAS CBM are the CFT in other units, so they are off by the same share.
function sizeAccuracy(now) {
  if (!now) return el("div", {class: "muted small"}, "Girth and CFT: add the hand tally of a signed consignment to see how close they are.");
  const girth = now.girth_mean_pct === null ? "" : `average girth ${now.girth_mean_pct.toFixed(1)}% off, `;
  const volume = now.loads === 1 ? `CFT ${now.cft_mean_pct.toFixed(1)}% off.` : `CFT ${now.cft_mean_pct.toFixed(1)}% off, ${now.cft_worst_pct.toFixed(1)}% at most.`;
  return el("div", {class: "muted small"}, `Sizes against the hand tally, ${now.loads} ${now.loads === 1 ? "consignment" : "consignments"}: ${girth}${volume}`);
}

let chosen = null;  // the truck picked in the list, kept while moving between screens
async function officeLoads(isCurrent, adding) {
  const {loads, accuracy, size_accuracy: sizes} = await api("/loads");
  if (!isCurrent()) return;
  const body = el("tbody");
  const nothing = el("div");
  const beside = el("div", {class: "beside"});

  const today = loads.filter(isToday);
  const signed = today.filter((load) => summary(load).kind === "signed");
  const waiting = today.filter((load) => summary(load).kind === "check").length;
  const loading = today.filter((load) => summary(load).kind === "loading").length;
  const figure = (value, text, kind) => el("div", {}, el("strong", {class: kind}, value), el("span", {}, text));
  const figures = el("section", {class: "card figures", "aria-label": "Today"},
    figure(String(waiting), waiting === 1 ? "truck to check" : "trucks to check", waiting ? "attention" : null),
    figure(String(loading), loading === 1 ? "truck loading" : "trucks loading"),
    figure(signed.reduce((sum, load) => sum + load.check.total, 0).toLocaleString("en-IN"), "logs signed off"),
    figure(cft(signed.reduce((sum, load) => sum + (load.check.cft || 0), 0)), "CFT signed off"));

  const handTally = ({signed, check: {hand_tally: hand}}) => {
    if (!hand) return signed ? "Not added" : "–";
    if (hand.logs_difference) return `${hand.logs_difference > 0 ? "+" : "−"}${logs(Math.abs(hand.logs_difference))}`;
    return `${signedNumber(hand.cft_difference_pct ?? 0, 1)}% CFT`;
  };
  function draw() {
    const rows = matching(loads);
    if (!rows.some((load) => load.load_id === chosen)) chosen = rows.length ? rows[0].load_id : null;
    body.replaceChildren(...rows.map((load) => {
      const {tone, label, text, part} = summary(load);
      const on = !adding && load.load_id === chosen;
      const pick = el("button", {type: "button", class: "pick", "aria-pressed": String(on), "data-load": load.load_id}, plateTag(load.plate),
        el("span", {}, load.party || "No party given",
          isToday(load) ? "" : `, ${new Date(load.created_at).toLocaleDateString([], {day: "numeric", month: "short"})}`));
      return el("tr", {class: on ? "on" : null, onclick: () => {
        chosen = load.load_id;
        if (adding) { go("#/consignments"); return; }
        draw();
        body.querySelector(`[data-load="${CSS.escape(chosen)}"]`).focus();
      }}, el("th", {scope: "row"}, pick), el("td", {}, el("div", {class: "stackup"}, text, bar(part, tone))),
      el("td", {class: "number"}, !load.check.cft ? "–" : cft(load.check.cft)),
      el("td", {class: "number"}, handTally(load)), el("td", {}, el("span", {class: `tag ${tone}`}, label)));
    }));
    nothing.replaceChildren(...(rows.length ? [] : [nothingFound(loads)]));
    if (!adding) beside.replaceChildren(...rows.filter((load) => load.load_id === chosen).map(preview));
  }
  function preview(load) {
    const {tone, label, href, first} = summary(load);
    const own = load.photo_scope === "set_only";
    return el("section", {class: "card", "aria-label": `Truck ${load.plate}`}, picture(first, "cover"),
      el("div", {class: "pad stackup wide"},
        el("div", {class: "row spread"}, plateTag(load.plate, "h2"), el("span", {class: `tag ${tone}`}, label)),
        ...(own ? load.check.stacks : []).map((stack) => {
          const count = stack.count ?? stack.photo_count;
          const text = count === null ? "No photo yet" : stack.difference ? `${count}, but ${stack.truck_count} on the truck` : logs(count);
          return el("div", {class: "stackup"}, el("div", {class: "row spread"}, el("span", {class: "strong"}, `Stack ${stack.index}`),
            el("span", {class: stack.difference || stack.size_problem ? "attention" : "muted"},
            stack.count === null && count !== null ? `${text}, not checked` : stack.size_problem ? `${text}, no sizes` : text)),
          bar(count === null ? 0 : 1, stack.difference || stack.size_problem ? "differs" : stack.count === null ? "photos" : "ready"));
        }),
        el("a", {class: "button primary", href}, own ? "Open this consignment" : "Open this load")));
  }
  if (adding) {
    const form = newLoadForm("Create consignment", false);
    beside.append(el("form", {class: "card pad stackup wide", onsubmit: form.onsubmit}, el("h2", {}, "New consignment"), ...form.fields, form.error,
      el("div", {class: "row"}, el("a", {class: "button", href: "#/consignments"}, "Cancel"), form.save)));
    form.save.classList.add("grow");
  }
  draw();
  show("Consignments", el("main", {},
    el("div", {class: "row spread"}, el("h1", {class: "large"}, "Consignments"), adding ? null : el("a", {class: "button primary", href: "#/new"}, icon("plus"), "New consignment")),
    el("div", {class: "stackup"}, el("h2", {class: "group"}, "Today"), figures),
    isOffice() ? el("div", {class: "stackup"}, el("h2", {class: "group"}, "Counting accuracy, all checked consignments"), accuracyCard(accuracy), sizeAccuracy(sizes)) : null,
    el("div", {class: "columns"},
      el("section", {class: "card", "aria-label": "Consignments"}, el("div", {class: "row spread wrap pad"}, filterBar(loads, draw), searchBox(draw)),
        el("table", {class: "loads"}, el("thead", {}, el("tr", {}, ...["Truck", "Logs", "CFT", "Hand tally", "Status"].map((name) => el("th", {scope: "col"}, name)))), body), nothing),
      beside)));
  if (adding) screen.querySelector("form input").focus();
}

// The tabs of a consignment: all its stacks together, then each stack.
function stackTabs(load, index) {
  return [el("a", {class: "tab", href: `#/load/${load.load_id}/result`, "aria-current": index === null ? "true" : null}, "All stacks"),
    ...load.check.stacks.map((stack) => el("a", {class: "tab", href: `#/load/${load.load_id}/stack/${stack.index}`, "aria-current": stack.index === index ? "true" : null},
      el("i", {class: photoStatus(load, stack).problem || stack.difference || stack.size_problem ? "differs" : stack.count !== null ? "ready" : "none"}), `Stack ${stack.index}`))];
}

// The consignment as a whole: a line per stack, then its log sheet, accuracy, hand tally and sign-off.
async function officeConsignment(isCurrent, id) {
  let load = await api(loadUrl(id));
  if (!isCurrent()) return;
  const top = el("div", {class: "row loadtop"});
  const tabs = el("div", {class: "row wrap tabs"});
  const error = errorBox();
  function drawTop(next) {
    load = next;
    top.replaceChildren(el("a", {class: "button square", href: "#/consignments", "aria-label": "Back to consignments"}, icon("back", 24)), plateTag(load.plate, "h1"),
      el("span", {class: "muted grow"}, load.party), stepBar(load.check.stage));
    tabs.replaceChildren(...stackTabs(load, null), ...stackButtons(load, error, (changed) => { drawTop(changed); panel.update(changed); }).filter(Boolean));
  }
  const panel = resultPanel(load, drawTop);
  drawTop(load);
  onLoadChanged = async () => { const next = await api(loadUrl(id)); if (isCurrent()) { drawTop(next); panel.update(next); } };
  show(`${load.plate}: consignment`, el("main", {}, top, el("section", {class: "card", "aria-label": "Stacks"}, tabs, error), panel.levels,
    el("div", {class: "columns check"},
      el("section", {class: "stackup wide", "aria-label": "Accuracy"}, panel.accuracy, panel.tally, panel.hidden, panel.details),
      el("section", {class: "stackup wide", "aria-label": "Log sheet"}, panel.verdict, panel.table, panel.error, panel.sign)), panel.every));
}

// One stack: its photo on the left, the log sheet and the sign-off on the right, its figures and logs below.
async function officeLoad(isCurrent, id, asked, picked) {
  let load = await api(loadUrl(id));
  const attention = load.check.stacks.find((stack) => stack.photo_count === null)
    || load.check.stacks.find((stack) => stack.count === null || stack.size_problem || stack.difference) || load.check.stacks[0];
  const index = asked ? Number(asked) : attention ? attention.index : null;
  const find = () => load.check.stacks.find((stack) => stack.index === index);
  if (index !== null && !find()) throw new Error(`This consignment has no stack ${index}.`);
  const readMarks = () => (index !== null && find().photo_count !== null ? api(`${loadUrl(id)}/sets/${index}/marks`).catch((error) => ({error})) : null);
  const photoOf = () => (index === null ? undefined : load.pictures[index]);
  let data = await readMarks();
  let shown = photoOf();  // the photo on the left, to notice when the server has another one
  if (!isCurrent()) return;

  const top = el("div", {class: "row loadtop"});
  const tabs = el("div", {class: "row wrap tabs"});
  const left = el("section", {class: "card viewer", "aria-label": "Stack photo"});
  const error = errorBox();
  let editor = null;
  const part = index === null ? null : stackPart(id, index);

  function drawTop() {
    top.replaceChildren(el("a", {class: "button square", href: "#/consignments", "aria-label": "Back to consignments"}, icon("back", 24)), plateTag(load.plate, "h1"),
      el("span", {class: "muted grow"}, load.party), stepBar(load.check.stage));
    if (part && find()) part.draw(load);
    tabs.replaceChildren(...stackTabs(load, index ?? 0),
    ...stackButtons(load, error, (next) => { load = next; drawTop(); panel.update(next); }).filter(Boolean));
  }
  function drawLeft() {
    editor = null;
    onResize = null;
    const stack = find();
    if (!stack) { left.replaceChildren(tabs, el("div", {class: "pad"}, "Add a stack to begin.", error)); return; }
    const controls = photoControls(load, stack, error);
    if (!data || data.error || photoStatus(load, stack).busy) {
      left.replaceChildren(tabs, el("div", {class: "nophoto"}, icon("camera", 44), stackTag(load, stack), data && data.error ? el("div", {class: "warn"}, data.error.message) : null, ...controls), error);
      return;
    }
    editor = markEditor(load, stack, data, () => {
      const next = load.check.stacks.find((item) => item.index !== index && item.count === null);
      go(`#/load/${id}/stack/${next ? next.index : index}`);
    }, async () => { load = await api(loadUrl(id)); if (isCurrent()) { drawTop(); panel.update(load); } }, picked ? Number(picked) : null);
    left.replaceChildren(tabs, editor.frame, el("div", {class: "pad stackup wide"},
      ...editor.counts, el("div", {class: "row spread wrap"}, editor.key, editor.zoom), editor.sizes,
      editor.buttons.length ? el("div", {class: "row"}, ...editor.buttons) : null, editor.error, ...controls), error);
    editor.size();
    onResize = editor.size;
  }
  async function refreshLeft() {
    shown = photoOf();
    data = await readMarks();
    if (isCurrent()) drawLeft();
  }
  const panel = resultPanel(load, (next) => {
    const locked = Boolean(next.signed) !== Boolean(load.signed);
    load = next;
    drawTop();
    if (!unsaved && photoOf() !== shown) refreshLeft();
    else if (locked) drawLeft();
    else if (editor) editor.setCounts(load);
  });
  // A photo has started or finished counting. Rings that are not saved yet stay as they are.
  onLoadChanged = async (changed) => {
    const next = await api(loadUrl(id));
    if (!isCurrent()) return;
    load = next;
    drawTop();
    panel.update(next);
    if (changed === index && !unsaved) await refreshLeft();
  };
  drawTop();
  show(`${load.plate}: check`, el("main", {}, top, el("div", {class: "columns check"}, left,
    el("section", {class: "stackup wide", "aria-label": "Log sheet"}, panel.verdict, panel.table, panel.hidden, panel.details, panel.error, panel.sign)), ...(part ? part.nodes : [])));
  drawLeft();
}
