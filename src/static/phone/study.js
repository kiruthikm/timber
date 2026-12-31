// The field study: a tape measurement and later photos of logs whose identity is certain, to find out how good the app is.
// Loaded before app.js, whose shared parts it uses.
"use strict";

const STUDY = {
  end: ["Which part", [["A", "End A"], ["B", "End B"], ["side", "The bark"]]],
  place: ["Where it lies", [["ground", "On the ground"], ["truck", "On a truck"], ["left", "Left on the ground after loading"]]],
  light: ["Light", [["", "Not noted"], ["sun", "Sun"], ["shade", "Shade"], ["cloud", "Cloudy"], ["dark", "Dusk or dark"], ["flash", "Flash"]]],
  state: ["The wood", [["", "Not noted"], ["clean", "Clean"], ["dusty", "Dusty"], ["muddy", "Muddy"], ["wet", "Wet"], ["dried", "Dried since"], ["damaged", "Damaged"], ["painted", "Painted"]]],
  distance_m: ["Distance", [["", "Not noted"], ["1", "1 m"], ["2", "2 m"], ["3", "3 m"], ["5", "5 m"], ["8", "8 m"], ["12", "12 m or more"]]],
  slant_deg: ["Seen from", [["", "Not noted"], ["0", "Straight ahead"], ["20", "A little from the side"], ["45", "Far from the side"]]],
};
const studyChoice = {end: "A", place: "ground", light: "", state: "", distance_m: "3", slant_deg: "0", group: ""};  // stays as it was for the next photo

// Photos of one log, or of one that is not registered on purpose.
function studyCamera({logId = null, stranger = () => null, name, error}) {
  const group = el("input", {maxlength: "40", value: studyChoice.group, placeholder: "Which truck", "aria-label": "Which truck", oninput: (event) => { studyChoice.group = event.target.value; }});
  const send1 = async (file) => {
    error.textContent = "";
    try {
      const {end, ...how} = studyChoice;
      const conditions = Object.fromEntries(Object.entries(how).filter(([, value]) => value !== "").map(([key, value]) => [key, ["distance_m", "slant_deg"].includes(key) ? Number(value) : value]));
      const label = stranger();
      if (label) conditions.stranger = label;
      await Outbox.add({path: "/yard/study/photos", form: {end, log_id: logId, conditions: JSON.stringify(conditions)}, file, what: `Study photo of ${label || name}`, about: "study"});
      toast("Photo kept");
    } catch (problem) { error.textContent = problem.message; }
  };
  return el("div", {class: "stackup wide"}, el("div", {class: "pair"}, ...Object.entries(STUDY).map(([key, [title, options]]) => el("label", {}, title, selectBox(title, options, studyChoice[key], (value) => { studyChoice[key] = value; }))), el("label", {}, "Truck, if it is on one", group)),
    el("div", {class: "row wrap"}, ...filePicker([icon("camera"), "Take the photo"], {accept: "image/*", capture: "environment"}, send1, "primary"), ...filePicker("Choose a photo", {accept: "image/*"}, send1, null)));
}

async function studyScreen(isCurrent) {
  const view = await yardApi("/study");
  if (!isCurrent()) return;
  const error = errorBox();
  const code = el("input", {maxlength: "40", placeholder: "Log number or tag", autocapitalize: "characters", "aria-label": "Log number or tag"});
  const label = el("input", {maxlength: "40", placeholder: "Its label, for example X1", "aria-label": "Label of the log that is not registered"});
  const stop = Outbox.listen((event) => { if (event && event.sent.about === "study" && isCurrent()) { stop(); studyScreen(isCurrent); } });
  onLeave = stop;
  const open = async (event) => {
    event.preventDefault();
    error.textContent = "";
    try {
      const found = await yardApi(`/logs?text=${encodeURIComponent(textFrom(code, "log number or tag"))}&limit=2${["available", "allocated", "loading_observed", "loaded_inferred", "verified", "review", "dispatched", "delivered"].map((status) => `&status=${status}`).join("")}`);
      if (found.total !== 1) throw new Error(found.total ? "More than one log fits. Type the whole number." : "No registered log has this number or tag.");
      go(`#/study/${found.items[0].id}`);
    } catch (problem) { error.textContent = problem.message; }
  };
  yardPage({title: "Field study", back: wide.matches ? null : "#/"}, el("p", {}, `How good is the app? That can only be said from logs whose size and identity are certain. Give each study log a temporary label, measure it with a tape, and photograph it again on other days. About ${view.goal} logs are needed.`),
    el("p", {class: "strong"}, `${view.measured} of ${view.goal} logs measured with a tape. ${several(view.again, "log", "logs")} photographed again. ${several(view.strangers, "log", "logs")} that ${view.strangers === 1 ? "is" : "are"} not registered. ${several(view.photos, "photo", "photos")}.`), error,
    section("A registered log", el("form", {class: "row", onsubmit: open}, el("div", {class: "grow"}, code), el("button", {class: "primary"}, "Open"))),
    section("A log that is not registered", el("p", {class: "muted"}, "The app must also know when it does not know. Photograph some logs that were never measured."), label, studyCamera({stranger: () => textFrom(label, "label of this log").trim(), name: "a log", error})),
    view.items.length ? section("So far", rows(...view.items.map((item) => el(item.log_id ? "a" : "div", {class: "line", href: item.log_id ? `#/study/${item.log_id}` : null}, el("strong", {class: "grow code"}, item.name),
      el("span", {class: "muted small"}, `${item.log_id ? (item.truth && item.truth.girth_a_cm && item.truth.girth_b_cm ? "tape done" : "no tape yet") : "not registered"}, ${several(item.photos.length, "photo", "photos")}`))))) : null);
}

async function studyLogScreen(isCurrent, id) {
  const [view, log] = await Promise.all([yardApi(`/study?log_id=${id}`), yardApi(`/logs/${id}`)]);
  if (!isCurrent()) return;
  const item = view.items.find((one) => String(one.log_id) === String(id)) || {name: log.code, truth: null, photos: []};
  const truth = item.truth || {}, error = errorBox();
  const box1 = (key, text) => { const input = el("input", {...DIGITS, inputmode: "decimal", value: truth[key] === null || truth[key] === undefined ? "" : String(truth[key])}); return [key, input, el("label", {class: "grow"}, text, input)]; };
  const boxes = [box1("girth_a_cm", "Girth of end A in cm"), box1("girth_b_cm", "Girth of end B in cm"), box1("length_m", "Length in metres")];
  const note = el("input", {maxlength: "300", value: truth.note || ""});
  const save = act("Save the tape measurement", error, async () => {
    const values = Object.fromEntries(boxes.map(([key, input]) => { const text = input.value.trim().replace(",", "."); if (text && !(Number(text) > 0)) throw new Error("Type numbers only."); return [key, text ? Number(text) : null]; }));
    await yardSend("PUT", `/study/logs/${id}`, {...values, note: note.value || null});
    toast("Saved");
  }, "primary");
  const stop = Outbox.listen((event) => { if (event && event.sent.about === "study" && isCurrent()) { stop(); studyLogScreen(isCurrent, id); } });
  onLeave = stop;
  const words = (how) => ["place", "light", "state", "distance_m", "slant_deg"].filter((key) => how[key] !== null && how[key] !== undefined).map((key) => ((STUDY[key][1].find(([value]) => value === String(how[key])) || [])[1] || String(how[key])).toLowerCase()).join(", ");
  yardPage({title: `Study of ${item.name}`, back: "#/study"}, error,
    section("With a tape", el("p", {class: "muted"}, "Somebody else measures, without looking at what the app says. Pull the tape tight round the very end."), el("div", {class: "pair"}, ...boxes.map(([, , node]) => node), el("label", {}, "Note", note)), el("div", {}, save)),
    section("Photograph it again", el("p", {class: "muted"}, "Not the same photo as at the registration: another day, other light, further away, on the truck. Cover the label with your hand or keep it out of the wood."), studyCamera({logId: id, name: item.name, error})),
    item.photos.length ? section("Photos so far", rows(...item.photos.map((photo) => el("div", {class: "line"}, el("img", {class: "tiny", src: yardPhoto(photo.photo_id, 320), alt: ""}), el("span", {class: "grow stackup"}, el("span", {}, photo.end === "side" ? "The bark" : `End ${photo.end}`), el("span", {class: "muted small"}, `${words(photo.conditions)}, ${clock(photo.at)}`)),
      act("Take out", error, async () => { const reason = await askWhy({title: "Take this photo out of the study?", usual: ["It shows another log"], button: "Take it out"}); if (reason) { await yardSend("POST", `/study/photos/${photo.id}/remove`, {reason}); studyLogScreen(isCurrent, id); } }))))) : null);
}
