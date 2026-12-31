// Signing in, your own account, the people who may use the app, and the address for phones.
// Loaded before app.js, whose shared parts it uses.
"use strict";

let session = null;  // {login, person: {name, role} | null, setup}; null until asked, and again after a sign-out
const isOffice = () => !session.login || session.person.role === "office";
const ROLE = {office: "Office", yard: "Yard"};

// Who was signed in last on this device, so that photos can still be taken while the computer cannot be reached.
function lastSession() { try { return JSON.parse(remembered("session") || "null"); } catch { return null; } }

function setSession(next) {
  session = next;
  remember("session", JSON.stringify(!next.login || next.person ? next : null));
  document.getElementById("side").replaceChildren();  // the menu depends on who is signed in
}

function box(name, type, autocomplete, props = {}) {
  const input = el("input", {type, autocomplete, required: "", maxlength: type === "password" ? "128" : "60", ...props});
  return {input, label: el("label", {}, name, input)};
}

// A form that says what went wrong under its boxes.
function accountForm(boxes, text, work, extra = []) {
  const error = el("div", {class: "error", role: "alert"});
  const button = el("button", {class: "primary"}, text);
  const run = working(button, error, work);
  return el("form", {class: "stackup wide", onsubmit: (event) => { event.preventDefault(); run(); }}, ...boxes.map(({label}) => label), ...extra, error, button);
}

function same(first, second) {
  if (first.input.value !== second.input.value) throw new Error("The two passwords differ.");
}

function signInScreen() {
  const start = async (url, name, password) => {
    setSession(await send("POST", url, {name: name.input.value, password: password.input.value}));
    await route();
  };
  const name = box("Your name", "text", "username", {autocapitalize: "words"});
  let title = "Sign in", content;
  if (session.setup === "elsewhere") {
    title = "Not ready yet";
    content = [el("p", {}, "Nobody can sign in yet. The first account is made on the computer that runs the app.")];
  } else if (session.setup === "here") {
    title = "Make the first account";
    const password = box("Password, at least 8 characters", "password", "new-password", {minlength: "8"});
    const again = box("Password again", "password", "new-password");
    content = [el("p", {class: "muted"}, "This is an office account. With it you add everybody else."),
      accountForm([name, password, again], "Make the account", async () => { same(password, again); await start("/setup", name, password); })];
  } else {
    const password = box("Password", "password", "current-password");
    content = [accountForm([name, password], "Sign in", () => start("/session", name, password)),
      el("p", {class: "muted small"}, "Forgot your password? The office can give you a new one.")];
  }
  document.body.className = "phone signin";
  show(title, el("header", {}, el("div", {class: "row"}, logo(), el("h1", {class: "large"}, "Timber"))),
    el("main", {}, el("section", {class: "card pad stackup wide"}, el("h2", {}, title), ...content)));
}

// What the side menu has on a computer. ``true``: for the office only.
const MORE = [["#/consignments", "camera", "Consignments by photo"], ["#/study", "ends", "Field study"], ["#/reports", "sheet", "Reports", true], ["#/tools", "tools", "Tools", true], ["#/people", "person", "People and phones", true]];
async function accountScreen(isCurrent) {
  const more = wide.matches ? null : el("nav", {class: "rows", "aria-label": "More"}, ...MORE.filter(([, , , office]) => !office || isOffice()).map(([href, name, text]) => el("a", {class: "line", href}, icon(name, 24), el("span", {class: "grow"}, text), icon("next", 18))),
    el("a", {class: "line", href: "/size-board.pdf", target: "_blank"}, icon("tag", 24), el("span", {class: "grow"}, "Marker to print"), icon("next", 18)));
  if (!session.login) {
    if (more) show("More", header("More", "", "#/"), el("main", {class: "yard"}, more)); else location.replace("#/");
    return;
  }
  const old = box("Present password", "password", "current-password");
  const next = box("New password, at least 8 characters", "password", "new-password", {minlength: "8"});
  const again = box("New password again", "password", "new-password");
  const change = accountForm([old, next, again], "Change the password", async () => {
    same(next, again);
    await send("PUT", "/account/password", {old: old.input.value, new: next.input.value});
    for (const {input} of [old, next, again]) input.value = "";
    toast("Password changed. Your other devices are signed out.");
  });
  const error = el("div", {class: "error", role: "alert"});
  const out = el("button", {type: "button"}, "Sign out");
  out.addEventListener("click", working(out, error, async () => { setSession(await api("/session", {method: "DELETE"})); history.replaceState(null, "", "#/"); await route(); }));
  show("Your account", header("Your account", "", "#/"), el("main", {class: "accounts"},
    el("section", {class: "card pad stackup wide"}, el("div", {}, el("h2", {}, session.person.name), el("div", {class: "muted"}, ROLE[session.person.role])),
      isOffice() && !more ? el("a", {class: "button", href: "#/people"}, "People and phones") : null, out, error),
    ...(more ? [more] : []),
    el("details", {class: "card pad"}, el("summary", {}, "Change your password"), change)));
}

function qrPicture(rows) {
  const path = rows.flatMap((row, y) => [...row].map((cell, x) => (cell === "1" ? `M${x} ${y}h1v1h-1z` : ""))).join("");
  return svgEl("svg", {viewBox: `0 0 ${rows.length} ${rows.length}`, class: "qr", role: "img", "aria-label": "QR code with the address"},
    svgEl("path", {d: path, "shape-rendering": "crispEdges"}));
}

function phoneCard({url, open, qr}) {
  const card = el("section", {class: "card pad stackup wide"}, el("h2", {}, "Open the app on a phone"));
  if (!url) card.append(el("p", {}, "This computer is not on a network, so phones cannot reach it."));
  else if (!open) card.append(el("p", {}, "The app is open on this computer only. Start it with --host 0.0.0.0 to let phones in."));
  else {
    const secure = url.startsWith("https:");
    card.append(el("ol", {class: "small how"}, secure ? null : el("li", {}, "Connect the phone to the same Wi-Fi as this computer."), el("li", {}, "Scan this code with the camera, or type the address."),
      el("li", {}, "Sign in with the name and password you gave that person.")), qrPicture(qr), el("div", {class: "strong"}, url),
    secure ? null : el("p", {class: "muted small"}, "If the page does not open, the firewall of this computer is probably blocking it."));
  }
  return card;
}

async function peopleScreen(isCurrent) {
  const [first, phone] = await Promise.all([api("/people"), api("/phone-address")]);
  if (!isCurrent()) return;
  const list = el("div", {class: "people"});
  const error = el("div", {class: "error", role: "alert"});
  const own = session.person && session.person.name;

  function draw({people}) {
    list.replaceChildren(...people.map((person) => {
      const url = `/people/${encodeURIComponent(person.name)}`;
      if (person.name === own) return el("div", {class: "row spread person"}, el("div", {}, el("div", {class: "strong"}, person.name), el("div", {class: "muted small"}, `${ROLE[person.role]}, you`)));
      const other = person.role === "office" ? "yard" : "office";
      const password = box("New password, at least 8 characters", "password", "new-password", {minlength: "8"});
      const act = (work) => async (event) => working(event.currentTarget, error, async () => draw(await work()))();
      return el("details", {class: "person"},
        el("summary", {}, el("span", {class: "strong"}, person.name), " ", el("span", {class: "muted small"}, ROLE[person.role])),
        accountForm([password], "Give the new password", async () => {
          draw(await send("PATCH", url, {password: password.input.value}));
          toast(`${person.name} has a new password and must sign in again.`);
        }),
        el("div", {class: "row wrap"},
          el("button", {type: "button", onclick: act(() => send("PATCH", url, {role: other}))}, `Change to ${ROLE[other].toLowerCase()}`),
          el("button", {type: "button", onclick: act(async () => (confirm(`Remove ${person.name}? They are signed out at once. The consignments they signed stay.`)
            ? api(url, {method: "DELETE"}) : api("/people")))}, "Remove")));
    }));
  }
  draw(first);
  const name = box("Name", "text", "off");
  const password = box("Password, at least 8 characters", "password", "new-password", {minlength: "8"});
  const role = el("select", {}, el("option", {value: "yard"}, "Yard"), el("option", {value: "office"}, "Office"));
  const add = accountForm([name, password], "Add", async () => {
    draw(await send("POST", "/people", {name: name.input.value, password: password.input.value, role: role.value}));
    toast(`${name.input.value.trim()} can sign in now.`);
    name.input.value = password.input.value = "";
  }, [el("label", {}, "Works in the", role),
    el("p", {class: "muted small"}, "Yard: measures logs, takes photos, checks trucks. Office: also releases trucks, cancels logs, sees the reports, uses the tools and manages people.")]);
  show("People and phones", header("People and phones", "", "#/"), el("main", {class: "accounts"},
    session.login ? el("section", {class: "card pad stackup wide"}, el("h2", {}, "People"), list, error) : el("p", {}, "The login is switched off in the settings."),
    session.login ? el("section", {class: "card pad stackup wide"}, el("h2", {}, "Add a person"), add) : null,
    phoneCard(phone)));
}
