"""A real browser for the screen tests: headless Chrome, Chromium or Edge, driven over its debugging port. No extra package is needed."""

from __future__ import annotations

import base64
from contextlib import ExitStack, suppress
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Optional
from urllib.request import urlopen

from websockets.sync.client import connect

_ON_PATH = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome", "msedge", "microsoft-edge")
_ON_WINDOWS = (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe")


def find_browser() -> Optional[str]:
    """The browser to use, or None. ``TIMBER_TEST_BROWSER`` names another one."""
    folders = [os.environ.get(name) for name in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData")]
    installed = [str(Path(folder) / name) for folder in folders if folder for name in _ON_WINDOWS]
    chosen = os.environ.get("TIMBER_TEST_BROWSER")
    return next((path for path in ([chosen] if chosen else [*map(shutil.which, _ON_PATH), *installed]) if path and Path(path).is_file()), None)


class Browser:
    """One running browser. Every page it opens has its own storage, like another phone."""

    def __init__(self, program: str) -> None:
        self._folder = Path(tempfile.mkdtemp(prefix="timber-browser-"))
        self._process = subprocess.Popen(
            [program, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self._folder}", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
             "--disable-background-networking", "--disable-gpu", "--hide-scrollbars", "--force-color-profile=srgb", *(["--no-sandbox"] if os.environ.get("CI") else []), "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        note = self._folder / "DevToolsActivePort"
        for _ in range(200):
            if note.exists() and note.read_text().strip():
                break
            time.sleep(0.1)
        else:
            self.close()
            raise RuntimeError("The browser did not start.")
        self._port = int(note.read_text().split()[0])
        with urlopen(f"http://127.0.0.1:{self._port}/json/version") as answer:
            self._line = _Line(json.load(answer)["webSocketDebuggerUrl"])

    def page(self, address: str, width: int = 390, height: int = 844) -> "Page":
        own = self._line.ask("Target.createBrowserContext")["browserContextId"]
        target = self._line.ask("Target.createTarget", url="about:blank", browserContextId=own)["targetId"]
        page = Page(f"ws://127.0.0.1:{self._port}/devtools/page/{target}", address)
        page.size(width, height)
        return page

    def close(self) -> None:
        if hasattr(self, "_line"):
            try:
                self._line.ask("Browser.close")
            except Exception:  # it closes the line before it answers
                pass
        try:
            self._process.wait(10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            with suppress(subprocess.TimeoutExpired):  # a busy computer; a browser slow to end is no fault of the app
                self._process.wait(30)
        for _ in range(20):  # Windows lets go of the files a moment later
            shutil.rmtree(self._folder, ignore_errors=True)
            if not self._folder.exists():
                break
            time.sleep(0.1)


class _Line:
    """Questions and answers over one debugging connection."""

    def __init__(self, address: str) -> None:
        self._socket = ExitStack().enter_context(connect(address, max_size=None, open_timeout=20))  # stays open until the browser closes
        self._numbers = itertools.count(1)

    def heard(self, message: dict[str, Any]) -> None:
        """Something the browser says without being asked."""

    def ask(self, what: str, **how: Any) -> dict[str, Any]:
        number = next(self._numbers)
        self._socket.send(json.dumps({"id": number, "method": what, "params": how}))
        while True:
            message = json.loads(self._socket.recv(timeout=60))
            if message.get("id") == number:
                if "error" in message:
                    raise RuntimeError(f"{what}: {message['error']['message']}")
                return message["result"]
            self.heard(message)


class Page(_Line):
    """One page, used the way a person does: tapping what can be seen."""

    def __init__(self, socket: str, address: str) -> None:
        super().__init__(socket)
        self.address = address
        self.problems: list[str] = []  # errors of the scripts; a test fails on any
        for part in ("Page", "Runtime", "Network", "DOM"):
            self.ask(f"{part}.enable")

    def heard(self, message: dict[str, Any]) -> None:
        what, how = message.get("method"), message.get("params", {})
        if what == "Runtime.exceptionThrown":
            details = how["exceptionDetails"]
            self.problems.append(details.get("exception", {}).get("description") or details["text"])
        elif what == "Runtime.consoleAPICalled" and how["type"] == "error":
            self.problems.append(" ".join(str(arg.get("value", arg.get("description"))) for arg in how["args"]))
        elif what == "Page.javascriptDialogOpening":  # "Delete this photo?": yes
            self._socket.send(json.dumps({"id": next(self._numbers), "method": "Page.handleJavaScriptDialog", "params": {"accept": True}}))

    def size(self, width: int, height: int) -> None:
        self.ask("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=width < 1000)

    def go(self, place: str = "#/") -> None:
        """Open a page of the app; the first time loads it."""
        if self.js("location.href").startswith(self.address):
            self.js(f"location.hash = {json.dumps(place)}")
        else:
            self.ask("Page.navigate", url=f"{self.address}/{place}")
        self.until("document.readyState === 'complete' && document.querySelector('#screen > *') !== null && !document.body.classList.contains('waiting')")

    def reload(self) -> None:
        self.ask("Page.reload")
        self.until("document.readyState === 'complete' && document.querySelector('#screen > *') !== null")

    def js(self, code: str) -> Any:
        answer = self.ask("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in answer:
            raise AssertionError(answer["exceptionDetails"].get("exception", {}).get("description") or answer["exceptionDetails"]["text"])
        return answer["result"].get("value")

    def until(self, code: str, seconds: float = 15.0) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                if self.js(f"Boolean({code})"):
                    return
            except (AssertionError, RuntimeError):  # the page is just being loaded
                pass
            time.sleep(0.05)
        raise AssertionError(f"Never came: {code}\nThe page says: {self.text()[:1500]}\nErrors: {self.problems}")

    def text(self) -> str:
        return self.js("document.body.innerText") or ""

    def see(self, words: str, seconds: float = 15.0) -> None:
        self.until(f"document.body.innerText.includes({json.dumps(words)})", seconds)

    _FIND = """((words, kinds) => {
        const top = [...document.querySelectorAll('dialog[open]')].pop() || document;
        const shown = [...top.querySelectorAll(kinds)].filter((node) => node.getClientRects().length && !node.disabled);
        const said = (node) => (node.getAttribute('aria-label') || node.innerText || node.textContent || '').replace(/\\s+/g, ' ').trim();
        return shown.find((node) => said(node) === words) || shown.find((node) => said(node).includes(words)) || null;
    })"""

    def tap(self, words: str, kinds: str = "button, a, summary, [role=button]", seconds: float = 15.0) -> None:
        """Tap on something that can be tapped and says ``words``. It must really be on top at that spot."""
        self.until(f"{self._FIND}({json.dumps(words)}, {json.dumps(kinds)})", seconds)
        self._tap_node(f"{self._FIND}({json.dumps(words)}, {json.dumps(kinds)})", words)

    def tap_on(self, selector: str, across: float = 0.5, down: float = 0.5) -> None:
        """Tap somewhere on the first element that fits, for example on a photo."""
        self.until(f"document.querySelector({json.dumps(selector)})")
        self._tap_node(f"document.querySelector({json.dumps(selector)})", selector, across, down)

    def _tap_node(self, node: str, name: str, across: float = 0.5, down: float = 0.5) -> None:
        spot = self.js(f"""(() => {{ const node = {node}; node.scrollIntoView({{block: 'center', behavior: 'instant'}}); const box = node.getBoundingClientRect();
            const x = box.left + box.width * {across}, y = box.top + box.height * {down}; const top = document.elementFromPoint(x, y);
            return {{x, y, free: Boolean(top) && (node.contains(top) || top.contains(node)), over: top ? top.outerHTML.slice(0, 120) : 'nothing'}}; }})()""")
        assert spot["free"], f"“{name}” cannot be tapped: {spot['over']} lies over it"
        for kind in ("mousePressed", "mouseReleased"):
            self.ask("Input.dispatchMouseEvent", type=kind, x=spot["x"], y=spot["y"], button="left", clickCount=1)

    def type(self, label: str, words: str) -> None:
        """Type into the box with this label."""
        find = f"""((words) => {{ const top = [...document.querySelectorAll('dialog[open]')].pop() || document;
            return [...top.querySelectorAll('input, textarea, select')].find((box) => box.getClientRects().length && ((box.getAttribute('aria-label') || '') === words
              || (box.closest('label') && box.closest('label').childNodes[0].textContent.trim() === words))); }})({json.dumps(label)})"""
        self.until(find)
        self.js(f"""(() => {{ const box = {find}; box.focus(); box.value = {json.dumps(words)};
            box.dispatchEvent(new Event('input', {{bubbles: true}})); box.dispatchEvent(new Event('change', {{bubbles: true}})); }})()""")

    def photo(self, button: str, *files: Path) -> None:
        """Take a photo with the button that says ``button``: the file goes where the phone's camera would put it."""
        code = f"{self._FIND}({json.dumps(button)}, 'button').nextElementSibling"
        self.until(code)
        found = self.ask("Runtime.evaluate", expression=code)["result"]
        self.ask("DOM.setFileInputFiles", files=[str(Path(file).resolve()) for file in files], objectId=found["objectId"])

    def offline(self, off: bool) -> None:
        self.ask("Network.emulateNetworkConditions", offline=off, latency=0, downloadThroughput=-1, uploadThroughput=-1)
        self.js("dispatchEvent(new Event('offline'))" if off else "dispatchEvent(new Event('online'))")

    def shot(self, file: Path, whole: bool = False) -> None:
        clip = {}
        if whole:
            box = self.js("({width: innerWidth, height: Math.max(innerHeight, document.documentElement.scrollHeight)})")
            self.size(box["width"], box["height"])
        data = self.ask("Page.captureScreenshot", format="png", **clip)["data"]
        Path(file).write_bytes(base64.b64decode(data))
