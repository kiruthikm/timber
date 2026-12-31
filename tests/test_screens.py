"""The screens in a real browser: what a person taps, and what is in the yard afterwards. Skipped where no browser is installed.

``TIMBER_TEST_PICTURES=folder`` saves a picture of each step, to look at after a change of the design."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time

import httpx
import pytest
import uvicorn

from src.api import create_app
from src.rear_audit import RearAuditPipeline, _LogCandidate
from src.yard.app import Yard
from tests.browser import Browser, Page, find_browser
from tests.yard_kit import Kit, end_jpg, find_patches, new_key, own_five_logs, truck_jpg

pytestmark = pytest.mark.skipif(find_browser() is None, reason="needs Chrome, Chromium or Edge")
PHONE, DESK = (390, 844), (1366, 768)


@pytest.fixture(scope="module")
def browser():
    running = Browser(find_browser())
    yield running
    running.close()


class Served:
    """The app on a port of its own, with the yard behind it."""

    def __init__(self, browser: Browser, folder: Path, kit: Kit, login: bool = False) -> None:
        self.browser, self.folder, self.kit = browser, folder, kit
        self.config = kit.config.model_copy(deep=True)
        self.config.database.sqlite_file = str(folder / "records.db")
        self.config.login.required = login
        self.pages: list[Page] = []
        self.start()

    def start(self, port: int = 0) -> None:
        """Start the app, as on the day's first morning or after the computer was switched off."""
        self.app = create_app(self.config, self.kit.sam)
        self.yard: Yard = self.app.state.yard
        self.yard.dispatch._find_ends = find_patches
        self._server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=port, log_level="error", timeout_graceful_shutdown=2))
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        while not self._server.started:
            time.sleep(0.02)
        self.port = self._server.servers[0].sockets[0].getsockname()[1]

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(20)

    def open(self, place: str = "#/", size: tuple[int, int] = PHONE) -> Page:
        page = self.browser.page(f"http://127.0.0.1:{self.port}", *size)
        self.pages.append(page)
        page.go(place)
        return page

    def file(self, name: str, jpg: bytes) -> Path:
        path = self.folder / f"{name}.jpg"
        path.write_bytes(jpg)
        return path

    def log(self, code: str):
        return self.yard.inventory.view(int(code.split("-")[1]))


@pytest.fixture
def served(browser, tmp_path, monkeypatch):
    """A yard with five registered logs in the zone North (cut faces 1 to 5 and 501 to 505)."""
    kit = own_five_logs(tmp_path)
    monkeypatch.setattr("src.api.PROJECT_ROOT", tmp_path)
    app = Served(browser, tmp_path, kit)
    yield app
    problems = [problem for page in app.pages for problem in page.problems]
    app.stop()
    assert problems == []


def problem_in_view(page: Page) -> bool:
    return page.js("[...document.querySelectorAll('.error')].filter((box) => box.textContent).map((box) => box.getBoundingClientRect()).some(({top, bottom, height}) => height > 0 && top >= 0 && bottom <= innerHeight)")


def picture(page: Page, name: str) -> None:
    folder = os.environ.get("TIMBER_TEST_PICTURES")
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        page.js("new Promise((done) => setTimeout(done, 400))")
        page.shot(Path(folder) / f"{name}.png")


def test_a_log_is_measured_and_registered(served):
    page = served.open()
    page.tap("Measure a new log")
    page.photo("Take the photo of end A", served.file("bare", end_jpg(20, marker=False)))
    page.see("No marker was found.")
    page.photo("Take it again", served.file("a", end_jpg(20, 41, 37)))
    page.see("Give or take")
    page.tap("Go to end B")
    page.photo("Take the photo of end B", served.file("b", end_jpg(520, 38, 34)))
    page.see("Give or take")
    page.tap("Enter the length")
    page.type("Length in metres", "4,1")
    page.type("Species", "Teak")
    page.see("the smaller end, B")
    shown = page.js("document.querySelector('.figures-of .large-number').textContent")
    picture(page, "length")
    page.tap("Register TL-000006")
    page.see("TL-000006 is in the yard")
    log = served.log("TL-000006")
    assert (log.status, log.length_m, log.species, log.chosen_end, log.biometric) == ("available", 4.1, "Teak", "B", "good")
    assert shown == f"{log.cft:.2f} CFT"  # what the phone worked out is what the computer saved
    assert log.ends["A"].accepted.revision == 2  # the refused photo is kept as the first attempt
    page.tap("Open TL-000006")
    page.see("How it was measured")
    page.go("#/inventory")
    page.see("6 logs")


def test_a_wrong_outline_is_put_right(served):
    page = served.open("#/measure")
    page.photo("Take the photo of end A", served.file("a", end_jpg(20, 41, 37)))
    page.see("Give or take")
    page.tap("The outline is wrong")
    page.see("Tap in the middle of the cut face")
    page.tap_on(".choosing .drawing", 0.43, 0.5)
    page.see("Give or take")
    assert served.log("TL-000006").ends["A"].accepted.outlined_by == "tapped"
    page.tap("The outline is wrong")
    page.tap("Draw the outline by hand")
    for x, y in ((0.28, 0.5), (0.33, 0.35), (0.45, 0.24), (0.58, 0.26), (0.68, 0.38), (0.72, 0.52), (0.66, 0.68), (0.5, 0.77), (0.35, 0.7)):
        page.tap_on(".choosing .drawing", x, y)
    page.see("9 points")
    picture(page, "drawn")
    page.tap("Take back the last point")
    page.see("8 points")
    page.tap("Measure this outline")
    page.tap("Save")
    page.see("Give a reason.")  # a figure made by hand needs one
    page.tap("The line ran past the wood")
    page.tap("Save")
    page.see("Give or take")
    end = served.log("TL-000006").ends["A"].accepted
    assert (end.outlined_by, end.reason) == ("drawn", "The line ran past the wood") and 25 < end.diameter_cm < 60


def test_a_tape_when_the_marker_is_missing(served):
    page = served.open("#/measure")
    page.photo("Take the photo of end A", served.file("bare", end_jpg(20, marker=False)))
    page.see("No marker was found.")
    page.tap("Use a tape instead")
    page.type("Girth in centimetres", "118")
    page.tap("No marker at hand")
    page.tap("Save")
    page.see("From the tape.")
    end = served.log("TL-000006").ends["A"]
    assert end.accepted.source == "tape" and end.accepted.diameter_cm == pytest.approx(37.56, abs=0.01) and end.face.good  # the photo still serves to recognise it


def test_without_a_connection_nothing_is_lost(served):
    page = served.open()
    page.offline(True)
    page.tap("Measure a new log")
    page.photo("Take the photo of end A", served.file("a", end_jpg(20, 41, 37)))
    page.see("Kept on this phone until there is a connection")
    page.tap("Go to end B")
    page.photo("Take the photo of end B", served.file("b", end_jpg(520, 38, 34)))
    page.see("No connection: 2 photos wait on this phone")
    page.tap("Enter the length")
    page.type("Length in metres", "4.1")
    page.see("The photos wait for a connection.")
    picture(page, "offline")
    page.tap("Go on with the next log")
    page.see("Take the photo of end A")
    page.go("#/")
    page.see("The computer cannot be reached.")
    page.see("gets its number once it is sent")
    assert served.yard.inventory.find(statuses=["incomplete"]).total == 0
    page.offline(False)
    page.reload()  # as if the browser had been closed in between
    page.until("Outbox.items().length === 0 && !Outbox.drafts().some((draft) => draft.dirty)", 30)
    page.go("#/scan")
    page.go("#/")
    page.tap("TL-000006")
    page.until("document.querySelector('.logstrip').innerText.includes('cm')", 30)
    page.tap("End B") if page.js("!document.body.innerText.includes('Register TL-000006')") else None
    page.tap("Enter the length") if page.js("!document.body.innerText.includes('Register TL-000006')") else None
    page.tap("Register TL-000006")
    page.see("TL-000006 is in the yard")
    log = served.log("TL-000006")
    assert log.length_m == 4.1 and served.yard.inventory.find(statuses=["available"]).total == 6


def test_the_app_opens_while_the_computer_is_off(served):
    """Needs https in the yard; on this computer itself the browser allows it too."""
    page = served.open()
    page.until("navigator.serviceWorker.controller !== null")
    port = served.port
    served.stop()
    page.reload()
    page.see("The computer cannot be reached.")
    page.tap("Measure a new log")
    page.photo("Take the photo of end A", served.file("a", end_jpg(20, 41, 37)))
    page.see("No connection: 1 photo waits on this phone")
    served.start(port)
    page.until("Outbox.items().length === 0", 40)
    page.see("Give or take")
    assert served.log("TL-000006").ends["A"].accepted.diameter_cm == pytest.approx(39.0, abs=0.5)


def test_a_photo_sent_twice_counts_once(served):
    """The answer to the first try is lost on the way back, so the phone sends it again."""
    page = served.open("#/measure")
    page.js("""(() => { const real = window.fetch; let lost = false; window.fetch = async (...all) => { const answer = await real(...all);
        if (String(all[0]).endsWith('/photo') && !lost) { lost = true; throw new TypeError('gone'); } return answer; }; })()""")
    page.photo("Take the photo of end A", served.file("a", end_jpg(20)))
    page.see("Give or take", 30)
    assert served.log("TL-000006").ends["A"].accepted.revision == 1


def test_a_log_measured_twice_is_noticed(served):
    page = served.open("#/measure")
    page.photo("Take the photo of end A", served.file("a", end_jpg(1, 41, 37, roll=40.0)))
    page.see("This looks like TL-000001.")
    page.tap("Go to end B")
    page.photo("Take the photo of end B", served.file("b", end_jpg(501, 38, 34, roll=25.0)))
    page.see("This looks like TL-000001.")
    page.tap("Enter the length")
    page.type("Length in metres", "3.8")
    page.tap("Register TL-000006")
    page.see("Look at TL-000001")
    picture(page, "twin")
    page.tap("Go back")
    assert served.log("TL-000006").status == "incomplete"
    page.tap("Give up this log")
    page.tap("Registered already")
    page.tap("Give it up")
    page.see("5 logs were registered") if page.js("document.body.innerText.includes('Today 5')") else page.see("logs in the yard")
    assert served.log("TL-000006").status == "void" and served.yard.inventory.find(statuses=["available"]).total == 5


def test_which_log_is_this(served):
    page = served.open("#/scan")
    page.photo("Which log is this?", served.file("known", end_jpg(3, marker=False, roll=20.0)))
    page.see("TL-000003")
    page.see("In the yard")
    picture(page, "scan")
    page.photo("Which log is this?", served.file("stranger", end_jpg(77, marker=False)))
    page.see("Unknown log")
    assert "Measure it as a new log" in page.text()


def test_a_truck_is_loaded_checked_and_released(served):
    page = served.open("#/dispatch")
    page.tap("Start loading a truck")
    page.type("Number plate", "tn 01 ab 1234")
    page.js("(() => { const box = document.querySelector('select[aria-label=\"Where it loads from\"]'); box.selectedIndex = 1; box.dispatchEvent(new Event('change')); })()")
    page.type("Buyer", "Sample Traders")
    page.tap("Start loading")
    page.see("TN01AB1234")
    page.photo("From behind", served.file("rear", truck_jpg((1, 2, 88))))
    page.see("Log ends without a log (1)", 30)
    session = served.yard.dispatch.find()[0].id
    assert served.kit.dispatch.view(session).result.totals.verified_logs == 2
    picture(page, "truck")

    page.tap("Photograph what is left")
    page.photo("The ground", served.file("ground", truck_jpg((4, 5), seed=9)))
    page.see("all of them recognised", 30)
    page.see("Recorded here, but in no photo (3)")
    picture(page, "ground")
    page.tap("All are in the photos")
    page.see("Count the logs that are left and type the number.")
    page.type("Logs left in North", "3")
    page.tap("All are in the photos")
    page.see("Somebody counted 3 logs left in North, but the photos show 2.")
    picture(page, "ground-count")
    page.type("Logs left in North", "2")
    page.tap("All are in the photos")
    page.see("Provisional: worked out, not seen")
    page.see("2 logs counted there")
    view = served.kit.dispatch.view(session)
    assert {line.log_id: line.standing for line in view.result.lines} == {1: "verified", 2: "verified", 3: "inferred"}

    page.tap("Release the truck")
    page.see("Still open. Say why it may leave all the same:")
    picture(page, "release")
    page.type("Your name", "Owner")
    page.type("Reason", "The third log lies inside")
    page.tap("Release", "dialog button")
    page.see("Manifest DM-00001")
    view = served.kit.dispatch.view(session)
    assert view.status == "approved" and view.ended_by == "Owner" and served.kit.status(3) == "dispatched"
    for file in ("manifest.xlsx", "manifest.csv", "tally.xlsx"):
        assert page.js(f"fetch('/yard/loadings/{session}/{file}').then((answer) => answer.ok)")
    page.go("#/dispatch")
    page.see("Released, started")


def test_the_office_releases_only_what_it_was_shown(served):
    session = served.kit.load(zone_id=served.kit.zone)
    served.kit.snap(session, 1)
    page = served.open(f"#/loading/{session}")
    page.see("Recognised by the wood (1)")
    served.kit.snap(session, 2, seed=1)  # meanwhile, in the yard

    def release() -> None:
        page.type("Your name", "Owner")
        page.type("Reason", "The other logs stayed here")
        page.tap("Release", "dialog button")

    page.tap("Release the truck")
    page.see("1 log confirmed with")
    release()
    page.see("This loading changed meanwhile. Look at it again.")
    page.see("Recognised by the wood (2)")
    picture(page, "changed-meanwhile")
    assert served.kit.dispatch.view(session).status == "open"
    page.tap("Release the truck")
    page.see("2 logs confirmed with")
    release()
    page.see("Manifest DM-00001")
    assert [line.log_id for line in served.kit.dispatch.manifest(session).lines] == [1, 2]


def test_a_person_decides_about_a_doubtful_end(served):
    session = served.kit.load(zone_id=served.kit.zone)
    served.kit.snap(session, 1, 88)
    page = served.open(f"#/loading/{session}")
    page.see("Log ends without a log (1)")
    page.tap("1 end matches no registered log")
    page.tap_on(".faceof")
    page.see("Which log is it?")
    page.see("No registered log shares enough of this wood to compare.")
    assert "It is TL-" not in page.text()  # nothing is offered that the wood does not support
    page.type("Log number or tag", "TL-000004")
    page.tap("It is this one")
    page.see("How do you know that it is TL-000004?")  # the wood does not say so, the person has to
    page.tap("I read its tag or number")
    page.tap("Save")
    page.see("Confirmed by a person (1)")
    assert served.kit.standings(session) == {1: "verified", 4: "confirmed"}
    page.tap_on(".rings g.said")
    page.see("“I read its tag or number”")
    page.tap("Not one of our logs")
    page.see("1 cut face on the truck: not registered, or not recognised.")
    assert served.kit.standings(session) == {1: "verified"}


def test_an_end_on_the_ground_is_settled_and_leads_back_to_the_ground(served):
    session = served.kit.load(zone_id=served.kit.zone)
    served.kit.snap(session, 1, 2)
    scan = served.kit.ground(session, 4, 5, 88, counted=2)
    page = served.open(f"#/ground/{scan}")
    page.see("1 of them not recognised")
    page.tap_on(".rings g.none")
    page.see("Which log is it?")
    page.tap("Not one of our logs")
    page.see("Leave out the 1 marked as not yours.")
    page.see("and none is left open.")
    assert served.kit.standings(session)[3] == "inferred"


def test_what_is_typed_stays_while_photos_are_read(served):
    session = served.kit.load(zone_id=served.kit.zone)
    page = served.open(f"#/loading/{session}")
    page.photo("From behind", served.file("rear", truck_jpg((1, 2))))
    page.see("Looking for log ends.")
    page.type("Log number or tag", "TL-000004")
    before = time.monotonic()
    while served.kit.dispatch.view(session).reading or time.monotonic() - before < 4:  # the screen asks every three seconds
        time.sleep(0.1)
    typed = "document.querySelector('input[aria-label=\"Log number or tag\"]')"
    assert page.js(f"{typed}.value") == "TL-000004" and page.js(f"document.activeElement === {typed}")
    page.js(f"{typed}.blur()")
    page.see("Recognised by the wood (2)")
    assert page.js(f"{typed}.value") == "TL-000004"


def test_what_went_wrong_comes_into_view(served):
    page = served.open(f"#/loading/{served.kit.load(zone_id=served.kit.zone)}", (360, 560))
    page.type("Log number or tag", "TL-000099")
    page.tap("Add it")
    page.tap("I saw it being loaded")
    page.tap("Save")
    page.until("[...document.querySelectorAll('.error')].some((box) => box.textContent)")
    picture(page, "problem")
    assert problem_in_view(page)


def test_a_log_is_claimed_and_the_claim_taken_back(served):
    session = served.kit.load(zone_id=served.kit.zone)
    page = served.open(f"#/loading/{session}", DESK)
    page.type("Log number or tag", "tl-000002")
    page.tap("Add it")
    page.tap("I saw it being loaded")
    page.tap("Save")
    page.see("Confirmed by a person (1)")
    assert served.kit.standings(session) == {2: "confirmed"}
    page.tap("Confirmed by a person (1)")
    page.tap("Take it back")
    page.until("!document.body.innerText.includes('Confirmed by a person (1)')")
    assert served.kit.standings(session) == {}


def test_logs_are_found_and_moved(served):
    served.yard.inventory.add_zone("Near the gate", "Ravi")
    page = served.open("#/inventory", DESK)
    page.see("5 logs")
    page.type("Find a log", "000003")
    page.see("1 log,")
    page.tap("Move logs to another zone")
    page.tap_on("input[aria-label='Choose TL-000003']")
    page.js("(() => { const box = document.querySelector('select[aria-label=\"Zone they were moved to\"]'); box.selectedIndex = 1; box.dispatchEvent(new Event('change')); })()")
    page.tap("Save the move")
    page.see("1 log moved")
    assert served.log("TL-000003").zone == "Near the gate"


def test_a_registered_log_is_changed_with_a_reason(served):
    page = served.open("#/log/1")
    page.tap("Change these")
    page.type("Length in metres", "3.6")
    page.tap("Save")
    page.until("document.querySelector('dialog .error').textContent")  # a length needs a reason
    page.type("Why the length changes", "Measured once more")
    page.tap("Save")
    page.see("“Measured once more”")
    assert served.log("TL-000001").length_m == 3.6
    page.tap("Measure end A again")
    page.photo("Take it again", served.file("again", end_jpg(1, 42, 38, roll=3.0)))
    page.tap("Checked with a better photo")
    page.tap("Save")
    page.until("document.querySelector('.logstrip').innerText.includes('39.9') || document.querySelector('.logstrip').innerText.includes('40.')", 20)
    assert served.log("TL-000001").ends["A"].accepted.reason == "Checked with a better photo"


def test_a_log_that_someone_else_changed_is_shown_anew(served):
    page = served.open("#/log/1")
    page.tap("Change these")
    served.yard.inventory.change(1, "Ravi", served.log("TL-000001").version, {"species": "Neem"}, None)
    page.type("Note", "Near the wall")
    page.tap("Save")
    page.see("Someone else changed this log meanwhile. Look at it again.")
    page.see("Neem")
    picture(page, "log-changed-meanwhile")
    assert problem_in_view(page)
    page.tap("Change these")
    page.type("Note", "Near the wall")
    page.tap("Save")
    page.see("Near the wall")
    log = served.log("TL-000001")
    assert (log.species, log.note) == ("Neem", "Near the wall")


def test_a_slow_connection_does_not_look_like_somebody_else(served, monkeypatch):
    kit = served.kit
    log_id = kit.inventory.start(new_key("log"), "Ravi")  # begun on another phone
    kit.shoot(log_id, "A", end_jpg(20))
    kit.shoot(log_id, "B", end_jpg(520, 38, 34))
    change = served.yard.inventory.change

    def slowly(*what, **more) -> None:
        time.sleep(1.5)
        change(*what, **more)

    monkeypatch.setattr(served.yard.inventory, "change", slowly)
    page = served.open(f"#/log/{log_id}/measure")
    page.type("Length in metres", "3")
    time.sleep(1.2)  # the first change is on its way, and not answered yet
    page.type("Length in metres", "3.6")
    end = time.monotonic() + 15
    while served.log("TL-000006").length_m != 3.6 and time.monotonic() < end:
        time.sleep(0.1)
    assert served.log("TL-000006").length_m == 3.6 and "Someone else" not in page.text()


def test_another_log_in_the_photo_does_not_change_a_registered_one(served):
    page = served.open("#/log/1/again/A")
    page.photo("Take it again", served.file("wrong", end_jpg(77, 30, 28)))
    page.tap("Checked with a better photo")
    page.tap("Save")
    page.see("The wood does not look like end A of TL-000001. Check the number of the log.", 20)
    page.see("End A stays at 38.0 cm.")
    picture(page, "other-log")
    before = served.log("TL-000001")
    assert before.ends["A"].accepted.diameter_cm > 36 and before.ends["A"].latest.state == "refused"
    page.tap("It is TL-000001 all the same")
    page.tap("I read its number or tag")
    page.tap("Save")
    page.until("document.querySelector('.large-number') && document.querySelector('.large-number').innerText.startsWith('28.9')", 20)
    assert served.log("TL-000001").ends["A"].accepted.reason == "I read its number or tag"


def test_two_ends_that_hardly_belong_together_are_asked_about(served):
    page = served.open("#/measure")
    page.photo("Take the photo of end A", served.file("a", end_jpg(20, 44, 40)))
    page.see("Give or take", 20)
    page.tap("Go to end B")
    page.photo("Take the photo of end B", served.file("b", end_jpg(520, 26, 24)))
    page.see("Give or take", 20)
    page.tap("Enter the length")
    page.type("Length in metres", "3.8")
    page.tap("Register TL-000006")
    page.see("End A measures 42 cm and end B 25 cm. Check that both ends belong to this log.")
    picture(page, "ends-differ")
    page.tap("It is much thicker at the root")
    page.tap("Register it")
    page.see("TL-000006 is in the yard")
    assert "It is much thicker at the root" in [entry.reason for entry in served.log("TL-000006").history]


def test_the_field_study_is_kept(served):
    page = served.open("#/study")
    page.type("Log number or tag", "TL-000002")
    page.tap("Open")
    page.type("Girth of end A in cm", "120")
    page.type("Girth of end B in cm", "114,5")
    page.type("Length in metres", "3.8")
    page.tap("Save the tape measurement")
    page.see("Saved")
    page.photo("Take the photo", served.file("later", end_jpg(2, marker=False, light=0.7)))
    page.see("Photos so far")
    view = served.yard.study.view(2)
    assert view.items[0].truth.girth_b_cm == 114.5 and view.items[0].photos[0].end == "A"


@pytest.fixture
def signed(browser, tmp_path, monkeypatch):
    """The same yard with accounts: Asha in the office, Ravi in the yard."""
    monkeypatch.setattr("src.api.PROJECT_ROOT", tmp_path)
    app = Served(browser, tmp_path, own_five_logs(tmp_path), login=True)
    with httpx.Client(base_url=f"http://127.0.0.1:{app.port}") as office:
        assert office.post("/setup", json={"name": "Asha", "password": "office-word-1"}).status_code == 200
        assert office.post("/people", json={"name": "Ravi", "password": "yard-word-22", "role": "yard"}).status_code == 200
    yield app
    problems = [problem for page in app.pages for problem in page.problems]
    app.stop()
    assert problems == []


def test_a_photo_with_a_few_round_shapes_gives_no_count_by_itself(served, monkeypatch):
    three = [_LogCandidate((x, 200.0), 60.0, 0.9, 2827.0, 0.4, "hough") for x in (100.0, 200.0, 300.0)]
    monkeypatch.setattr(RearAuditPipeline, "_detect_ordered_candidates", lambda self, image: (three, 0, 0, True))
    page = served.open("#/tools/photo")
    page.photo("Choose or take a photo", served.file("bowl", end_jpg(20)))
    page.see("Only 3 round shapes were found.")
    page.see("No count for this photo")
    assert page.js("document.querySelector('.viewer')") is None
    page.tap("It is a stack, count it anyway")
    page.until("document.querySelector('.viewer')")


@pytest.mark.login
def test_the_yard_measures_and_the_office_releases(signed):
    session = signed.kit.load(zone_id=signed.kit.zone)
    signed.kit.snap(session, 1, 2)
    page = signed.open()
    page.see("Sign in")
    page.type("Your name", "Ravi")
    page.type("Password", "yard-word-22")
    page.tap("Sign in", "button")
    page.see("Measure a new log")
    page.go(f"#/loading/{session}")
    page.see("The office releases the truck when nothing is open any more.")
    assert "Release the truck" not in page.text()
    page.go("#/reports")
    page.see("Only the office can use this page.")

    port = signed.port
    signed.stop()
    page.go("#/measure")  # already signed in, so photos can be taken although the computer is off
    page.photo("Take the photo of end A", signed.file("a", end_jpg(20)))
    page.see("No connection: 1 photo waits on this phone")
    signed.start(port)
    page.until("Outbox.items().length === 0", 40)
    page.see("Give or take")
    assert signed.log("TL-000006").ends["A"].accepted.by == "Ravi"  # entered under the name of whoever took it

    office = signed.open()
    office.type("Your name", "Asha")
    office.type("Password", "office-word-1")
    office.tap("Sign in", "button")
    office.see("Measure a new log")
    office.go(f"#/loading/{session}")
    office.tap("Release the truck")
    office.type("Reason", "Both logs were seen")
    office.tap("Release", "dialog button")
    office.see("Manifest DM-00001")
    assert signed.kit.dispatch.view(session).ended_by == "Asha"


PLACES = ["#/", "#/account", "#/scan", "#/inventory", "#/dispatch", "#/dispatch/new", "#/loading/1", "#/face/1", "#/log/1", "#/log/1/again/A", "#/measure", "#/stock", "#/ground/2", "#/study", "#/study/1", "#/outbox", "#/reports", "#/consignments", "#/new", "#/tools"]


@pytest.mark.parametrize("size", [(350, 640), PHONE, (1000, 700), DESK], ids=["small", "phone", "tablet", "desk"])
def test_every_screen_fits(served, size):
    session = served.kit.load(zone_id=served.kit.zone, party="Sample Traders and Sons")
    served.kit.snap(session, 1, 2, 88)
    served.kit.ground(session, 4, 5)
    page = served.open(size=size)
    for place in PLACES:
        page.go(place)
        page.until("document.querySelector('#screen h1, #screen .plate, #screen h2')")
        assert "Something went wrong" not in page.text(), place
        assert page.js("document.documentElement.scrollWidth - innerWidth") <= 0, f"{place} is wider than the screen"
        faults = page.js("""(() => { const shown = (node) => node.checkVisibility() && node.getClientRects().length;
            const name = (node) => (node.getAttribute('aria-label') || node.innerText || node.title || '').trim();
            const all = [...document.querySelectorAll('#page button, #page a, #page input, #page select, #page textarea')].filter(shown);
            const labelled = (node) => node.getAttribute('aria-label') || node.closest('label');
            return [...all.filter((node) => ['BUTTON', 'A'].includes(node.tagName) && !name(node)).map((node) => 'no name: ' + node.outerHTML.slice(0, 90)),
              ...all.filter((node) => ['INPUT', 'SELECT', 'TEXTAREA'].includes(node.tagName) && node.type !== 'file' && !labelled(node)).map((node) => 'no label: ' + node.outerHTML.slice(0, 90)),
              ...[...document.querySelectorAll('#page img:not([alt])')].map(() => 'a picture without alt'),
              ...all.filter((node) => node.tagName === 'BUTTON' && node.getBoundingClientRect().height < 43.5).map((node) => 'too low to tap: ' + node.outerHTML.slice(0, 90))]; })()""")
        assert faults == [], place
        picture(page, f"{size[0]}{place.replace('#', '').replace('/', '-')}")
