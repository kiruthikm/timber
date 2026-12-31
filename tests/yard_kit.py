"""A whole yard for the tests: real database, files and jobs, with made-up photos and a stand-in for the models."""

from __future__ import annotations

import atexit
from datetime import datetime, timedelta
from functools import lru_cache
import io
import itertools
from pathlib import Path
import shutil
import tempfile
from typing import Callable, Optional
from xml.etree import ElementTree
import zipfile

import cv2
import numpy as np
from PIL import Image

from src.photo_quality import PhotoCheck
from src.schemas import AppConfig, load_settings
from src.storage import RecordStore, SqliteRecords
from src.yard.app import Yard
from src.yard.ends import FoundEnds
from src.yard.transfer import copy_yard
from tests.stores import POSTGRES_URL, records_in
from tests.yard_scenes import Camera, ColourSam, ellipse, empty_photo, put_face, put_marker

SMALL = dict(distance_cm=200, focal_px=1500, size=(960, 960))  # small photos, so the tests are quick
_keys = itertools.count(1)


def new_key(what: str = "key") -> str:
    return f"{what}-{next(_keys):06d}"


@lru_cache(maxsize=256)
def end_jpg(face: int, width_cm: float = 40.0, height_cm: float = 36.0, marker: bool = True, tilt: float = 0.0, roll: float = 0.0, light: float = 1.0) -> bytes:
    """A photo of cut face number ``face`` with the marker beside it, as the phone would send it."""
    camera = Camera(tilt=tilt, roll=roll, **SMALL)
    photo = empty_photo(camera, face)
    put_face(photo, camera, ellipse(width_cm, height_cm), face)
    if marker:
        put_marker(photo, camera, (width_cm / 2 + 11, 0, 0))
    done, data = cv2.imencode(".jpg", np.clip(photo * light, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert done
    return data.tobytes()


@lru_cache(maxsize=64)
def truck_jpg(faces: tuple[int, ...], hidden: tuple[int, ...] = (), seed: int = 0) -> bytes:
    """A photo of several cut faces, smaller and turned, as on the back of a truck. ``hidden`` ones show a sliver."""
    camera = Camera(distance_cm=420, focal_px=2400, size=(1800, 1200))
    photo = empty_photo(camera, 1000 + seed)
    for place, face in enumerate(faces):
        x, y = -118 + 47 * (place % 6), -60 + 46 * (place // 6)
        turned = Camera(distance_cm=420, focal_px=2400, size=(1800, 1200), roll=0)
        put_face(photo, turned, ellipse(40, 36), face, at=(x, y, 0))
        if face in hidden:
            cx, cy = 900 + x * 2400 / 420, 600 + y * 2400 / 420
            cv2.rectangle(photo, (int(cx - 125), int(cy - 115)), (int(cx + 90), int(cy + 115)), (96, 112, 100), -1)
    done, data = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert done
    return data.tobytes()


def dated(jpg: bytes, hours_ago: float) -> bytes:
    """The same photo with the time in it that a phone writes."""
    photo = Image.open(io.BytesIO(jpg))
    more = photo.getexif()
    more[0x0132] = (datetime.now() - timedelta(hours=hours_ago)).strftime("%Y:%m:%d %H:%M:%S")
    out = io.BytesIO()
    photo.save(out, "JPEG", quality=95, exif=more)
    return out.getvalue()


def find_patches(photo: Path, config, detector, out_dir: Path, name: str) -> FoundEnds:
    """Stands in for the rear photo count: every wood-coloured patch of a likely size."""
    image = cv2.imread(str(photo)).astype(np.int32)
    patch = cv2.morphologyEx(((image[:, :, 2] - image[:, :, 0]) > 45).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(patch)
    circles = [(float(x), float(y), float(2 * np.sqrt(s[4] / np.pi))) for s, (x, y) in zip(stats[1:], centers[1:]) if s[4] > 900]
    checks = [] if circles else [PhotoCheck(code="no_logs", severity="retake", message="No log ends could be made out.", value=0.0)]
    return FoundEnds(circles, checks)


class Kit:
    """A yard in a folder of its own, driven like the app drives it but without waiting."""

    def __init__(self, folder: Path, config: Optional[AppConfig] = None, records: Callable[[Path], RecordStore] = records_in) -> None:
        self.folder, self._records = Path(folder), records
        self.config = config or load_settings(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
        self.sam = ColourSam()
        self.yard = self.open()

    def open(self) -> Yard:
        """The same yard after the app was started again."""
        self.yard = Yard(self.config, self._records(self.folder), lambda: self.sam, self.folder).ready()
        self.inventory, self.dispatch, self.db = self.yard.inventory, self.yard.dispatch, self.yard.db
        self.dispatch._find_ends = find_patches
        return self.yard

    def work(self) -> int:
        return self.yard.jobs.run_waiting()

    def keep(self, jpg: bytes, name: str = "photo.jpg"):
        part = self.yard.photos.incoming()
        part.write_bytes(jpg)
        return self.yard.photos.keep(part, name)

    def shoot(self, log_id: int, end: str, jpg: bytes, by: str = "Ravi", **more) -> int:
        made = self.inventory.add_photo(log_id, end, self.keep(jpg), new_key("photo"), by, **more)
        self.work()
        return made

    def add_log(self, face: int, *, length_m: float = 3.8, zone_id: Optional[int] = None, a_cm: float = 40.0, b_cm: float = 38.0, species: str = "SAMPLE") -> int:
        """A registered log with faces ``face`` (end A) and ``face + 500`` (end B)."""
        log_id = self.inventory.start(new_key("log"), "Ravi", zone_id=zone_id, species=species)
        self.shoot(log_id, "A", end_jpg(face, a_cm, a_cm - 4))
        self.shoot(log_id, "B", end_jpg(face + 500, b_cm, b_cm - 4))
        self.inventory.register(log_id, "Ravi", length_m=length_m)
        return log_id

    def code(self, log_id: int) -> str:
        return self.inventory.view(log_id).code

    def status(self, log_id: int) -> str:
        return self.inventory.view(log_id).status

    def load(self, plate: str = "TN01AB1234", **more) -> int:
        return self.dispatch.start(new_key("session"), plate, "Ravi", **more)

    def snap(self, session_id: int, *faces: int, view: str = "rear", hidden: tuple[int, ...] = (), seed: int = 0) -> int:
        """Photograph faces on the truck."""
        return self._scan(self.dispatch.view(session_id).truck_scan.id, truck_jpg(faces, hidden, seed), view)

    def ground(self, session_id: int, *faces: int, complete: bool = True, hidden: tuple[int, ...] = (), seed: int = 50, counted: Optional[int] = None) -> int:
        """Photograph what is left in the zone, and count it: as many as are in the photo, unless told otherwise."""
        scan = self.dispatch.start_ground_scan("Ravi", session_id=session_id)
        if faces:
            self._scan(scan, truck_jpg(faces, hidden, seed), "ground")
        self.dispatch.finish_ground_scan(scan, complete, "Ravi", len(faces) if counted is None else counted)
        return scan

    def _scan(self, scan_id: int, jpg: bytes, view: str) -> int:
        made = self.dispatch.add_photo(scan_id, self.keep(jpg), new_key("photo"), view, "Ravi")
        self.work()
        return made

    def standings(self, session_id: int) -> dict[int, str]:
        return {line.log_id: line.standing for line in self.dispatch.view(session_id).result.lines}

    def problems(self, session_id: int) -> set[str]:
        return {problem.code for problem in self.dispatch.view(session_id).result.problems}

    def approve(self, session_id: int, reason: Optional[str] = "Checked by hand", by: str = "Owner") -> str:
        return self.dispatch.approve(session_id, by, self.dispatch.view(session_id).version, reason)


def _in_a_file(folder: Path) -> RecordStore:
    return SqliteRecords(folder / "records.db")


def five_logs(folder: Path) -> Kit:
    """Five logs in the zone North: faces 1 to 5 at end A, 501 to 505 at end B."""
    kit = Kit(folder, records=_in_a_file)
    kit.zone = kit.inventory.add_zone("North", "Ravi")
    kit.logs = [kit.add_log(face, zone_id=kit.zone) for face in range(1, 6)]
    return kit


@lru_cache(maxsize=1)
def _five_logs_once() -> Kit:
    folder = Path(tempfile.mkdtemp(prefix="five-logs-"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return five_logs(folder)


def own_five_logs(folder: Path) -> Kit:
    """Five logs for one test to change. They are measured once in a test run and copied after that."""
    return copy_of(_five_logs_once(), folder)


def copy_of(kit: Kit, folder: Path) -> Kit:
    """The same yard in another folder, so a test can change it. Much quicker than measuring the logs again."""
    shutil.copytree(kit.folder, folder, dirs_exist_ok=True)
    if POSTGRES_URL:
        copy_yard(_in_a_file(folder), records_in(folder))
    copy = Kit(folder)
    copy.zone, copy.logs = kit.zone, list(kit.logs)
    return copy


_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_xlsx(content: bytes, page: int = 1) -> dict[str, tuple[object, Optional[str]]]:
    """Cells of one page of a workbook as ref -> (value, formula), read straight from the file."""
    with zipfile.ZipFile(io.BytesIO(content)) as book:
        shared = []
        if "xl/sharedStrings.xml" in book.namelist():
            shared = ["".join(t.text or "" for t in item.iter(f"{_MAIN}t")) for item in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        sheet = ElementTree.fromstring(book.read(f"xl/worksheets/sheet{page}.xml"))
    cells: dict[str, tuple[object, Optional[str]]] = {}
    for cell in sheet.iter(f"{_MAIN}c"):
        value, formula = cell.find(f"{_MAIN}v"), cell.find(f"{_MAIN}f")
        if value is not None and value.text is not None:
            cells[cell.get("r", "")] = (shared[int(value.text)] if cell.get("t") == "s" else float(value.text), formula.text if formula is not None else None)
    return cells
