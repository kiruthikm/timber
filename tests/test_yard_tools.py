"""The command line tools of the yard: moving to another database, backup and restore, and the lens of a phone."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np
import pytest

from scripts import backup, calibrate_camera, rebuild_fingerprints
from src.accounts import Accounts
from src.schemas import AppConfig, load_settings
from src.storage import SqliteRecords
from src.yard.app import Yard
from src.yard.calibration import Lens, load_lens
from src.yard.database import MIGRATIONS, YardDatabase
from src.yard.transfer import TABLES, copy_yard
from tests.stores import POSTGRES_URL, postgres_for
from tests.yard_kit import Kit, end_jpg, own_five_logs

SETTINGS = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


# --- to another database -----------------------------------------------------------------------------------------


def used_yard(folder: Path) -> Kit:
    """A yard with something in most of its tables."""
    kit = own_five_logs(folder)
    truck = kit.load(zone_id=kit.zone)
    kit.snap(truck, 1, 2)
    kit.ground(truck, 4, 5)
    kit.approve(truck)
    kit.inventory.void(kit.logs[3], "Asha", "Measured twice", same_as=kit.code(kit.logs[4]))  # points to a later row
    return kit


def test_every_table_is_copied():
    made = re.findall(r"CREATE TABLE (\w+)", " ".join(sql for step in MIGRATIONS for sql in step))
    assert sorted(made) == sorted(TABLES)


def test_the_yard_moves_to_another_database_whole(tmp_path):
    kit = used_yard(tmp_path / "yard")
    source, target = kit.db.store, SqliteRecords(tmp_path / "other.db")
    counted = copy_yard(source, target)
    assert counted["logs"] == 5 and counted["fingerprints"] == 10 and counted["manifests"] == 1 and counted["faces"] >= 4 and counted["audit"] > 5
    assert copy_yard(source, target) == counted  # again does no harm
    with YardDatabase(target).change() as q:
        assert q.value("SELECT same_as FROM logs WHERE id = ?", kit.logs[3]) == kit.logs[4]
        assert q.insert("trucks", plate="TN09ZZ0001", created_at="t") == counted["trucks"] + 1
    with pytest.raises(ValueError, match="of its own"):
        copy_yard(source, target)


@pytest.mark.skipif(not POSTGRES_URL, reason="TIMBER_TEST_POSTGRES_URL is not set")
def test_the_yard_moves_to_postgres_and_goes_on_numbering(tmp_path):
    between, target = SqliteRecords(tmp_path / "between.db"), postgres_for(tmp_path / "target")
    counted = copy_yard(used_yard(tmp_path / "yard").db.store, between)
    assert copy_yard(between, target) == counted
    with YardDatabase(target).change() as q:
        assert q.insert("trucks", plate="TN09ZZ0001", created_at="t") == counted["trucks"] + 1


def test_nothing_is_copied_from_a_database_without_a_yard_or_of_another_version(tmp_path):
    empty, target = SqliteRecords(tmp_path / "empty.db"), SqliteRecords(tmp_path / "target.db")
    assert copy_yard(empty, target) == {} and YardDatabase(empty).version() == 0 == YardDatabase(target).version()
    with YardDatabase(empty).change() as q:
        q.rows("INSERT INTO schema_version (version, applied_at) VALUES (99, 't')")
    with pytest.raises(ValueError, match="step 99"):
        copy_yard(empty, target)


# --- backup and restore --------------------------------------------------------------------------------------------


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A project folder with an account, two photos of the yard and an old report, as the app would leave it."""
    root = tmp_path / "project"
    monkeypatch.setattr("src.storage.PROJECT_ROOT", root)
    (root / "config").mkdir(parents=True)
    shutil.copy(SETTINGS, root / "config" / "settings.yaml")
    config = load_settings(SETTINGS)
    store = SqliteRecords(root / config.database.sqlite_file)
    Accounts(store, 1).add("Asha", "teak-and-rope", "office")
    yard = Yard(config, store, lambda: None, root)
    for face in (1, 2):
        part = yard.photos.incoming()
        part.write_bytes(end_jpg(face))
        kept = yard.photos.keep(part, "photo.jpg")
        with yard.db.change() as q:
            yard.photos.record(q, kept, "Asha")
        yard.photos.preview(kept.file, 320)
    (root / "data/outputs/reports").mkdir(parents=True)
    (root / "data/outputs/reports/a.json").write_text("{}")
    return root, config, yard


def test_a_backup_is_whole_and_takes_only_what_is_new(place, tmp_path):
    root, config, _ = place
    first = backup.make(config, root, tmp_path / "disk", "2026-01-01-100000")
    assert backup.check(first, closely=True) == {"loads": 0, "accounts": 1, "people": 1, "logs": 0, "photos": 2, "pictures": 0}
    assert json.loads((first / backup.NOTE).read_text())["new_files"] == 3
    files = tmp_path / "disk" / backup.FILES
    assert (files / "reports/a.json").is_file() and not (files / "yard/previews").exists()
    second = backup.make(config, root, tmp_path / "disk", "2026-01-02-100000")
    assert json.loads((second / backup.NOTE).read_text())["new_files"] == 0
    assert backup.newest(tmp_path / "disk") == second and backup.newest(tmp_path / "disk", first.name) == first


def test_a_damaged_backup_is_not_called_whole(place, tmp_path):
    root, config, _ = place
    folder = backup.make(config, root, tmp_path / "disk")
    photo = next((tmp_path / "disk/files/yard/photos").rglob("*.jpg"))
    raw = photo.read_bytes()
    photo.write_bytes(raw[:-1] + b"x")  # of the same length
    backup.check(folder)
    with pytest.raises(ValueError, match="1 photo"):
        backup.check(folder, closely=True)
    photo.unlink()
    with pytest.raises(ValueError, match="missing"):
        backup.check(folder)
    photo.write_bytes(raw)
    (folder / backup.DATABASE).write_bytes(b"not a database" * 200)
    with pytest.raises(ValueError, match="cannot be read"):
        backup.check(folder)


def test_a_backup_is_put_back_and_nothing_is_thrown_away(place, tmp_path):
    root, config, yard = place
    folder = backup.make(config, root, tmp_path / "disk")
    Accounts(yard.db.store, 1).add("Mani", "teak-and-rope", "yard")  # after the backup
    (root / "data/outputs/reports/a.json").write_text('{"newer": true}')
    shutil.rmtree(root / "data/outputs/yard/photos")
    said = " ".join(backup.restore(config, root, folder))
    assert [person.name for person in Accounts(SqliteRecords(yard.db.store.path), 1).people()] == ["Asha"]
    aside = list(yard.db.store.path.parent.glob("timber.db.replaced-*"))
    assert len(aside) == 1 and len(Accounts(SqliteRecords(aside[0]), 1).people()) == 2
    assert len(list((root / "data/outputs/yard/photos").rglob("*.jpg"))) == 2 and "2 file(s) were put back" in said
    assert "newer" in (root / "data/outputs/reports/a.json").read_text() and "left as they are" in said


def test_a_backup_does_not_go_into_the_folder_it_copies(place):
    root, config, _ = place
    with pytest.raises(ValueError, match="outside"):
        backup.make(config, root, root / "data/outputs/backup")


def test_the_backup_command(place, tmp_path, monkeypatch, capsys):
    root, _, _ = place
    monkeypatch.setattr(backup, "PROJECT_ROOT", root)
    disk, settings = str(tmp_path / "disk"), ["--config", str(SETTINGS)]
    assert backup.main([*settings, "check", disk]) == 1 and "no backup" in capsys.readouterr().err
    assert backup.main([*settings, "make", disk]) == 0 and "is whole: 1 account(s)" in capsys.readouterr().out
    assert backup.main([*settings, "check", disk, "--closely"]) == 0
    with pytest.raises(SystemExit):
        backup.main([*settings, "restore", disk])  # without saying that the app is stopped
    assert backup.main([*settings, "restore", disk, "--app-is-stopped"]) == 0


def test_fingerprints_are_made_again_from_their_pictures(tmp_path, monkeypatch, capsys):
    kit = own_five_logs(tmp_path)

    def spots() -> list[int]:
        with kit.db.read() as q:
            return [row["spots"] for row in q.rows("SELECT spots FROM fingerprints ORDER BY id")]

    before = spots()
    with kit.db.change() as q:
        q.rows("UPDATE fingerprints SET spots = 0")
    monkeypatch.setattr(rebuild_fingerprints, "open_records", lambda _config: kit.db.store)
    monkeypatch.setattr(rebuild_fingerprints, "Yard", lambda *_: kit.yard)
    assert rebuild_fingerprints.main() == 0 and "Made 10" in capsys.readouterr().out
    # The kept pictures are JPEG, so a few spots come out differently.
    assert all(abs(now - then) <= 0.1 * then for now, then in zip(spots(), before))
    assert [found.candidate.log_id for found in kit.inventory.gallery.search(kit.inventory.fetch(1))][0] == kit.code(kit.logs[0])


# --- the lens ------------------------------------------------------------------------------------------------------

SIZE = (1600, 1200)
MATRIX = np.array([[1300.0, 0, 800], [0, 1300.0, 600], [0, 0, 1]])
BEND = np.array([0.12, -0.05, 0.0, 0.0, 0.0])
# How the phone was held: turned right, turned down, distance, and where the sheet lay.
TURNS = [(0, 0, 27, 0, 0), (25, 0, 30, 2, 0), (-25, 0, 30, -2, 0), (0, 25, 30, 0, 2), (0, -25, 30, 0, -2),
         (20, 20, 28, 7, 5), (-20, 20, 28, -7, 5), (20, -20, 28, 7, -5), (-20, -20, 28, -7, -5), (10, 0, 26, 0, 1)]


def pattern_photos(turns) -> list[np.ndarray]:
    """The pattern on a table, seen by a phone whose lens bends."""
    sheet = calibrate_camera.pattern_sheet(dpi=110)
    y, x = np.mgrid[0 : SIZE[1], 0 : SIZE[0]].astype(np.float32)
    back = cv2.undistortPoints(np.stack([x.ravel(), y.ravel()], 1).reshape(-1, 1, 2), MATRIX, BEND, P=MATRIX).reshape(SIZE[1], SIZE[0], 2).astype(np.float32)
    corners = np.float32([[0, 0], [sheet.shape[1], 0], [sheet.shape[1], sheet.shape[0]], [0, sheet.shape[0]]])
    page = np.array([[-14.85, -10.5, 0], [14.85, -10.5, 0], [14.85, 10.5, 0], [-14.85, 10.5, 0]])
    photos = []
    for number, (right, down, distance, dx, dy) in enumerate(turns):
        turn, _ = cv2.Rodrigues(np.radians([down, right, 3.0 * number]))
        there = page @ turn.T + np.array([dx, dy, distance])
        seen = (there @ MATRIX.T)[:, :2] / there[:, 2:]
        flat = cv2.warpPerspective(sheet, cv2.getPerspectiveTransform(corners, seen.astype(np.float32)), SIZE, flags=cv2.INTER_AREA, borderValue=120)
        photos.append(cv2.remap(flat, back[:, :, 0], back[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return photos


def test_the_bend_of_a_lens_is_found_from_photos_of_the_pattern(tmp_path):
    photos = pattern_photos(TURNS)
    photos[2] = cv2.rotate(photos[2], cv2.ROTATE_90_CLOCKWISE)  # one taken with the phone upright
    solved = calibrate_camera.solve(photos, "acme-x1-24mm")
    assert solved.photos >= 8 and solved.error_px < 0.5
    grid = np.array([[x, y] for x in (60, 400, 800, 1200, 1540) for y in (60, 600, 1140)], dtype=float)
    true = Lens("true", MATRIX, BEND, SIZE).straighten(grid, SIZE)
    off = np.linalg.norm(solved.lens.straighten(grid, SIZE) - true, axis=1)
    assert np.linalg.norm(grid - true, axis=1).max() > 25 and off.max() < 4  # pixels
    assert calibrate_camera.changes(solved.lens)["near a corner"] > 3
    calibrate_camera.save(solved, tmp_path)
    kept = load_lens(tmp_path, "acme-x1-24mm", (3200, 2400))
    assert np.allclose(kept.straighten(2 * grid, (3200, 2400)), 2 * solved.lens.straighten(grid, SIZE), atol=0.01)


def test_photos_that_cannot_tell_the_bend_are_refused():
    with pytest.raises(ValueError, match="are needed"):
        calibrate_camera.solve(pattern_photos(TURNS[:3]))
    with pytest.raises(ValueError, match="corners too"):
        calibrate_camera.solve(pattern_photos([(right, down, 60, 0, 0) for right, down, *_ in TURNS]))


def test_a_lens_works_for_a_phone_held_upright_too():
    lens = Lens("x", MATRIX, BEND, SIZE)
    lying = np.array([[100.0, 80.0], [1500.0, 700.0]])
    upright = np.column_stack([1200 - lying[:, 1], lying[:, 0]])  # turned a quarter
    straight = lens.straighten(lying, SIZE)
    assert np.allclose(lens.straighten(upright, (1200, 1600)), np.column_stack([1200 - straight[:, 1], straight[:, 0]]), atol=0.01)
    assert lens.fits((1200, 1600)) and not lens.fits((900, 1600))


# --- settings --------------------------------------------------------------------------------------------------------


def test_the_yard_settings_in_the_file_are_the_ones_in_the_code():
    config, fresh = load_settings(SETTINGS), AppConfig()
    for section in ("measurement", "timberid", "yard"):
        assert getattr(config, section) == getattr(fresh, section)


def test_the_environment_changes_a_setting_and_a_wrong_name_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv("TIMBER__MEASUREMENT__BASIS", "tape")
    monkeypatch.setenv("TIMBER__LOGIN__DAYS", "30")
    config = load_settings(SETTINGS)
    assert (config.measurement.basis, config.login.days, config.login.required) == ("tape", 30, True)
    monkeypatch.setenv("TIMBER__LOGIN__DAY", "30")
    with pytest.raises(ValueError, match="TIMBER__LOGIN__DAY is not a setting"):
        load_settings(SETTINGS)
    monkeypatch.delenv("TIMBER__LOGIN__DAY")
    (tmp_path / "s.yaml").write_text("timberid:\n  accept_point: 5\n")
    with pytest.raises(ValueError, match="accept_point"):
        load_settings(tmp_path / "s.yaml")
