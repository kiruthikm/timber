"""Keep a copy of everything the app has, check it, and put it back.

    python scripts/backup.py make E:/timber-backup                    the app may go on running
    python scripts/backup.py check E:/timber-backup                   is the newest copy whole?
    python scripts/backup.py restore E:/timber-backup --app-is-stopped

``make`` saves the database of this moment in a folder with the date, and adds new photos and reports to ``files``
beside it. A photo is copied once, so the next backup takes only what is new. Nothing is ever deleted from a backup.
``restore`` takes the newest one, or the one named with ``--of 2026-12-30-101500``. What it would replace is kept
beside it under another name.

A backup holds accounts, customers' names and photos: keep it on a disk that only you can reach, never in git. The
``.env`` file is not in it, because it holds the password of the database. Write that down elsewhere.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from typing import Iterator, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.copy_records import compare, copy  # noqa: E402
from src.schemas import AppConfig, load_settings  # noqa: E402
from src.storage import KINDS, RecordStore, SqliteRecords, StorageError, open_records  # noqa: E402
from src.yard.database import YardDatabase  # noqa: E402
from src.yard.transfer import copy_yard  # noqa: E402

DATABASE, NOTE, FILES = "timber.db", "backup.json", "files"
_LEFT_OUT = {"previews", "incoming"}  # made again when they are needed, and half received files
_CHUNK = 1 << 20


def _copy_store(source: RecordStore, target: RecordStore) -> None:
    records = {kind: source.all(kind) for kind in KINDS}
    compare(records, target)
    copy_yard(source, target)
    copy(records, target)


def _copy_file(source: Path, target: Path) -> None:
    """A copy that is there whole or not at all, also when the disk is pulled out."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        shutil.copy2(source, part)
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def _files(folder: Path, photos_dir: str) -> Iterator[Path]:
    for path in sorted(folder.rglob("*")):
        inside = path.relative_to(folder)
        if path.is_file() and path.suffix != ".part" and not (inside.parts[0] == photos_dir and len(inside.parts) > 1 and inside.parts[1] in _LEFT_OUT):
            yield inside


def _same(one: Path, other: Path) -> bool:
    if not other.is_file():
        return False
    a, b = one.stat(), other.stat()
    return a.st_size == b.st_size and abs(a.st_mtime - b.st_mtime) < 2.0  # some disks round the time


def make(config: AppConfig, root: Path, to: Path, stamp: Optional[str] = None) -> Path:
    """Make a backup and return its folder."""
    outputs = (root / config.paths.outputs_dir).resolve()
    to = to.resolve()
    if to == outputs or outputs in to.parents:
        raise ValueError("Keep the backup outside the app's own folders, best on another disk.")
    folder = to / (stamp or datetime.now().strftime("%Y-%m-%d-%H%M%S"))
    folder.mkdir(parents=True)
    store = open_records(config.database)
    try:
        saved = folder / DATABASE
        if isinstance(store, SqliteRecords):
            if not store.path.is_file():
                raise ValueError(f"There is no database at {store.path}.")
            with closing(sqlite3.connect(store.path)) as live, closing(sqlite3.connect(saved)) as kept:
                live.backup(kept)  # one moment of it, while others go on writing
        else:
            _copy_store(store, SqliteRecords(saved))
    finally:
        store.close()
    settings = root / "config" / "settings.yaml"
    if settings.is_file():
        _copy_file(settings, folder / "settings.yaml")
    lenses = root / config.measurement.lenses_dir
    for lens in sorted(lenses.glob("*.json")) if lenses.is_dir() else ():
        _copy_file(lens, folder / "lenses" / lens.name)
    new = size = 0
    for inside in _files(outputs, config.yard.photos_dir) if outputs.is_dir() else ():  # after the database, so every photo it names is there
        if not _same(outputs / inside, to / FILES / inside):
            _copy_file(outputs / inside, to / FILES / inside)
            new, size = new + 1, size + (outputs / inside).stat().st_size
    (folder / NOTE).write_text(json.dumps({"made_at": datetime.now().astimezone().isoformat(timespec="seconds"), "database": config.database.use, "new_files": new, "new_bytes": size}, indent=2), encoding="utf-8")
    return folder


def newest(backups: Path, of: Optional[str] = None) -> Path:
    found = sorted(path.parent for path in backups.glob(f"*/{DATABASE}"))
    chosen = [path for path in found if of is None or path.name == of]
    if not chosen:
        raise ValueError(f"There is no backup {of + ' ' if of else ''}in {backups}.")
    return chosen[-1]


def check(folder: Path, photos_dir: str = "yard", closely: bool = False) -> dict[str, int]:
    """Read a backup through and count what it holds. Raises ValueError when something is damaged or missing."""
    database = folder / DATABASE
    try:
        with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as kept:
            verdict = kept.execute("PRAGMA integrity_check").fetchone()[0]
            if verdict != "ok":
                raise ValueError(f"The database in {folder} is damaged: {verdict}")
            count = {kind: kept.execute("SELECT COUNT(*) FROM records WHERE kind = ?", (kind,)).fetchone()[0] for kind in KINDS}
            count["people"] = sum(len(json.loads(body)["people"]) for (body,) in kept.execute("SELECT body FROM records WHERE kind = 'accounts'"))
            photos: list[tuple[str, str, int]] = []
            pictures: list[str] = []
            if kept.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'schema_version'").fetchone()[0]:
                photos = kept.execute("SELECT file, sha256, bytes FROM photos").fetchall()
                pictures = [file for (file,) in kept.execute("SELECT picture FROM fingerprints UNION SELECT picture FROM faces")]
                count["logs"] = kept.execute("SELECT COUNT(*) FROM logs").fetchone()[0]
    except sqlite3.Error as exc:
        raise ValueError(f"The database in {folder} cannot be read: {exc}") from exc
    place = folder.parent / FILES / photos_dir
    missing = [file for file, sha, size in photos if not _whole(place / file, sha, size, closely)] + [file for file in pictures if file and not (place / file).is_file()]
    if missing:
        raise ValueError(f"{len(missing)} photo(s) are missing from the backup or damaged, for example {missing[0]}.")
    return {**count, "photos": len(photos), "pictures": len(pictures)}


def _whole(path: Path, sha256: str, size: int, closely: bool) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    if not closely:
        return True
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest() == sha256


def restore(config: AppConfig, root: Path, folder: Path) -> list[str]:
    """Put a backup back. Returns what a person should know about it."""
    check(folder, config.yard.photos_dir)
    said = []
    store = open_records(config.database)
    try:
        if isinstance(store, SqliteRecords):
            if store.path.exists():
                aside = store.path.with_name(f"{store.path.name}.replaced-{datetime.now():%Y-%m-%d-%H%M%S}")
                os.replace(store.path, aside)
                said.append(f"The database that was there is now {aside}.")
            _copy_file(folder / DATABASE, store.path)
            os.chmod(store.path, 0o600)
        else:
            _copy_store(SqliteRecords(folder / DATABASE), store)
        YardDatabase(store).version()  # it opens
    finally:
        store.close()
    files, outputs = folder.parent / FILES, root / config.paths.outputs_dir
    back = kept = 0
    for inside in _files(files, config.yard.photos_dir) if files.is_dir() else ():
        if (outputs / inside).exists():
            kept += not _same(files / inside, outputs / inside)
        else:
            _copy_file(files / inside, outputs / inside)
            back += 1
    said.append(f"{back} file(s) were put back.")
    if kept:
        said.append(f"{kept} file(s) in {outputs} are different from the backup and were left as they are.")
    for lens in sorted((folder / "lenses").glob("*.json")):
        if not (root / config.measurement.lenses_dir / lens.name).exists():
            _copy_file(lens, root / config.measurement.lenses_dir / lens.name)
    settings = root / "config" / "settings.yaml"
    if (folder / "settings.yaml").is_file() and settings.is_file() and settings.read_bytes() != (folder / "settings.yaml").read_bytes():
        said.append(f"The settings of the backup are different. They were not changed; compare with {folder / 'settings.yaml'}.")
    return said


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "settings.yaml")
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("make", "check", "restore"):
        action = actions.add_parser(name)
        action.add_argument("folder", type=Path, help="where the backups are kept")
        if name != "make":
            action.add_argument("--of", help="the date of the backup, for example 2026-12-30-101500 (default: the newest)")
        if name == "check":
            action.add_argument("--closely", action="store_true", help="also read every photo and compare its checksum")
        if name == "restore":
            action.add_argument("--app-is-stopped", action="store_true", required=True, help="stop the app first; this says that you did")
    args = parser.parse_args(argv)
    config = load_settings(args.config)
    photos_dir = config.yard.photos_dir
    try:
        if args.action == "make":
            folder = make(config, PROJECT_ROOT, args.folder)
            note = json.loads((folder / NOTE).read_text(encoding="utf-8"))
            print(f"{folder}: {note['new_files']} new file(s), {note['new_bytes'] / 1e6:.1f} MB.")
        else:
            folder = newest(args.folder, args.of)
        if args.action == "restore":
            print(*restore(config, PROJECT_ROOT, folder), sep="\n")
        held = check(folder, photos_dir, getattr(args, "closely", False))
    except (ValueError, StorageError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"The backup {folder.name} is whole: {held['people']} account(s), {held['loads']} consignment(s), {held.get('logs', 0)} log(s), {held['photos']} yard photo(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
