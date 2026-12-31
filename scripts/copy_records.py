"""Copy everything from one database to another, for example before changing ``database.use``.

    python scripts/copy_records.py --from files --to sqlite      (the files of versions before the database)
    python scripts/copy_records.py --from sqlite --to postgres

This copies the loads, the accounts and the yard: logs, measurements, fingerprints, trucks and manifests.
Stop the server first, so nothing changes meanwhile. The source is only read. Nothing is copied when the
target already has a different record of the same name, or logs of its own. Photos, videos and their reports are
files and stay where they are; scripts/backup.py copies those too.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.accounts import AccountsData  # noqa: E402
from src.loads import Load  # noqa: E402
from src.schemas import load_settings  # noqa: E402
from src.storage import ACCOUNTS, KINDS, LOADS, RecordStore, StorageError, open_records  # noqa: E402
from src.yard.transfer import copy_yard  # noqa: E402

Records = dict[str, dict[str, str]]


def read_files(loads_dir: Path, accounts_file: Path) -> Records:
    """The records as they were kept before the database: a file for each load and one for the accounts."""
    loads = {path.stem: path.read_text(encoding="utf-8") for path in sorted(loads_dir.glob("*.json"))}
    accounts = {"all": accounts_file.read_text(encoding="utf-8")} if accounts_file.is_file() else {}
    return {LOADS: loads, ACCOUNTS: accounts}


def check(records: Records) -> None:
    """Raise ValueError for a record the app could not read."""
    for kind, model in ((LOADS, Load), (ACCOUNTS, AccountsData)):
        for key, body in records[kind].items():
            try:
                model.model_validate_json(body)
            except ValueError as exc:
                raise ValueError(f"{kind} record {key} is damaged, so nothing was copied: {exc}") from exc


def compare(records: Records, target: RecordStore) -> None:
    """Raise ValueError when ``target`` has another record of the same name."""
    check(records)
    for kind in KINDS:
        there = target.all(kind)
        differs = [key for key, body in records[kind].items() if there.get(key, body) != body]
        if differs:
            raise ValueError(f"The target already has other {kind} named {', '.join(differs[:5])}. Nothing was copied.")


def copy(records: Records, target: RecordStore) -> None:
    """Save every record in ``target``, kind by kind, and read each back."""
    compare(records, target)  # before anything is written
    for kind in KINDS:
        with target.change(kind):
            for key, body in records[kind].items():
                target.put(kind, key, body)
    for kind in KINDS:
        saved = target.all(kind)
        if any(saved.get(key) != body for key, body in records[kind].items()):
            raise ValueError(f"The {kind} in the target are not the same as in the source. Do not use the copy.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Copy everything to another database")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "settings.yaml")
    parser.add_argument("--from", dest="source", choices=("files", "sqlite", "postgres"), required=True)
    parser.add_argument("--to", dest="target", choices=("sqlite", "postgres"), required=True)
    parser.add_argument("--accounts-file", type=Path, default=PROJECT_ROOT / "data/private/accounts.json")
    args = parser.parse_args()
    if args.source == args.target:
        parser.error("--from and --to are the same.")
    settings = load_settings(args.config)
    opened: list[RecordStore] = []
    yard: dict[str, int] = {}
    try:
        if args.source == "files":
            records = read_files(PROJECT_ROOT / settings.paths.outputs_dir / "loads", args.accounts_file)
        else:
            opened.append(open_records(settings.database, args.source))
            records = {kind: opened[0].all(kind) for kind in KINDS}
        opened.append(open_records(settings.database, args.target))
        compare(records, opened[-1])
        if args.source != "files":  # those versions had no yard
            yard = copy_yard(*opened)
        copy(records, opened[-1])
    except (ValueError, StorageError) as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        for store in opened:
            store.close()
    people = sum(len(AccountsData.model_validate_json(body).people) for body in records[ACCOUNTS].values())
    print(f"Copied and checked {len(records[LOADS])} load(s) and {people} account(s) to {args.target}.")
    if yard:
        print(f"Also {yard['logs']} log(s), {yard['fingerprints']} fingerprint(s), {yard['sessions']} loading(s) and {yard['manifests']} manifest(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
