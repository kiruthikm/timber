"""Add an account or set a new password from the command line, for example when the office password is lost.

    python scripts/accounts.py list
    python scripts/accounts.py add "Asha" --role office
    python scripts/accounts.py password "Asha"

The password is asked for and is not shown. The server does not have to be stopped.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.accounts import AccountError, Accounts  # noqa: E402
from src.schemas import load_settings  # noqa: E402
from src.storage import open_records  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Accounts of the timber app")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "settings.yaml")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    add = actions.add_parser("add")
    add.add_argument("name")
    add.add_argument("--role", choices=("office", "yard"), default="yard")
    actions.add_parser("password").add_argument("name")
    args = parser.parse_args()

    settings = load_settings(args.config)
    accounts = Accounts(open_records(settings.database), settings.login.days)
    if args.action == "list":
        for person in accounts.people():
            print(f"{person.name} ({person.role})")
        return 0
    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Again: "):
        print("The two passwords differ.", file=sys.stderr)
        return 1
    try:
        if args.action == "add":
            accounts.add(args.name, password, args.role)
        else:
            accounts.set_password(args.name, password)
    except AccountError as exc:
        print(exc, file=sys.stderr)
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
