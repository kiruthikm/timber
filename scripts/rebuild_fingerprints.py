"""Make every fingerprint again from the pictures kept with it.

    python scripts/rebuild_fingerprints.py

Needed only after the way fingerprints are made was changed without giving it a new name (``EXTRACTOR`` in
``src/yard/timberid.py``). With a new name the app does this by itself when it starts. Restart the app afterwards.
"""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas import load_settings  # noqa: E402
from src.storage import StorageError, open_records  # noqa: E402
from src.yard.app import Yard  # noqa: E402


def main() -> int:
    config = load_settings(PROJECT_ROOT / "config" / "settings.yaml")
    try:
        store = open_records(config.database)
        try:
            done = Yard(config, store, lambda: None, PROJECT_ROOT).inventory.rebuild()
        finally:
            store.close()
    except (ValueError, StorageError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Made {done} fingerprint(s) again. Restart the app now.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
