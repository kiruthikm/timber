"""Score the rear audit against the hand-checked counts saved from the demo page.

Each record in ``data/outputs/corrections/`` holds the logs a person confirmed or added on a
rear photo. This runs the audit on that photo again and reports, per record:

* recall    - how many of the checked stack logs the audit finds again,
* extra     - stack marks the audit draws that the person did not keep (likely false marks),
* added     - how many of the logs the person had to add by hand are now found.

By default the AI model is not loaded (shape-finding only), which matches photos where the
model finds nothing and keeps memory use low. Use ``--with-model`` to run the full audit.

Example::

    python scripts/eval_rear_corrections.py
    python scripts/eval_rear_corrections.py --session 20261212_133121_d3f00f94
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MATCH_TOLERANCE = 0.4  # a mark matches a circle whose centre is within this share of its diameter


def score_marks(
    circles: Sequence[tuple[float, float, float]],
    marks: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare the audit's stack circles ``(x, y, diameter)`` with a person's checked stack marks.

    A mark is *found* when a circle's centre lies within ``MATCH_TOLERANCE`` of the mark's
    diameter. A circle that matches no mark is *extra*. Marks with source ``"added"`` are the
    logs the person had to add by hand because the audit missed them.
    """
    stack_marks = [m for m in marks if m.get("location") == "stack"]
    taken: set[int] = set()
    found = added_found = 0
    for mark in stack_marks:
        diameter = float(mark.get("diameter_px") or 0.0)
        best: Optional[tuple[float, int]] = None
        for index, (cx, cy, d) in enumerate(circles):
            if index in taken:
                continue
            gap = math.hypot(cx - float(mark["x"]), cy - float(mark["y"]))
            if gap < MATCH_TOLERANCE * max(diameter, d) and (best is None or gap < best[0]):
                best = (gap, index)
        if best is not None:
            taken.add(best[1])
            found += 1
            added_found += mark.get("source") == "added"
    return {
        "checked": len(stack_marks),
        "found": found,
        "added_by_hand": sum(1 for m in stack_marks if m.get("source") == "added"),
        "added_now_found": added_found,
        "extra": len(circles) - len(taken),
    }


def find_photo(session: str, raw_dir: Path, snapshots_dir: Path) -> Optional[Path]:
    """The photo a record was checked on.

    The original upload is preferred when it is still in ``raw_dir`` (session ids end in an
    8-character hex suffix after the file stem), because that is what the page analyses. The
    page also keeps a re-encoded JPEG copy, and the same photo can give a slightly different
    set of logs after re-encoding, so the copy is only the fallback.
    """
    stem = re.sub(r"_[0-9a-f]{8}$", "", session)
    for suffix in (".jpg", ".jpeg", ".png"):
        original = raw_dir / f"{stem}{suffix}"
        if original.is_file():
            return original
    copy = snapshots_dir / f"{session}_source.jpg"
    return copy if copy.is_file() else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--corrections-dir", default=None, help="Default: <paths.outputs_dir>/corrections")
    parser.add_argument("--session", action="append", help="Only this session id (repeatable)")
    parser.add_argument("--with-model", action="store_true", help="Load the AI model too (needs several GB of RAM)")
    args = parser.parse_args(argv)

    import cv2  # noqa: F401  (imported here so --help works without the heavy imports)

    from src.detector import DetectionOutput
    from src.rear_audit import RearAuditPipeline, load_image_bgr
    from src.schemas import load_settings

    cfg = load_settings(PROJECT_ROOT / args.config)
    outputs = PROJECT_ROOT / cfg.paths.outputs_dir
    corrections = Path(args.corrections_dir) if args.corrections_dir else outputs / "corrections"
    records = sorted(corrections.glob("*.json"))
    if args.session:
        records = [p for p in records if p.stem in set(args.session)]
    if not records:
        print(f"No correction records found in {corrections}.")
        return 1

    class _NoModel:
        def segment_rear_logs(self, image_bgr, conf=None):
            height, width = image_bgr.shape[:2]
            return DetectionOutput.empty(height, width)

    pipeline = RearAuditPipeline(cfg, detector=None if args.with_model else _NoModel())  # type: ignore[arg-type]

    totals = {"checked": 0, "found": 0, "added_by_hand": 0, "added_now_found": 0, "extra": 0}
    print(f"{'session':36s} {'checked':>7s} {'found':>6s} {'by hand':>8s} {'now found':>10s} {'extra':>6s}")
    for record_path in records:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        session = record["session_id"]
        photo = find_photo(session, PROJECT_ROOT / cfg.paths.raw_dir, outputs / "snapshots")
        if photo is None:
            print(f"{session:36s} (no saved photo, skipped)")
            continue
        candidates, *_ = pipeline._detect_ordered_candidates(load_image_bgr(photo))
        circles = [(c.center_xy[0], c.center_xy[1], c.diameter_px) for c in candidates]
        score = score_marks(circles, record["marks"])
        for key in totals:
            totals[key] += score[key]
        print(
            f"{session:36s} {score['checked']:7d} {score['found']:6d} {score['added_by_hand']:8d} "
            f"{score['added_now_found']:10d} {score['extra']:6d}"
        )

    recall = totals["found"] / totals["checked"] if totals["checked"] else 0.0
    print(
        f"\nTOTAL: {totals['found']}/{totals['checked']} checked logs found ({recall:.1%}), "
        f"{totals['added_now_found']}/{totals['added_by_hand']} hand-added logs found, "
        f"{totals['extra']} extra marks"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
