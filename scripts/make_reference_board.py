"""Make printable reference markers: ArUco squares of an exact size for the log ends.

Hold or clip one or more of these flat against the end faces of the stack (level with the log
ends, not in front of or behind them) before the photo is taken. The audit finds them and
takes the scale from them, so no one has to draw a measuring line.

Print each image at 100% size (no "fit to page"), on a rigid, matt board. Then measure the
black square with a ruler and put that figure in ``config/settings.yaml`` as
``rear_audit.reference_marker_cm``: what you measure is what the system trusts, whatever the
printer did. Several markers (different ids) spread across the stack let the system warn when
the board is tilted.

Example::

    python scripts/make_reference_board.py --marker-cm 20 --ids 0 1 2 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

A4_SHORT_SIDE_CM = 21.0
QUIET_ZONE_SHARE = 0.25  # white margin round the black square, as a share of its side; needed to detect it


def make_marker_sheet(marker_cm: float, marker_id: int, dictionary: str, dpi: int):
    """A white sheet with one marker in it, and the dpi to print at for the exact size.

    The marker is drawn with a whole number of pixels per cell so its edges are crisp, and the
    dpi is chosen so that printing at that dpi gives exactly ``marker_cm``.
    """
    import numpy as np

    from src.reference_board import marker_cells, marker_image

    cells = marker_cells(dictionary)
    side_px = cells * max(1, round(marker_cm / 2.54 * dpi / cells))
    margin = int(round(QUIET_ZONE_SHARE * side_px))
    sheet = np.full((side_px + 2 * margin, side_px + 2 * margin), 255, dtype=np.uint8)
    sheet[margin : margin + side_px, margin : margin + side_px] = marker_image(marker_id, side_px, dictionary)
    return sheet, side_px * 2.54 / marker_cm


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--marker-cm", type=float, required=True, help="Side of the black square, in cm")
    parser.add_argument("--ids", type=int, nargs="+", default=[0], help="Marker ids to make (default: 0)")
    parser.add_argument("--dictionary", default="DICT_4X4_50")
    parser.add_argument("--dpi", type=int, default=300, help="Resolution of the image (default: 300)")
    parser.add_argument("--out-dir", default="data/outputs/reference_board")
    args = parser.parse_args(argv)
    if not (0.0 < args.marker_cm <= 200.0):
        parser.error("--marker-cm must be between 0 and 200")

    from PIL import Image

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_cm = args.marker_cm * (1 + 2 * QUIET_ZONE_SHARE)
    for marker_id in args.ids:
        try:
            sheet, dpi = make_marker_sheet(args.marker_cm, marker_id, args.dictionary, args.dpi)
        except Exception as exc:  # an id outside the dictionary, or an unknown dictionary
            print(f"Cannot make marker {marker_id}: {exc}")
            return 1
        path = out_dir / f"marker_{marker_id}_{args.marker_cm:g}cm.png"
        Image.fromarray(sheet).save(path, dpi=(dpi, dpi))
        print(f"{path}  (print at {dpi:.1f} dpi / 100% size; sheet {sheet_cm:.1f} cm square)")
    if sheet_cm > A4_SHORT_SIDE_CM:
        print(f"\nNote: the sheet is {sheet_cm:.0f} cm wide, wider than A4. Use a large-format print or a sign shop.")
    print(
        f"\nAfter printing, measure the black square with a ruler and set rear_audit.reference_marker_cm to that "
        f"figure (the dictionary is {args.dictionary}; reference_marker_ids can limit which ids count)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
