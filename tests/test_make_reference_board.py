"""Verification tests for scripts/make_reference_board.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.reference_board import detect_markers, find_board_scale

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_reference_board", PROJECT_ROOT / "scripts" / "make_reference_board.py")
mrb = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(mrb)


def test_the_sheet_prints_at_the_exact_size_and_is_found_by_the_detector() -> None:
    sheet, dpi = mrb.make_marker_sheet(20.0, 7, "DICT_4X4_50", 150)

    photo = np.full((sheet.shape[0] + 200, sheet.shape[1] + 200, 3), 120, dtype=np.uint8)
    photo[100:-100, 100:-100] = sheet[:, :, None]
    markers = detect_markers(photo)
    assert [m.marker_id for m in markers] == [7]
    # Printed at that dpi, the black square the detector measures is 20 cm.
    assert markers[0].side_px / dpi * 2.54 == pytest.approx(20.0, rel=0.003)
    board = find_board_scale(photo, 20.0)
    assert board is not None and board.cm_per_px == pytest.approx(2.54 / dpi, rel=0.003)


def test_main_writes_one_png_per_id_with_the_dpi_stored(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = mrb.main(["--marker-cm", "12", "--ids", "0", "1", "--out-dir", str(tmp_path)])
    out = capsys.readouterr().out

    assert code == 0
    files = sorted(tmp_path.glob("marker_*_12cm.png"))
    assert [f.name for f in files] == ["marker_0_12cm.png", "marker_1_12cm.png"]
    with Image.open(files[0]) as img:
        assert img.info["dpi"][0] == pytest.approx(300, rel=0.01)
        assert img.size[0] == img.size[1]
    assert "reference_marker_cm" in out and "wider than A4" not in out


def test_a_big_marker_warns_that_it_needs_a_large_print_and_a_bad_id_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert mrb.main(["--marker-cm", "40", "--dpi", "50", "--out-dir", str(tmp_path)]) == 0
    assert "wider than A4" in capsys.readouterr().out
    assert mrb.main(["--marker-cm", "15", "--ids", "999", "--out-dir", str(tmp_path)]) == 1
    assert "Cannot make marker 999" in capsys.readouterr().out
