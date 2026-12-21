"""Tests for src.export_xlsx: the Excel tally sheet with girths rounded to the whole cm."""

from __future__ import annotations

import io
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import date
from pathlib import Path

import pytest

from src.export_xlsx import (
    CFT_PER_CBM,
    ESTIMATED_NOTE,
    ICBM_DIVISOR,
    JAS_DIVISOR,
    SheetLog,
    build_log_sheet,
    round_girth_cm,
    sheet_filename,
)

_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS = {"m": _MAIN}


def _read(content: bytes) -> tuple[str, dict[str, tuple[object, str | None]]]:
    """The sheet's name, and ref -> (value, formula) of each cell, read straight from the XML."""
    with zipfile.ZipFile(io.BytesIO(content)) as book:
        names = [s.get("name") for s in ET.fromstring(book.read("xl/workbook.xml")).iter(f"{{{_MAIN}}}sheet")]
        shared: list[str] = []
        if "xl/sharedStrings.xml" in book.namelist():
            root = ET.fromstring(book.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter(f"{{{_MAIN}}}t")) for si in root.findall("m:si", _NS)]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    assert len(names) == 1
    cells: dict[str, tuple[object, str | None]] = {}
    for cell in sheet.iter(f"{{{_MAIN}}}c"):
        v, f = cell.find("m:v", _NS), cell.find("m:f", _NS)
        value: object = None
        if v is not None:
            value = shared[int(v.text)] if cell.get("t") == "s" else float(v.text)
        cells[cell.get("r")] = (value, f.text if f is not None else None)
    return names[0], cells


def _icbm(girth: int, length: float) -> float:
    return girth * girth * length / 160000


def test_girth_is_pi_times_the_diameter_rounded_to_the_whole_centimetre() -> None:
    assert round_girth_cm(27.4) == 86  # 86.08
    assert round_girth_cm(31.9) == 100  # 100.22
    assert round_girth_cm(86.4 / math.pi) == 86
    assert round_girth_cm(86.6 / math.pi) == 87


def test_a_girth_of_exactly_half_a_centimetre_rounds_up_not_to_even() -> None:
    # Python's round() would give 86 and 100 here; a tape reading (and Excel's ROUND) goes up.
    assert round_girth_cm(86.5 / math.pi) == 87
    assert round_girth_cm(100.5 / math.pi) == 101


@pytest.mark.parametrize("bad", [0.0, -3.0, float("nan"), float("inf")])
def test_a_diameter_that_is_not_a_size_is_refused(bad: float) -> None:
    with pytest.raises(ValueError):
        round_girth_cm(bad)


def test_sheet_has_the_layout_of_the_tally_sheet_and_uses_the_rounded_girth() -> None:
    diameters = [27.4, 31.9, 20.8]
    sheet = build_log_sheet(
        [SheetLog(d) for d in diameters], 3.8, vehicle="TN 69 BU 8041", party="Green Lam", date_text="18.12.2026"
    )
    name, cells = _read(sheet.content)

    assert name == "8041"
    assert sheet.filename == "8041. 18.12.2026.xlsx"
    assert cells["A1"][0] == "Green Lam"
    assert cells["D1"][0] == "TN69BU8041"
    assert cells["F1"][0] == "18.12.2026"
    assert [cells[f"{c}2"][0] for c in "ABCDEFG"] == ["SR NO", "LOG NO", "LEN", "GIRTH", "ICBM", "JAS CBM", "CFT"]
    assert "H2" not in cells  # no NOTE column when every size is measured

    assert sheet.girths_cm == [86, 100, 65]
    for number, girth in enumerate(sheet.girths_cm, start=1):
        row = number + 2
        assert cells[f"A{row}"][0] == number and cells[f"B{row}"][0] == number
        assert cells[f"C{row}"][0] == 3.8
        assert cells[f"D{row}"][0] == girth and float(girth).is_integer()
        # The same formulas as the hand-made sheet, with their results stored beside them.
        assert cells[f"E{row}"][1] == f"D{row}*D{row}*C{row}/160000"
        assert cells[f"F{row}"][1] == f"E{row}/0.7854"
        assert cells[f"G{row}"][1] == f"E{row}*35.315"
        assert cells[f"E{row}"][0] == pytest.approx(_icbm(girth, 3.8))
        assert cells[f"F{row}"][0] == pytest.approx(_icbm(girth, 3.8) / 0.7854)
        assert cells[f"G{row}"][0] == pytest.approx(_icbm(girth, 3.8) * 35.315)

    # Volumes come from the rounded girth, not from the diameter the girth was rounded from.
    unrounded = (math.pi * 27.4) ** 2 * 3.8 / 160000
    assert cells["E3"][0] != pytest.approx(unrounded, rel=1e-6)

    assert cells["E6"][1] == "SUM(E3:E5)" and cells["F6"][1] == "SUM(F3:F5)" and cells["G6"][1] == "SUM(G3:G5)"
    expected_cft = sum(_icbm(g, 3.8) * 35.315 for g in sheet.girths_cm)
    assert cells["G6"][0] == pytest.approx(expected_cft)
    assert sheet.total_cft == pytest.approx(expected_cft)
    assert cells["E6"][0] == pytest.approx(sheet.total_icbm)
    assert cells["F6"][0] == pytest.approx(sheet.total_jas_cbm)


def test_a_log_with_an_estimated_size_is_marked_in_a_note_column() -> None:
    logs = [SheetLog(27.4), SheetLog(25.0, estimated=True), SheetLog(31.9)]
    _, cells = _read(build_log_sheet(logs, 3.8).content)

    assert cells["H2"][0] == "NOTE"
    assert cells["H4"][0] == ESTIMATED_NOTE
    assert cells.get("H3", (None,))[0] in (None, "") and cells.get("H5", (None,))[0] in (None, "")


def test_without_a_correction_factor_the_sheet_has_no_factor_cell() -> None:
    _, cells = _read(build_log_sheet([SheetLog(27.4)], 3.8).content)

    assert "J1" not in cells and "*$J$1" not in (cells["E3"][1] or "")


def test_a_correction_factor_is_written_in_a_cell_and_multiplies_every_volume() -> None:
    sheet = build_log_sheet([SheetLog(27.4), SheetLog(31.9)], 3.8, factor=1.1)
    _, cells = _read(sheet.content)

    assert cells["I1"][0] == "FACTOR" and cells["J1"][0] == 1.1
    assert cells["E3"][1] == "D3*D3*C3/160000*$J$1"
    assert cells["E3"][0] == pytest.approx(_icbm(86, 3.8) * 1.1)
    plain = sum(_icbm(g, 3.8) for g in sheet.girths_cm) * 35.315
    assert sheet.total_cft == pytest.approx(plain * 1.1)
    assert cells["G5"][0] == pytest.approx(plain * 1.1)


def test_file_name_is_the_last_digits_of_the_truck_and_the_date() -> None:
    assert sheet_filename("TN69BU8041", "18.12.2026") == "8041. 18.12.2026.xlsx"
    assert sheet_filename("tn 69 bu 8041", "18.12.2026") == "8041. 18.12.2026.xlsx"
    assert sheet_filename("TN69BU", "18.12.2026") == "TN69BU. 18.12.2026.xlsx"
    assert sheet_filename("", "18.12.2026") == "Logs. 18.12.2026.xlsx"
    today = date.today().strftime("%d.%m.%Y")
    assert sheet_filename("TN69BU8041", "") == f"8041. {today}.xlsx"


def test_file_name_cannot_carry_a_path_or_characters_windows_refuses() -> None:
    name = sheet_filename('../..\\evil:*?"<>|', '18/12\\2026 "x"')
    assert name.endswith(".xlsx")
    assert not set('/\\:*?"<>|') & set(name)


def test_text_typed_by_the_user_is_stored_as_text_never_as_a_formula() -> None:
    sheet = build_log_sheet([SheetLog(27.4)], 3.8, party="=HYPERLINK(\"http://x\")", date_text="@SUM(1)")
    _, cells = _read(sheet.content)

    assert cells["A1"] == ('=HYPERLINK("http://x")', None)
    assert cells["F1"] == ("@SUM(1)", None)


def test_control_characters_in_the_header_do_not_corrupt_the_file() -> None:
    sheet = build_log_sheet([SheetLog(27.4)], 3.8, party="Green\x00Lam\x1f", vehicle="TN69\x08BU8041")
    _, cells = _read(sheet.content)

    assert cells["A1"][0] == "Green Lam"
    assert cells["D1"][0] == "TN69BU8041"


@pytest.mark.parametrize(
    "kwargs",
    [{"logs": []}, {"length_m": 0.0}, {"length_m": float("nan")}, {"factor": 0.0}, {"factor": float("inf")}],
)
def test_a_sheet_with_nothing_to_work_from_is_refused(kwargs: dict) -> None:
    arguments = {"logs": [SheetLog(27.4)], "length_m": 3.8, "factor": 1.0, **kwargs}
    with pytest.raises(ValueError):
        build_log_sheet(arguments["logs"], arguments["length_m"], factor=arguments["factor"])


def test_a_whole_truck_fits_on_one_sheet_in_order() -> None:
    diameters = [20.0 + (i % 13) for i in range(206)]  # as many logs as the 8041 sheet has
    sheet = build_log_sheet([SheetLog(d) for d in diameters], 3.8)
    _, cells = _read(sheet.content)

    assert cells["B208"][0] == 206 and cells["D208"][0] == round_girth_cm(diameters[-1])
    assert cells["G209"][1] == "SUM(G3:G208)"
    assert cells["G209"][0] == pytest.approx(sheet.total_cft)


def test_the_table_on_the_page_uses_the_same_figures_as_the_sheet() -> None:
    """The page shows the sheet as it will download, so its copy of the arithmetic must not drift."""
    page = (Path(__file__).resolve().parent.parent / "src" / "static" / "index.html").read_text(encoding="utf-8")

    def constant(name: str) -> float:
        found = re.search(rf"const {name} = ([0-9.]+);", page)
        assert found, f"the page has no {name}"
        return float(found.group(1))

    assert constant("SHEET_ICBM_DIVISOR") == ICBM_DIVISOR
    assert constant("SHEET_JAS_DIVISOR") == JAS_DIVISOR
    assert constant("SHEET_CFT_PER_CBM") == CFT_PER_CBM
    assert f'SHEET_ESTIMATED_NOTE = "{ESTIMATED_NOTE}"' in page
    # The girth is rounded the way round_girth_cm does it, and the headings are the sheet's own.
    assert "Math.floor(Math.PI * item.cm + 0.5)" in page
    assert '["SR NO", "LOG NO", "LEN", "GIRTH", "ICBM", "JAS CBM", "CFT"]' in page
