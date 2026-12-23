"""Tests for src.tally_compare: reading the team's tally sheet and comparing a photo's logs with it."""

from __future__ import annotations

import io
import math
import zipfile
from xml.sax.saxutils import escape

import pytest
import xlsxwriter

import src.tally_compare as tally_compare
from src.export_xlsx import SheetLog, build_log_sheet
from src.tally_compare import (
    TallyError,
    TallySheet,
    compare_to_tally,
    girth_cft,
    parse_tally,
)

# The sheet of the truck in the hazy rear photo (CREST, logs 140-193) and the sizes the audit measured on
# that photo (pixels). Real numbers, kept here so the comparison is pinned to a case checked by hand.
CREST_GIRTHS = [
    88, 98, 95, 80, 78, 96, 75, 92, 71, 86, 89, 92, 79, 97, 99, 98, 99, 78, 86, 79, 101, 98, 99, 100, 93, 100,
    94, 102, 80, 96, 85, 91, 95, 71, 86, 82, 71, 69, 76, 83, 106, 90, 92, 79, 92, 99, 103, 109, 80, 89, 91, 82,
    95, 70,
]
HAZY_AUDIT_PX = [
    84.05, 68.33, 67.87, 81.75, 77.55, 73.8, 70.62, 71.77, 74.73, 78.32, 87.2, 70.43, 70.76, 79.9, 48.22, 65.06,
    93.0, 85.41, 85.44, 61.29, 71.91, 76.44, 81.47, 60.19, 66.86, 52.71, 80.44, 78.18, 87.35, 75.51, 74.94,
    70.65, 66.21, 91.1, 89.52, 70.71, 64.79, 72.74, 72.2, 68.61, 80.89, 71.18, 55.81, 83.36, 78.77, 65.53,
    68.67, 76.89, 63.96, 57.35, 72.67, 56.99, 60.21, 60.75,
]


# --- building workbooks the way different tools write them ---------------------------------------


def _column_letter(index: int) -> str:
    return chr(ord("A") + index)


def _sheet_xml(rows: list[list[object]], first_column: int = 0) -> str:
    """The XML of one worksheet like the CREST sheet's: text as inline strings, formulas stored without results.

    A cell is a number, a string, ``("f", "formula")`` or None.
    """
    body = []
    for number, row in enumerate(rows, start=1):
        cells = []
        for offset, value in enumerate(row):
            if value is None:
                continue
            ref = f"{_column_letter(first_column + offset)}{number}"
            if isinstance(value, tuple):
                cells.append(f'<c r="{ref}"><f>{escape(value[1])}</f></c>')
            elif isinstance(value, str):
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(value)}</t></is></c>')
            else:
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
        body.append(f'<row r="{number}">{"".join(cells)}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(body)}</sheetData></worksheet>'
    )


def _inline_workbook(rows: list[list[object]]) -> bytes:
    return _zip({"xl/worksheets/sheet1.xml": _sheet_xml(rows)})


def _zip(parts: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as book:
        book.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        for name, text in parts.items():
            book.writestr(name, text)
    return buffer.getvalue()


def _tally_rows(girths: list[int], length: float = 3.8, *, start: int = 140) -> list[list[object]]:
    rows: list[list[object]] = [["PARTY \u2014 LAST LOGS", None, None, None, "22.12.2026"], ["SR NO", "LOG NO", "LEN", "GIRTH", "ICBM", "CFT"]]
    for index, girth in enumerate(girths):
        row = len(rows) + 1
        rows.append([start + index, start + index, length, girth, ("f", f"D{row}*D{row}*C{row}/160000"), ("f", f"E{row}*35.315")])
    rows.append(["TOTAL (%d Logs)" % len(girths), None, None, None, ("f", "SUM(E3:E9)"), ("f", "SUM(F3:F9)")])
    return rows


def _crest() -> TallySheet:
    return parse_tally(_inline_workbook(_tally_rows(CREST_GIRTHS)), "crest.xlsx")


# --- reading ----------------------------------------------------------------------------------


def test_a_sheet_with_inline_text_and_no_stored_results_is_read() -> None:
    sheet = _crest()
    assert sheet.count == 54 and sheet.girths_cm == [float(g) for g in CREST_GIRTHS]
    assert {log.length_m for log in sheet.logs} == {3.8}
    assert sheet.logs[0].number == "140" and sheet.logs[-1].number == "193"
    assert sheet.heading == ["PARTY \u2014 LAST LOGS", "22.12.2026"]
    assert sheet.stated_cft is None  # the file stores no results, so there is nothing to cross-check
    assert sheet.total_cft == pytest.approx(363.07, abs=0.01)  # the total worked out by the sheet's own formulas
    assert sheet.warnings == []


def test_a_sheet_this_app_wrote_reads_back_with_its_own_total_to_cross_check() -> None:
    diameters = [24.0, 28.5, 31.2, 26.4]
    built = build_log_sheet([SheetLog(d) for d in diameters], 3.8, vehicle="TN69BU8041", party="GREEN LAM", date_text="18.12.2026")
    sheet = parse_tally(built.content, built.filename)
    assert sheet.girths_cm == [float(g) for g in built.girths_cm]
    assert sheet.stated_cft == pytest.approx(built.total_cft, abs=0.005)
    assert sheet.total_cft == pytest.approx(built.total_cft, abs=0.005)
    assert "GREEN LAM" in sheet.heading and "TN69BU8041" in sheet.heading
    assert sheet.warnings == []


def test_a_table_that_starts_in_another_column_and_uses_shared_strings_is_read() -> None:
    buffer = io.BytesIO()
    book = xlsxwriter.Workbook(buffer, {"in_memory": True})
    sheet = book.add_worksheet("8041")
    sheet.write_string(0, 6, "GREEN LAM")
    sheet.write_string(0, 9, "TN69BU8041")
    for column, name in enumerate(["SR NO", "LOG NO", "LEN", "GIRTH", "ICBM", "JAS CBM", "CFT"], start=6):
        sheet.write_string(1, column, name)
    for row, girth in enumerate([86, 86, 77], start=2):
        for column, value in enumerate([row - 1, row - 1, 3.8, girth], start=6):
            sheet.write_number(row, column, value)
        sheet.write_formula(row, 12, f"=J{row + 1}*J{row + 1}*I{row + 1}/160000*35.315", None, girth * girth * 3.8 / 160000 * 35.315)
    sheet.write_formula(5, 12, "=SUM(M3:M5)", None, sum(g * g * 3.8 / 160000 * 35.315 for g in (86, 86, 77)))  # an unlabelled total row
    book.close()
    result = parse_tally(buffer.getvalue(), "8041. 18.12.2026.xlsx")
    assert result.girths_cm == [86.0, 86.0, 77.0]
    assert result.heading == ["GREEN LAM", "TN69BU8041"]
    assert result.stated_cft == pytest.approx(result.total_cft)


def test_the_first_worksheet_with_a_girth_heading_is_the_one_read() -> None:
    notes_sheet = _sheet_xml([["NOTES"], ["nothing to see here"]])  # a sheet with no heading, then the real one
    tally_sheet = _sheet_xml(_tally_rows([90, 92]))
    two = _zip({"xl/worksheets/sheet1.xml": notes_sheet, "xl/worksheets/sheet2.xml": tally_sheet})
    assert parse_tally(two, "x.xlsx").girths_cm == [90.0, 92.0]


def test_a_csv_with_semicolons_and_comma_decimals_is_read() -> None:
    text = "SR NO;LOG NO;LEN;GIRTH\n1;1;3,8;88\n2;2;3,8;95\n"
    sheet = parse_tally(text.encode("utf-8"), "tally.csv")
    assert sheet.girths_cm == [88.0, 95.0] and sheet.mean_length_m == pytest.approx(3.8)


def test_numbers_typed_as_text_are_accepted() -> None:
    rows = [["SR NO", "LOG NO", "LEN", "GIRTH"], ["1", "1", "3.8", "88"], ["2", "2", "3.8", " 95 "]]
    assert parse_tally(_inline_workbook(rows), "x.xlsx").girths_cm == [88.0, 95.0]


def test_rows_that_are_not_logs_are_skipped_with_a_warning_and_the_rest_is_read() -> None:
    rows = [
        ["SR NO", "LOG NO", "LEN", "GIRTH"],
        [1, 1, 3.8, 88],
        [2, 2, 3.8, "approx"],  # text where a girth should be
        [3, 3, 3.8, 910],  # a typing slip
        [4, 4, "?", 95],  # no usable length
        [5, 5, 3.8, None],  # a log with no girth
        [6, 6, 3.8, 90],
        [None, None, None, None],
        ["TOTAL", None, None, None],
        [7, 7, 3.8, 99],  # after the total row: not read
    ]
    sheet = parse_tally(_inline_workbook(rows), "x.xlsx")
    assert sheet.girths_cm == [88.0, 90.0]
    text = " ".join(sheet.warnings)
    for fragment in ("Row 3", "Row 4", "Row 5", "Row 6"):
        assert fragment in text
    assert len(sheet.warnings) == 4


def test_a_missing_length_column_uses_the_default_length_only_when_one_is_given() -> None:
    content = _inline_workbook([["LOG NO", "GIRTH"], [1, 88], [2, 95]])
    with pytest.raises(TallyError, match="No logs"):
        parse_tally(content, "x.xlsx")
    assert parse_tally(content, "x.xlsx", default_length_m=3.8).count == 2


def test_log_numbers_that_repeat_are_all_counted_and_reported() -> None:
    rows = [["LOG NO", "LEN", "GIRTH"], [27, 3.8, 88], [27, 3.8, 90], [28, 3.8, 91]]
    sheet = parse_tally(_inline_workbook(rows), "x.xlsx")
    assert sheet.count == 3
    assert any("27" in w and "more than one row" in w for w in sheet.warnings)


def test_a_total_that_the_logs_do_not_add_up_to_is_reported() -> None:
    rows = [["LOG NO", "LEN", "GIRTH", "CFT"], [1, 3.8, 90, 9.0], [2, 3.8, 90, 9.0], [None, None, None, 50.0]]
    sheet = parse_tally(_inline_workbook(rows), "x.xlsx")
    assert sheet.stated_cft == 50.0
    assert any("own CFT total is 50.00" in w for w in sheet.warnings)


@pytest.mark.parametrize(
    ("content", "name", "message"),
    [
        (b"", "x.xlsx", "empty"),
        (b"just some text with no table", "notes.txt", "GIRTH"),
        (b"\xd0\xcf\x11\xe0" + b"\x00" * 64, "old.xls", r"\.xls"),
        (b"PK\x03\x04 not really a zip", "x.xlsx", "not an Excel"),
        (_zip({"xl/other.xml": "<a/>"}), "x.xlsx", "no worksheet"),
        (_inline_workbook([["SR NO", "LEN"], [1, 3.8]]), "x.xlsx", "GIRTH"),
        (_inline_workbook([["LOG NO", "LEN", "GIRTH"], [1, 3.8, "abc"]]), "x.xlsx", "No logs"),
    ],
)
def test_a_file_that_is_not_a_tally_sheet_is_refused_in_plain_words(content: bytes, name: str, message: str) -> None:
    with pytest.raises(TallyError, match=message):
        parse_tally(content, name)


def test_a_workbook_with_a_doctype_is_refused_unread() -> None:
    evil = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"/>'
    with pytest.raises(TallyError, match="markup"):
        parse_tally(_zip({"xl/worksheets/sheet1.xml": evil}), "x.xlsx")


def test_oversized_input_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tally_compare, "MAX_FILE_BYTES", 100)
    with pytest.raises(TallyError, match="too large"):
        parse_tally(b"x" * 101, "x.csv")
    monkeypatch.setattr(tally_compare, "MAX_FILE_BYTES", 5 * 1024 * 1024)
    monkeypatch.setattr(tally_compare, "MAX_PART_BYTES", 50)
    with pytest.raises(TallyError, match="far too large"):
        parse_tally(_inline_workbook(_tally_rows([90, 91])), "x.xlsx")
    monkeypatch.setattr(tally_compare, "MAX_PART_BYTES", 20 * 1024 * 1024)
    monkeypatch.setattr(tally_compare, "MAX_ROWS", 5)
    with pytest.raises(TallyError, match="more than 5 rows"):
        parse_tally(_inline_workbook(_tally_rows(list(range(60, 160)))), "x.xlsx")


def test_the_cft_of_a_log_is_the_sheets_own_formula() -> None:
    assert girth_cft(88, 3.8) == pytest.approx(88 * 88 * 3.8 / 160000 * 35.315)


# --- comparing ---------------------------------------------------------------------------------


def _sizes_from(girths: list[float], cm_per_px: float) -> list[float]:
    return [g / math.pi / cm_per_px for g in girths]


def test_the_real_hazy_photo_against_its_sheet_is_pinned_to_the_numbers_checked_by_hand() -> None:
    result = compare_to_tally(HAZY_AUDIT_PX, _crest(), cm_per_px=245 / 632, cm_per_px_range=(245 / 637, 245 / 624))
    assert (result.photo_count, result.tally_count, result.count_difference) == (54, 54, 0)
    assert result.tally_median_diameter_cm == pytest.approx(28.97, abs=0.01)
    assert result.tally_spread_pct == pytest.approx(11.34, abs=0.02)
    assert result.photo_spread_pct == pytest.approx(13.66, abs=0.02)
    assert result.noise_pct == pytest.approx(7.6, abs=0.1)
    assert result.spread_volume_effect_pct == pytest.approx(6.9, abs=0.1)
    assert result.rank_mean_abs_diff_pct == pytest.approx(3.6, abs=0.05)
    assert (result.rank_low_pct, result.rank_high_pct) == pytest.approx((-11.7, 9.8), abs=0.1)
    scale = result.scale
    assert scale is not None
    assert scale["photo_median_cm"] == pytest.approx(27.93, abs=0.01)
    assert scale["photo_cft"] == pytest.approx(360.87, abs=0.05) and scale["tally_cft"] == pytest.approx(363.07, abs=0.01)
    assert scale["cft_difference_pct"] == pytest.approx(-0.6, abs=0.05)
    assert scale["cft_difference_range_pct"] == pytest.approx([-2.25, 1.96], abs=0.05)
    assert result.implied["cm_per_px_matching_medians"] == pytest.approx(0.402, abs=0.001)
    assert result.implied["cm_per_px_matching_cft"] == pytest.approx(0.3888, abs=0.0005)
    # The two THIN logs the audit flags are not backed: the sheet's smallest log is 0.76 of its median.
    assert result.thin["photo_below_limit"] == 2 and result.thin["tally_below_limit"] == 0
    assert result.thin["backed_by_sheet"] is False


def test_the_notes_say_when_two_errors_cancel_in_the_volume() -> None:
    notes = " ".join(compare_to_tally(HAZY_AUDIT_PX, _crest(), cm_per_px=245 / 632).notes)
    assert "matches the sheet (54)" in notes
    assert "offset each other" in notes and "does not show that the sizes are right" in notes
    assert "not backed by the sheet" in notes


def test_photo_sizes_that_follow_the_sheet_agree_with_it_everywhere() -> None:
    sheet = _crest()
    scale = 0.39
    result = compare_to_tally(_sizes_from(sheet.girths_cm, scale), sheet, cm_per_px=scale)
    assert result.count_difference == 0
    assert result.rank_mean_abs_diff_pct < 0.01
    assert result.noise_pct is None  # no wider than the tape's own spread
    assert result.scale is not None and abs(result.scale["cft_difference_pct"]) < 1.0
    assert abs(result.scale["median_difference_pct"]) < 0.5
    assert result.thin["backed_by_sheet"] is None  # nothing is flagged, so there is nothing to back
    assert "offset each other" not in " ".join(result.notes)


def test_without_a_scale_only_the_count_and_the_shape_are_compared() -> None:
    result = compare_to_tally(HAZY_AUDIT_PX, _crest())
    assert result.scale is None
    assert result.implied["cm_per_px_matching_cft"] > 0
    assert "No scale was given" in " ".join(result.notes)


def test_a_different_count_is_reported_and_the_sizes_are_still_compared_by_position() -> None:
    sheet = _crest()
    sizes = _sizes_from(sheet.girths_cm, 0.4)[:50]  # four logs missing from the photo
    result = compare_to_tally(sizes, sheet)
    assert (result.photo_count, result.count_difference) == (50, -4)
    assert "4 below the sheet (54)" in " ".join(result.notes)
    assert result.rank_mean_abs_diff_pct < 8  # a few missing logs shift the sorted curve a little, not much


def test_the_cft_difference_range_runs_from_the_low_scale_to_the_high_scale() -> None:
    sheet = _crest()
    result = compare_to_tally(_sizes_from(sheet.girths_cm, 0.39), sheet, cm_per_px=0.39, cm_per_px_range=(0.40, 0.38))
    low, high = result.scale["cft_difference_range_pct"]
    assert low < result.scale["cft_difference_pct"] < high
    assert high - low == pytest.approx(10.0, abs=1.5)  # a 5% span of scale is about 10% of volume


def test_the_correction_factor_multiplies_the_photo_volume_and_is_mentioned() -> None:
    sheet = _crest()
    sizes = _sizes_from(sheet.girths_cm, 0.39)
    plain = compare_to_tally(sizes, sheet, cm_per_px=0.39)
    scaled = compare_to_tally(sizes, sheet, cm_per_px=0.39, factor=1.1)
    assert scaled.scale["photo_cft"] == pytest.approx(plain.scale["photo_cft"] * 1.1, rel=1e-3)
    assert "correction factor 1.1" in " ".join(scaled.notes)


def test_a_log_length_other_than_the_sheets_is_used_when_given() -> None:
    sheet = _crest()
    sizes = _sizes_from(sheet.girths_cm, 0.39)
    longer = compare_to_tally(sizes, sheet, cm_per_px=0.39, length_m=3.8 * 1.5)
    assert longer.length_m == pytest.approx(5.7)
    assert longer.scale["photo_cft"] == pytest.approx(compare_to_tally(sizes, sheet, cm_per_px=0.39).scale["photo_cft"] * 1.5, rel=1e-3)


def test_thin_logs_are_backed_only_when_the_sheet_also_has_small_logs() -> None:
    girths = [90.0] * 20 + [60.0, 62.0]  # the sheet has two logs well under 0.75 of its median
    rows = [["LOG NO", "LEN", "GIRTH"]] + [[i, 3.8, g] for i, g in enumerate(girths, start=1)]
    sheet = parse_tally(_inline_workbook(rows), "x.xlsx")
    result = compare_to_tally(_sizes_from(girths, 0.4), sheet)
    assert result.thin["tally_below_limit"] == 2 and result.thin["backed_by_sheet"] is True
    assert "may be real" in " ".join(result.notes)


def test_a_wider_photo_spread_reads_as_noise_and_a_narrower_one_does_not() -> None:
    girths = [80.0] * 5 + [90.0] * 10 + [100.0] * 5  # symmetric, so its mean is its median
    rows = [["LOG NO", "LEN", "GIRTH"]] + [[i, 3.8, g] for i, g in enumerate(girths, start=1)]
    sheet = parse_tally(_inline_workbook(rows), "x.xlsx")
    base = _sizes_from(girths, 0.4)
    centre = sorted(base)[len(base) // 2]
    wide = [centre + (s - centre) * 1.6 for s in base]
    narrow = [centre + (s - centre) * 0.5 for s in base]
    wider, narrower = compare_to_tally(wide, sheet), compare_to_tally(narrow, sheet)
    assert wider.noise_pct is not None and wider.noise_pct > 5
    assert narrower.noise_pct is None
    assert wider.spread_volume_effect_pct > 0 > narrower.spread_volume_effect_pct


def test_the_implied_scale_that_matches_the_cft_does_match_it() -> None:
    sheet = _crest()
    implied = compare_to_tally(HAZY_AUDIT_PX, sheet).implied["cm_per_px_matching_cft"]
    again = compare_to_tally(HAZY_AUDIT_PX, sheet, cm_per_px=implied)
    assert abs(again.scale["cft_difference_pct"]) < 0.5


@pytest.mark.parametrize(
    ("sizes", "kwargs"),
    [([], {}), ([0.0, -3.0, float("nan")], {}), ([70.0], {"cm_per_px": 0.0}), ([70.0], {"cm_per_px": float("inf")})],
)
def test_nothing_to_compare_or_a_bad_scale_is_refused(sizes: list[float], kwargs: dict) -> None:
    with pytest.raises(ValueError):
        compare_to_tally(sizes, _crest(), **kwargs)


def test_a_single_log_does_not_break_the_comparison() -> None:
    sheet = parse_tally(_inline_workbook([["LOG NO", "LEN", "GIRTH"], [1, 3.8, 90]]), "x.xlsx")
    result = compare_to_tally([71.0], sheet, cm_per_px=0.4)
    assert result.photo_count == result.tally_count == 1
    assert result.to_dict()["scale"]["cm_per_px"] == 0.4


def test_logs_with_no_outline_count_but_are_left_out_of_the_sizes_and_put_at_the_median_in_the_volume() -> None:
    sheet = _crest()
    scale = 0.39
    sizes = _sizes_from(sheet.girths_cm, scale)
    full = compare_to_tally(sizes, sheet, cm_per_px=scale)
    partial = compare_to_tally(sizes[:50], sheet, cm_per_px=scale, photo_count=54)
    assert (partial.photo_count, partial.photo_sized, partial.count_difference) == (54, 50, 0)
    assert "4 of the photo's logs have no outline" in " ".join(partial.notes)
    assert partial.scale["photo_cft"] == pytest.approx(full.scale["photo_cft"], rel=0.02)  # the four are put at the median
    assert partial.scale["photo_cft"] > compare_to_tally(sizes[:50], sheet, cm_per_px=scale).scale["photo_cft"]
    assert full.photo_sized == full.photo_count == 54
    with pytest.raises(ValueError, match="photo_count"):
        compare_to_tally(sizes, sheet, photo_count=10)


# --- files that are not sheets at all: a plain message, never an exception ----------------------

_JPEG_LIKE = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01" + bytes(range(256)) * 40  # a photo's header and binary data


@pytest.mark.parametrize("name", ["photo.jpeg", "PHOTO-2026-12-22.jpg.jpeg", "scan.pdf", "noextension"])
def test_a_binary_file_is_refused_with_a_plain_message(name: str) -> None:
    with pytest.raises(TallyError, match=r"not an Excel workbook \(\.xlsx\) or a CSV table"):
        parse_tally(_JPEG_LIKE, name)


def test_a_binary_file_named_csv_is_refused_not_raised_as_a_csv_error() -> None:
    with pytest.raises(TallyError, match="could not be read as a CSV table"):
        parse_tally(b"A" * 300_000 + b"\n", "huge_line.csv")  # one line longer than the csv module will read
    with pytest.raises(TallyError):
        parse_tally(_JPEG_LIKE, "tally.csv")


def test_a_text_file_with_an_unknown_name_is_still_read_as_a_table() -> None:
    assert parse_tally(b"LOG NO,LEN,GIRTH\n1,3.8,88\n", "tally").girths_cm == [88.0]


def test_a_workbook_that_cannot_be_unpacked_is_refused_in_plain_words(monkeypatch: pytest.MonkeyPatch) -> None:
    def encrypted(self, name, pwd=None):
        raise RuntimeError("File 'xl/worksheets/sheet1.xml' is encrypted, password required for extraction")

    monkeypatch.setattr(zipfile.ZipFile, "read", encrypted)
    with pytest.raises(TallyError, match="damaged or password-protected"):
        parse_tally(_inline_workbook(_tally_rows([90, 91])), "x.xlsx")
