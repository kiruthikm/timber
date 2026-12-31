"""A rear-photo audit as an Excel tally sheet: one row per log, girth in whole centimetres.

The layout follows the sheet the tally team already keeps (columns SR NO, LOG NO, LEN, GIRTH,
ICBM, JAS CBM and CFT, with the party, the truck and the date above them), so a sheet from this
page can be read, checked and filed like the hand-made ones.

The girth of a log is pi times its end diameter, rounded to the whole centimetre, as a tape
reads it. Every volume on the sheet is worked out from that rounded girth, by formulas in the
sheet itself, so correcting a girth by hand in Excel updates the log, the totals and the CFT.
The formulas also carry their results, so a viewer that does not calculate still shows numbers.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Optional, Sequence

import xlsxwriter

# The tally sheet's own formulas: ICBM = girth^2 * length / 160000 (the quarter-girth rule with
# the girth in cm and the length in m), JAS CBM = ICBM / 0.7854, and CFT = ICBM * 35.315.
ICBM_DIVISOR = 160000.0
JAS_DIVISOR = 0.7854
CFT_PER_CBM = 35.315

XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
ESTIMATED_NOTE = "median size, not measured"

# The columns of the page with a line for each stack and one for the consignment, and how their numbers are shown.
LEVEL_COLUMNS = (
    ("", "0"), ("SR NO", "0"), ("LOGS", "0"), ("SHORTEST, M", "0.00"), ("LONGEST, M", "0.00"), ("AVERAGE GIRTH", "0.0"),
    ("SMALLEST GIRTH", "0"), ("LARGEST GIRTH", "0"), ("GIRTH ESTIMATED", "0"), ("ICBM", "0.000"), ("JAS CBM", "0.000"),
    ("CFT", "0.00"), ("FOUND BY APP", "0"), ("ADDED BY HAND", "0"), ("WRONG MARKS", "0"), ("FOUND BY APP, %", "0.0"),
)

_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]+")
_FACTOR_CELL = "$J$1"  # shown only when the volumes are corrected; see build_log_sheet


@dataclass(frozen=True)
class SheetLog:
    """One log for the sheet: its end diameter and whether that size is only an estimate."""

    diameter_cm: float
    estimated: bool = False
    note: str = ""  # said in the NOTE column
    length_m: Optional[float] = None  # None: the length of the whole sheet

    @classmethod
    def from_girth(cls, girth_cm: int, note: str = "", length_m: Optional[float] = None) -> "SheetLog":
        """A log whose girth is already known in whole centimetres."""
        return cls(girth_cm / math.pi, note=note, length_m=length_m)


@dataclass(frozen=True)
class LogSheet:
    """The finished workbook, with the figures it contains."""

    filename: str
    content: bytes
    girths_cm: list[int] = field(default_factory=list)
    total_icbm: float = 0.0
    total_jas_cbm: float = 0.0
    total_cft: float = 0.0


def round_girth_cm(diameter_cm: float) -> int:
    """Girth round a log (pi x diameter) to the whole centimetre; a half rounds up."""
    if not (math.isfinite(diameter_cm) and diameter_cm > 0.0):
        raise ValueError(f"diameter_cm must be finite and positive, got {diameter_cm}")
    return int(math.floor(math.pi * diameter_cm + 0.5))


def _clean(text: str, limit: int) -> str:
    return _CONTROL_CHARACTERS.sub(" ", text or "").strip()[:limit]


def _vehicle_number(vehicle: str) -> str:
    """The truck number as the sheet writes it: capitals and digits, no spaces (TN01AB1234)."""
    return re.sub(r"[^A-Za-z0-9]", "", vehicle or "").upper()[:20]


def _short_vehicle(vehicle_number: str) -> str:
    """What names the sheet and file: the last digits of the number (1234), else all of it."""
    tail = re.search(r"\d{1,4}$", vehicle_number)
    return tail.group() if tail else vehicle_number


def _date_text(date_text: str) -> str:
    return _clean(date_text, 20) or date.today().strftime("%d.%m.%Y")


def sheet_filename(vehicle: str, date_text: str) -> str:
    """File name like ``1234. 15.01.2026.xlsx``; safe on Windows, whatever was typed."""
    short = _short_vehicle(_vehicle_number(vehicle)) or "Logs"
    day = re.sub(r"[^0-9A-Za-z.\-]+", "-", _date_text(date_text)).strip("-.") or "undated"
    return f"{short}. {day}.xlsx"


def build_log_sheet(
    logs: Sequence[SheetLog],
    length_m: float,
    *,
    vehicle: str = "",
    party: str = "",
    date_text: str = "",
    factor: float = 1.0,
    sign_off: Optional[Sequence[tuple[str, str]]] = None,
    levels: Optional[Sequence[Sequence[object]]] = None,
) -> LogSheet:
    """Write the logs, in order, as a tally sheet (see the module docstring).

    ``factor`` is the correction fitted to tape-measured loads. At 1.0 the sheet uses the plain
    formulas above. Otherwise the factor is written in a labelled cell (I1:J1) and multiplies
    every ICBM, so the sheet's total agrees with the page and the correction can be seen.
    A column NOTE appears only when there is something to say about a log, such as a size that is an estimate.
    ``levels`` (a line per stack and one for the consignment, in ``LEVEL_COLUMNS``) and ``sign_off``
    (names with their values) each go on a page of their own.
    """
    if not logs:
        raise ValueError("There are no logs to put on the sheet.")
    if not (math.isfinite(length_m) and length_m > 0.0):
        raise ValueError(f"length_m must be finite and positive, got {length_m}")
    if not (math.isfinite(factor) and factor > 0.0):
        raise ValueError(f"factor must be finite and positive, got {factor}")

    vehicle_number = _vehicle_number(vehicle)
    sheet_name = _short_vehicle(vehicle_number) or "Logs"
    corrected = abs(factor - 1.0) > 1e-9
    with_notes = any(log.estimated or log.note for log in logs)

    buffer = io.BytesIO()
    workbook = xlsxwriter.Workbook(buffer, {"in_memory": True})
    sheet = workbook.add_worksheet(sheet_name)

    def style(**props: object) -> xlsxwriter.format.Format:
        return workbook.add_format({"font_name": "Times New Roman", "font_size": 11, **props})

    title = style(bold=True)
    heading = style(bold=True, align="center", top=1, bottom=6)
    cell = {"align": "center", "border": 1}
    serial = style(**cell)
    log_number = style(bold=True, **cell)
    length_format = style(num_format="0.00", **cell)
    girth_format = style(num_format="0", **cell)
    volume_format = style(num_format="0.000", **cell)
    cft_format = style(num_format="0.00", **cell)
    note_format = style(border=1)
    total_font = {"font_name": "Calibri", "font_size": 11, "bold": True, "align": "center", "top": 1, "bottom": 6}
    total_volume = workbook.add_format({"num_format": "0.000", **total_font})
    total_cft_format = workbook.add_format({"num_format": "0.00", **total_font})

    # Row 1: party, truck and date, over the columns they sit above on the hand-made sheet.
    for column, text in ((0, _clean(party, 40)), (3, vehicle_number), (5, _date_text(date_text))):
        if text:
            sheet.write_string(0, column, text, title)
    if corrected:
        sheet.write_string(0, 8, "FACTOR", title)
        sheet.write_number(0, 9, factor, style(bold=True, align="center", num_format="0.000"))

    headings = ["SR NO", "LOG NO", "LEN", "GIRTH", "ICBM", "JAS CBM", "CFT"] + (["NOTE"] if with_notes else [])
    for column, text in enumerate(headings):
        sheet.write_string(1, column, text, heading)

    girths: list[int] = []
    sum_icbm = sum_jas = sum_cft = 0.0
    scale = factor if corrected else 1.0
    for index, log in enumerate(logs):
        row = index + 2  # zero-based; Excel's row number is row + 1
        excel_row = row + 1
        girth = round_girth_cm(log.diameter_cm)
        length = log.length_m or length_m
        icbm = girth * girth * length / ICBM_DIVISOR * scale
        jas = icbm / JAS_DIVISOR
        cft = icbm * CFT_PER_CBM
        girths.append(girth)
        sum_icbm += icbm
        sum_jas += jas
        sum_cft += cft

        sheet.write_number(row, 0, index + 1, serial)
        sheet.write_number(row, 1, index + 1, log_number)
        sheet.write_number(row, 2, length, length_format)
        sheet.write_number(row, 3, girth, girth_format)
        times_factor = f"*{_FACTOR_CELL}" if corrected else ""
        sheet.write_formula(
            row, 4, f"=D{excel_row}*D{excel_row}*C{excel_row}/{ICBM_DIVISOR:g}{times_factor}",
            volume_format, icbm)
        sheet.write_formula(row, 5, f"=E{excel_row}/{JAS_DIVISOR:g}", volume_format, jas)
        sheet.write_formula(row, 6, f"=E{excel_row}*{CFT_PER_CBM:g}", cft_format, cft)
        if with_notes:
            sheet.write_string(row, 7, log.note or (ESTIMATED_NOTE if log.estimated else ""), note_format)

    first, last = 3, len(logs) + 2  # Excel row numbers of the first and last log
    total_row = len(logs) + 2
    for column, letter, value, fmt in ((4, "E", sum_icbm, total_volume), (5, "F", sum_jas, total_volume),
                                       (6, "G", sum_cft, total_cft_format)):
        sheet.write_formula(total_row, column, f"=SUM({letter}{first}:{letter}{last})", fmt, value)

    sheet.set_column(0, 6, 10)
    if with_notes:
        sheet.set_column(7, 7, 44 if any(log.length_m for log in logs) else 26)
    sheet.set_paper(9)  # A4, as the hand-made sheet is printed
    sheet.fit_to_pages(1, 0)
    if levels is not None:
        page = workbook.add_worksheet("Stacks")
        page.set_landscape()
        page.set_paper(9)
        page.fit_to_pages(1, 0)
        page.set_column(0, len(LEVEL_COLUMNS) - 1, 13)
        wrapped = style(bold=True, align="center", valign="vcenter", text_wrap=True, top=1, bottom=6)
        for column, (text, number_format) in enumerate(LEVEL_COLUMNS):
            page.write_string(0, column, text, wrapped)
            for row, line in enumerate(levels, start=1):
                shown = style(num_format=number_format, bold=row == len(levels), **cell)
                value = line[column]
                if value is None:
                    page.write_blank(row, column, None, shown)
                elif isinstance(value, str):
                    page.write_string(row, column, value, shown)
                else:
                    page.write_number(row, column, value, shown)
    if sign_off is not None:
        page = workbook.add_worksheet("Sign-off")
        page.set_column(0, 2, 18)
        for row, (name, value) in enumerate(sign_off):
            # write_string: a name that starts with "=" must stay text, never become a formula.
            page.write_string(row, 0, name, title)
            page.write_string(row, 1, value)
    workbook.close()

    return LogSheet(
        filename=sheet_filename(vehicle, date_text),
        content=buffer.getvalue(),
        girths_cm=girths,
        total_icbm=sum_icbm,
        total_jas_cbm=sum_jas,
        total_cft=sum_cft,
    )
