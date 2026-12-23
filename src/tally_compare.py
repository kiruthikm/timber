"""Read the team's hand tally sheet and compare a rear photo's logs with it.

The tally team writes one sheet per truck (columns SR NO, LOG NO, LEN, GIRTH, ICBM, JAS CBM, CFT;
see ``src/export_xlsx.py``). This reads such a sheet back in, whichever columns it starts in, and
says how far the photo's logs agree with it:

* the count,
* the shape of the size distribution, which needs no scale (sizes divided by their median),
* with a scale: the median diameter and the cft, worked out with the sheet's own formulas,
* whether the photo's THIN logs are backed by the sheet.

The sheet lists logs, not where they lie in the photo, so logs are compared as a population (sorted
sizes), never one by one. A total that matches can hide errors that cancel, which is why the median
and the spread are reported next to the cft.
"""

from __future__ import annotations

import csv
import io
import math
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Optional, Sequence

from src.export_xlsx import CFT_PER_CBM, ICBM_DIVISOR, round_girth_cm

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_PART_BYTES = 20 * 1024 * 1024  # one unpacked part of the workbook; a spreadsheet of logs is far smaller
MAX_ROWS = 5000
GIRTH_RANGE_CM = (10.0, 500.0)  # outside this a girth is a typing slip, not a log
LENGTH_RANGE_M = (0.3, 30.0)
QUANTILE_PERCENTS = (0, 10, 25, 50, 75, 90, 100)

_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS = {"m": _MAIN}
_HEADER_SEARCH_ROWS = 40
_OLE_MAGIC = b"\xd0\xcf\x11\xe0"  # an old .xls (binary) workbook

Rows = list[tuple[int, dict[int, Any]]]  # (row number, {column index: value})


class TallyError(ValueError):
    """The file is not a tally sheet this can read; the message says why, in plain words."""


@dataclass(frozen=True)
class TallyLog:
    """One row of the sheet."""

    number: Optional[str]
    length_m: float
    girth_cm: float
    row: int


def girth_cft(girth_cm: float, length_m: float) -> float:
    """cft of one log by the sheet's formulas: girth^2 x length / 160000 cbm, x 35.315."""
    return girth_cm * girth_cm * length_m / ICBM_DIVISOR * CFT_PER_CBM


@dataclass
class TallySheet:
    """The logs of a tally sheet, with what the file said about itself."""

    logs: list[TallyLog]
    heading: list[str] = field(default_factory=list)  # party, truck and date, as written above the table
    warnings: list[str] = field(default_factory=list)
    stated_cft: Optional[float] = None  # the total CFT the file itself carries, when it stores results

    @property
    def count(self) -> int:
        return len(self.logs)

    @property
    def girths_cm(self) -> list[float]:
        return [log.girth_cm for log in self.logs]

    @property
    def mean_length_m(self) -> float:
        return statistics.fmean(log.length_m for log in self.logs)

    @property
    def median_girth_cm(self) -> float:
        return float(statistics.median(self.girths_cm))

    @property
    def total_cft(self) -> float:
        return sum(girth_cft(log.girth_cm, log.length_m) for log in self.logs)

    def summary(self) -> dict[str, Any]:
        girths = self.girths_cm
        return {
            "heading": self.heading,
            "logs": self.count,
            "length_m": round(self.mean_length_m, 3),
            "girth_min_cm": min(girths),
            "girth_median_cm": self.median_girth_cm,
            "girth_max_cm": max(girths),
            "total_cft": round(self.total_cft, 2),
            "stated_cft": None if self.stated_cft is None else round(self.stated_cft, 2),
            "warnings": self.warnings,
        }


# --- reading the file ---------------------------------------------------------------------------


def _normal(text: str) -> str:
    return re.sub(r"[^A-Z]", "", text.upper())


def _number(value: Any) -> Optional[float]:
    """A cell as a number: a number, or text that is only a number ("88", "3,8"); else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str) and re.fullmatch(r"\s*\d+([.,]\d+)?\s*", value):
        return float(value.strip().replace(",", "."))
    return None


def _label(value: Any) -> Optional[str]:
    """A cell as a short label: whole numbers without the '.0', text trimmed, nothing if empty."""
    if value is None:
        return None
    number = _number(value)
    if number is not None and number == int(number):
        return str(int(number))
    return str(value).strip() or None


def _column_index(reference: str) -> int:
    letters = re.match(r"[A-Z]+", reference)
    index = 0
    for char in letters.group() if letters else "A":
        index = index * 26 + ord(char) - 64
    return index - 1


def _read_part(book: zipfile.ZipFile, name: str) -> bytes:
    if book.getinfo(name).file_size > MAX_PART_BYTES:
        raise TallyError("That workbook is far too large to be a tally sheet.")
    data = book.read(name)
    if re.search(rb"<!(DOCTYPE|ENTITY)", data, re.IGNORECASE):
        raise TallyError("That workbook contains markup a tally sheet never has, so it was not read.")
    return data


def _cell_value(cell: ET.Element, shared: Sequence[str]) -> Any:
    kind = cell.get("t")
    if kind == "inlineStr":
        node = cell.find("m:is", _NS)
        return "".join(t.text or "" for t in node.iter(f"{{{_MAIN}}}t")) if node is not None else None
    v = cell.find("m:v", _NS)
    if v is None or v.text is None or kind == "e":
        return None
    if kind == "s":
        index = int(v.text) if v.text.isdigit() else -1
        return shared[index] if 0 <= index < len(shared) else None
    if kind in ("str", "b"):
        return v.text
    try:
        return float(v.text)
    except ValueError:
        return v.text


def _sheet_rows(sheet: ET.Element, shared: Sequence[str]) -> Rows:
    rows: Rows = []
    for position, row in enumerate(sheet.iter(f"{{{_MAIN}}}row"), start=1):
        if len(rows) >= MAX_ROWS + _HEADER_SEARCH_ROWS:
            raise TallyError(f"That sheet has more than {MAX_ROWS} rows; a truck's tally is far shorter.")
        number = int(row.get("r")) if (row.get("r") or "").isdigit() else position
        cells: dict[int, Any] = {}
        for cell in row.findall("m:c", _NS):
            value = _cell_value(cell, shared)
            if value is not None:
                cells[_column_index(cell.get("r") or "A")] = value
        rows.append((number, cells))
    return rows


def _xlsx_rows(content: bytes) -> Rows:
    """The rows of the first worksheet that has a GIRTH heading (else of the first worksheet)."""
    try:
        book = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise TallyError("That file is not an Excel workbook (.xlsx).") from exc
    with book:
        try:
            shared: list[str] = []
            if "xl/sharedStrings.xml" in book.namelist():
                root = ET.fromstring(_read_part(book, "xl/sharedStrings.xml"))
                shared = ["".join(t.text or "" for t in si.iter(f"{{{_MAIN}}}t")) for si in root.findall("m:si", _NS)]
            names = sorted(
                (n for n in book.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
                key=lambda n: int(re.findall(r"\d+", n)[0]),
            )
            if not names:
                raise TallyError("That workbook has no worksheet.")
            first: Optional[Rows] = None
            for name in names:
                rows = _sheet_rows(ET.fromstring(_read_part(book, name)), shared)
                if _find_header(rows) is not None:
                    return rows
                first = first if first is not None else rows
            return first or []
        except TallyError:
            raise
        except (ET.ParseError, KeyError, RuntimeError, NotImplementedError, EOFError, zlib.error) as exc:
            # RuntimeError: a password-protected workbook; NotImplementedError: a compression zipfile lacks.
            raise TallyError("That file could not be read as an Excel workbook (is it damaged or password-protected?).") from exc


def _csv_rows(content: bytes) -> Rows:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    try:
        dialect: Any = csv.Sniffer().sniff(text[:2048], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows: Rows = []
    try:
        for position, record in enumerate(csv.reader(io.StringIO(text), dialect), start=1):
            if position > MAX_ROWS + _HEADER_SEARCH_ROWS:
                raise TallyError(f"That file has more than {MAX_ROWS} rows; a truck's tally is far shorter.")
            rows.append((position, {i: cell for i, cell in enumerate(record) if cell.strip()}))
    except csv.Error as exc:  # binary data or a line far longer than any table has
        raise TallyError("That file could not be read as a CSV table.") from exc
    return rows


def _find_header(rows: Rows) -> Optional[tuple[int, dict[str, int]]]:
    """The position of the heading row, and the column of each heading the tally uses."""
    for index, (_, cells) in enumerate(rows[:_HEADER_SEARCH_ROWS]):
        named: dict[str, int] = {}
        for column, value in cells.items():
            if not isinstance(value, str):
                continue
            word = _normal(value)
            if word.startswith("GIRTH"):
                named.setdefault("girth", column)
            elif word.startswith("LEN"):
                named.setdefault("length", column)
            elif word.startswith("LOGNO") or word == "LOG":
                named.setdefault("number", column)
            elif word.startswith("SRNO"):
                named.setdefault("serial", column)
            elif word.startswith("CFT"):
                named.setdefault("cft", column)
        if "girth" in named:
            return index, named
    return None


def parse_tally(content: bytes, filename: str = "", *, default_length_m: Optional[float] = None) -> TallySheet:
    """Read a tally sheet (.xlsx, or .csv with the same headings) into its logs.

    Columns are found by their headings (GIRTH is required; LEN, LOG NO or SR NO, CFT are used when
    present), wherever the table starts. Reading stops at a TOTAL row. A row that is not a log is
    skipped with a warning, so one typing slip cannot hide the rest of the sheet. ``default_length_m``
    is used for rows with no LEN column or value; without it such rows are skipped.
    """
    if not content:
        raise TallyError("The file is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise TallyError("The file is too large to be a tally sheet.")
    if content.startswith(_OLE_MAGIC) or filename.lower().endswith(".xls"):
        raise TallyError("Old .xls files are not read. Save the sheet as .xlsx (or .csv) and try again.")
    is_zip = content.startswith(b"PK")
    named_csv = filename.lower().endswith((".csv", ".txt"))
    if not is_zip and not named_csv and b"\x00" in content[:4096]:
        raise TallyError("That file is not an Excel workbook (.xlsx) or a CSV table.")  # a photo, a PDF, ...
    rows = _csv_rows(content) if named_csv or not is_zip else _xlsx_rows(content)
    header = _find_header(rows)
    if header is None:
        raise TallyError("No GIRTH column was found. The sheet needs a heading row with GIRTH (and LEN, LOG NO).")
    header_index, columns = header

    heading: list[str] = []
    for _, cells in rows[:header_index]:
        for column in sorted(cells):
            text = _label(cells[column])
            if text and _number(cells[column]) is None:
                heading.append(text[:60])
    heading = heading[:6]

    warnings: list[str] = []
    logs: list[TallyLog] = []
    scan_total_from = header_index + 1
    for index in range(header_index + 1, len(rows)):
        row_number, cells = rows[index]
        if any("TOTAL" in str(v).upper() for v in cells.values() if isinstance(v, str)):
            scan_total_from = index
            break
        girth_cell = cells.get(columns["girth"])
        girth = _number(girth_cell)
        number = _label(cells.get(columns.get("number", -1))) or _label(cells.get(columns.get("serial", -1)))
        if girth is None:
            if girth_cell is not None:
                warnings.append(f"Row {row_number}: the girth ({girth_cell!r}) is not a number, so the row was skipped.")
            elif number is not None:
                warnings.append(f"Row {row_number}: log {number} has no girth, so the row was skipped.")
            continue
        scan_total_from = index + 1
        if not (GIRTH_RANGE_CM[0] <= girth <= GIRTH_RANGE_CM[1]):
            warnings.append(f"Row {row_number}: a girth of {girth:g} cm looks wrong, so the row was skipped.")
            continue
        length = _number(cells.get(columns.get("length", -1)))
        if length is None:
            length = default_length_m
        if length is None or not (LENGTH_RANGE_M[0] <= length <= LENGTH_RANGE_M[1]):
            warnings.append(f"Row {row_number}: the length ({length!r}) is missing or not a length in metres, so the row was skipped.")
            continue
        logs.append(TallyLog(number=number, length_m=length, girth_cm=girth, row=row_number))
    if not logs:
        raise TallyError("No logs were found under the GIRTH heading.")

    stated = None
    if "cft" in columns:  # the file's own total, when it stores the results of its formulas
        for _, cells in rows[scan_total_from : scan_total_from + 3]:
            value = _number(cells.get(columns["cft"]))
            if value is not None:
                stated = value
                break

    counts = Counter(log.number for log in logs if log.number is not None)
    repeats = sorted(n for n, times in counts.items() if times > 1)
    if repeats:
        shown = ", ".join(repeats[:6]) + (" …" if len(repeats) > 6 else "")
        warnings.append(f"LOG NO {shown} appear on more than one row; every row is counted as a log.")
    sheet = TallySheet(logs=logs, heading=heading, warnings=warnings, stated_cft=stated)
    if stated is not None and abs(stated - sheet.total_cft) > 0.005 * sheet.total_cft:
        warnings.append(
            f"The sheet's own CFT total is {stated:.2f} but its logs add up to {sheet.total_cft:.2f} cft by the sheet's formulas.")
    return sheet


# --- comparing a photo with the sheet -----------------------------------------------------------


@dataclass(frozen=True)
class TallyComparison:
    """How a photo's logs compare with a tally sheet. Percentages are photo minus sheet, over sheet."""

    photo_count: int  # logs in the photo, including any that have no size
    tally_count: int
    count_difference: int
    photo_sized: int  # how many of the photo's logs have a size to compare
    photo_median_px: float
    tally_median_diameter_cm: float
    quantiles: list[dict[str, float]]  # size / median at each percent, for the sheet and the photo
    tally_spread_pct: float  # standard deviation over the mean of the sizes
    photo_spread_pct: float
    noise_pct: Optional[float]  # the extra spread, as per-log noise, if the sheet's sizes are exact
    spread_volume_effect_pct: float  # what the photo's wider (or narrower) spread does to the volume
    rank_mean_abs_diff_pct: float  # sorted size against sorted size, medians matched
    rank_low_pct: float
    rank_high_pct: float
    thin: dict[str, Any]
    scale: Optional[dict[str, Any]]
    implied: dict[str, float]  # scales that would make the photo match the sheet; not an independent check
    length_m: float
    sheet_warnings: list[str]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sorted_ratios(values: Sequence[float]) -> list[float]:
    middle = statistics.median(values)
    return sorted(v / middle for v in values)


def _quantile(sorted_values: Sequence[float], percent: float) -> float:
    position = percent / 100.0 * (len(sorted_values) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def _spread_pct(values: Sequence[float]) -> float:
    return 100.0 * statistics.pstdev(values) / statistics.fmean(values) if len(values) > 1 else 0.0


def _spread_factor(values: Sequence[float]) -> float:
    """Mean of size^2 over median^2: how much the spread of sizes adds to the volume at a given median."""
    middle = statistics.median(values)
    return statistics.fmean((v / middle) ** 2 for v in values)


def _photo_cft(sizes_px: Sequence[float], cm_per_px: float, length_m: float, factor: float, unsized: int = 0) -> float:
    """The photo's cft by the sheet's formulas; a log with no size is counted at the median size, as the page does."""
    total = sum(girth_cft(round_girth_cm(px * cm_per_px), length_m) for px in sizes_px)
    if unsized:
        total += unsized * girth_cft(round_girth_cm(statistics.median(sizes_px) * cm_per_px), length_m)
    return factor * total


def _percent(value: float, reference: float) -> float:
    return 100.0 * (value - reference) / reference


def compare_to_tally(
    sizes_px: Sequence[float],
    tally: TallySheet,
    *,
    cm_per_px: Optional[float] = None,
    cm_per_px_range: Optional[tuple[float, float]] = None,
    length_m: Optional[float] = None,
    factor: float = 1.0,
    thin_ratio: float = 0.75,
    photo_count: Optional[int] = None,
) -> TallyComparison:
    """Compare the photo's end diameters (pixels) with the sheet.

    ``cm_per_px`` is the photo's scale; without it only the scale-free comparison is made.
    ``cm_per_px_range`` (low, high) adds the cft difference at both ends, for a scale that is only
    known to a few percent. ``length_m`` defaults to the sheet's mean length and ``factor`` is the
    page's volume correction, if any. ``photo_count`` is the number of logs in the photo when some
    have no size (a dot without an outline): they count, and are put at the median size in the volume.
    """
    sizes = [float(s) for s in sizes_px if math.isfinite(s) and s > 0]
    if not sizes:
        raise ValueError("The photo has no logs with a size to compare.")
    if cm_per_px is not None and not (math.isfinite(cm_per_px) and cm_per_px > 0):
        raise ValueError("cm_per_px must be a positive number.")
    if photo_count is not None and photo_count < len(sizes):
        raise ValueError("photo_count is smaller than the number of sizes given.")
    count = len(sizes) if photo_count is None else photo_count
    unsized = count - len(sizes)
    length = length_m if length_m is not None else tally.mean_length_m

    girths = tally.girths_cm
    photo_median = float(statistics.median(sizes))
    photo_ratios, tally_ratios = _sorted_ratios(sizes), _sorted_ratios(girths)
    tally_diameter = tally.median_girth_cm / math.pi

    quantiles = [
        {"percent": float(p), "tally": round(_quantile(tally_ratios, p), 4), "photo": round(_quantile(photo_ratios, p), 4)}
        for p in QUANTILE_PERCENTS
    ]
    # Sorted size against sorted size. With equal counts this is rank by rank; with different counts both
    # curves are read at the same evenly spaced points from the smallest to the largest log.
    points = min(len(photo_ratios), len(tally_ratios))
    spots = [i / (points - 1) * 100.0 for i in range(points)] if points > 1 else [50.0]
    diffs = [_percent(_quantile(photo_ratios, s), _quantile(tally_ratios, s)) for s in spots]

    tally_spread, photo_spread = _spread_pct(girths), _spread_pct(sizes)
    noise = math.sqrt(photo_spread**2 - tally_spread**2) if photo_spread > tally_spread else None

    thin_tally = sum(1 for r in tally_ratios if r < thin_ratio)
    thin_photo = sum(1 for r in photo_ratios if r < thin_ratio)
    thin = {
        "limit_ratio": thin_ratio,
        "tally_smallest_ratio": round(tally_ratios[0], 4),
        "photo_smallest_ratio": round(photo_ratios[0], 4),
        "tally_below_limit": thin_tally,
        "photo_below_limit": thin_photo,
        "backed_by_sheet": None if thin_photo == 0 else thin_tally > 0,
    }

    scale: Optional[dict[str, Any]] = None
    if cm_per_px is not None:
        photo_cft = _photo_cft(sizes, cm_per_px, length, factor, unsized)
        scale = {
            "cm_per_px": cm_per_px,
            "photo_median_cm": round(photo_median * cm_per_px, 2),
            "median_difference_pct": round(_percent(photo_median * cm_per_px, tally_diameter), 2),
            "photo_cft": round(photo_cft, 2),
            "tally_cft": round(tally.total_cft, 2),
            "cft_difference_pct": round(_percent(photo_cft, tally.total_cft), 2),
            "cft_difference_range_pct": None,
        }
        if cm_per_px_range is not None:
            ends = [_percent(_photo_cft(sizes, s, length, factor, unsized), tally.total_cft) for s in sorted(cm_per_px_range)]
            scale["cft_difference_range_pct"] = [round(ends[0], 2), round(ends[1], 2)]

    low, high = 0.01, 5.0  # the scale at which the photo's cft equals the sheet's (cft only grows with scale)
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if _photo_cft(sizes, middle, length, factor, unsized) < tally.total_cft else (low, middle)
    implied = {
        "cm_per_px_matching_medians": round(tally_diameter / photo_median, 5),
        "cm_per_px_matching_cft": round((low + high) / 2, 5),
    }

    comparison = TallyComparison(
        photo_count=count,
        tally_count=tally.count,
        count_difference=count - tally.count,
        photo_sized=len(sizes),
        photo_median_px=round(photo_median, 2),
        tally_median_diameter_cm=round(tally_diameter, 2),
        quantiles=quantiles,
        tally_spread_pct=round(tally_spread, 2),
        photo_spread_pct=round(photo_spread, 2),
        noise_pct=None if noise is None else round(noise, 2),
        spread_volume_effect_pct=round(_percent(_spread_factor(sizes), _spread_factor(girths)), 2),
        rank_mean_abs_diff_pct=round(statistics.fmean(abs(d) for d in diffs), 2),
        rank_low_pct=round(min(diffs), 2),
        rank_high_pct=round(max(diffs), 2),
        thin=thin,
        scale=scale,
        implied=implied,
        length_m=round(length, 3),
        sheet_warnings=list(tally.warnings),
        notes=[],
    )
    return replace(comparison, notes=_notes(comparison, factor))


def _signed(value: float) -> str:
    return f"{value:+.1f}%"


def _notes(c: TallyComparison, factor: float) -> list[str]:
    """The comparison in plain sentences, for the page and the report."""
    notes: list[str] = []
    if c.count_difference == 0:
        notes.append(f"The photo count ({c.photo_count}) matches the sheet ({c.tally_count}).")
    else:
        side = "above" if c.count_difference > 0 else "below"
        notes.append(f"The photo count ({c.photo_count}) is {abs(c.count_difference)} {side} the sheet ({c.tally_count}).")
    if c.photo_sized < c.photo_count:
        notes.append(
            f"{c.photo_count - c.photo_sized} of the photo's logs have no outline, so they are left out of the size "
            "comparison and counted at the median size in the volume.")
    notes.append(
        f"With the medians matched, sorted sizes differ by {c.rank_mean_abs_diff_pct:.1f}% on average "
        f"(worst {_signed(c.rank_low_pct)} at the small end, {_signed(c.rank_high_pct)} at the large end).")
    if c.noise_pct is not None:
        notes.append(
            f"The photo's sizes are more spread out than the tape's ({c.photo_spread_pct:.1f}% against "
            f"{c.tally_spread_pct:.1f}%): about {c.noise_pct:.1f}% of noise per log if the tape is exact. At the same "
            f"median that spread adds {_signed(c.spread_volume_effect_pct)} to the volume.")
    else:
        notes.append(
            f"The photo's sizes are no more spread out than the tape's ({c.photo_spread_pct:.1f}% against {c.tally_spread_pct:.1f}%).")
    if c.scale is not None:
        s = c.scale
        notes.append(
            f"At {s['cm_per_px']:.4f} cm per pixel the photo's median log is {s['photo_median_cm']:.1f} cm (sheet "
            f"{c.tally_median_diameter_cm:.1f} cm, {_signed(s['median_difference_pct'])}) and its volume "
            f"{s['photo_cft']:.1f} cft against {s['tally_cft']:.1f} ({_signed(s['cft_difference_pct'])}).")
        if s["cft_difference_range_pct"]:
            lo, hi = s["cft_difference_range_pct"]
            notes.append(f"Over the scale's own uncertainty the volume is {_signed(lo)} to {_signed(hi)} of the sheet.")
        median_diff, spread_effect = s["median_difference_pct"], c.spread_volume_effect_pct
        if median_diff * spread_effect < 0 and abs(median_diff) > 2 and abs(spread_effect) > 2:
            notes.append(
                f"A median {_signed(median_diff)} off moves the volume about {_signed(2 * median_diff)}, and the photo's "
                f"different spread moves it {_signed(spread_effect)}. They offset each other, so the volume match does "
                "not show that the sizes are right.")
    else:
        notes.append("No scale was given, so only the count and the shape of the sizes are compared, not the volume.")
    if factor != 1.0:
        notes.append(f"The photo's volume includes the page's correction factor {factor:g}.")
    t = c.thin
    if t["photo_below_limit"]:
        if t["tally_below_limit"]:
            notes.append(
                f"The sheet has {t['tally_below_limit']} log(s) under {t['limit_ratio']:.2f} of its median, so the "
                f"photo's {t['photo_below_limit']} THIN log(s) may be real.")
        else:
            notes.append(
                f"The sheet's smallest log is {t['tally_smallest_ratio']:.2f} of its median, above the THIN limit "
                f"({t['limit_ratio']:.2f}), so the photo's {t['photo_below_limit']} THIN log(s) are not backed by the "
                "sheet: most likely set back in the stack or partly hidden.")
    return notes
