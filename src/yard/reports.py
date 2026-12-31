"""What people take away from the yard: lists for the home screen, and Excel and CSV files.

Volumes in Excel are formulas over the stored girth and length, so anybody can check them. Text typed by people can
never become a formula: Excel gets it as text, and CSV gets a quote in front of anything that looks like one.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import io
import json
from typing import Any, Callable, Literal, NamedTuple, Optional, Sequence

from pydantic import BaseModel
import xlsxwriter

from src.export_xlsx import CFT_PER_CBM, ICBM_DIVISOR, SheetLog, build_log_sheet
from src.yard.commercial import HOPPUS
from src.yard.database import Row, Tables, YardDatabase, local_time
from src.yard.errors import NotThere
from src.yard.inventory import GONE, IN_YARD, marks
from src.yard.timberid import STATE_NAMES
from src.yard.views import STATUS_NAMES, Manifest

STANDING_NAMES = {"verified": "Verified by the wood", "confirmed": "Confirmed by a person", "inferred": "Inferred, not seen"}
Kind = Literal["text", "int", "cm", "m", "cbm", "cft", "time"]
_FORMATS = {"int": "0", "cm": "0.0", "m": "0.00", "cbm": "0.0000", "cft": "0.00"}
_MOST_ROWS = 100_000


class Column(NamedTuple):
    name: str
    kind: Kind = "text"


class Report(NamedTuple):
    title: str
    columns: list[Column]
    rows: list[list[Any]]


class Task(BaseModel):
    """Something that waits for a person."""

    code: str
    text: str
    count: int = 1
    log_id: Optional[int] = None
    session_id: Optional[int] = None


class Activity(BaseModel):
    at: str
    by: str
    text: str
    log_id: Optional[int] = None
    session_id: Optional[int] = None


def _cell(value: Any, kind: Kind) -> Any:
    if value is None:
        return ""
    return local_time(value) if kind == "time" else value


def to_csv(report: Report) -> bytes:
    """A report as CSV that Excel opens with the right letters."""
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([column.name for column in report.columns])
    for row in report.rows:
        cells = [_cell(value, column.kind) for value, column in zip(row, report.columns)]
        writer.writerow([f"'{cell}" if isinstance(cell, str) and cell[:1] in ("=", "+", "-", "@", "\t", "\r") else cell for cell in cells])
    return out.getvalue().encode("utf-8-sig")


def to_xlsx(reports: Sequence[Report]) -> bytes:
    """Reports as one workbook, a page each."""
    buffer = io.BytesIO()
    book = xlsxwriter.Workbook(buffer, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False})
    for report in reports:
        _write_page(book, report)
    book.close()
    return buffer.getvalue()


def _write_page(book: xlsxwriter.Workbook, report: Report) -> None:
    page = book.add_worksheet(report.title[:31])
    heading = book.add_format({"bold": True, "bottom": 1, "text_wrap": True, "valign": "top"})
    formats = {kind: book.add_format({"num_format": pattern}) for kind, pattern in _FORMATS.items()}
    for place, column in enumerate(report.columns):
        page.write_string(0, place, column.name, heading)
        widest = max([len(column.name), *(len(str(_cell(row[place], column.kind))) for row in report.rows[:200])])
        page.set_column(place, place, min(60, max(8, widest + 2)))
        for number, row in enumerate(report.rows, start=1):
            value = _cell(row[place], column.kind)
            if isinstance(value, (int, float)):
                page.write_number(number, place, value, formats.get(column.kind))
            else:
                page.write_string(number, place, str(value))
    page.freeze_panes(1, 0)
    if report.rows:
        page.autofilter(0, 0, len(report.rows), len(report.columns) - 1)


def manifest_xlsx(manifest: Manifest) -> bytes:
    """A truck's manifest: its logs with formulas for the volumes, the totals by kind of evidence, and the open questions."""
    buffer = io.BytesIO()
    book = xlsxwriter.Workbook(buffer, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False})
    page = book.add_worksheet("Manifest")
    bold, plain = book.add_format({"bold": True}), book.add_format({"valign": "top"})
    title = book.add_format({"bold": True, "font_size": 14})
    head = book.add_format({"bold": True, "border": 1, "text_wrap": True, "valign": "top", "bg_color": "#E8ECE6"})
    cell = book.add_format({"border": 1, "valign": "top"})
    wrap = book.add_format({"border": 1, "text_wrap": True, "valign": "top"})
    number = {kind: book.add_format({"border": 1, "num_format": pattern, "valign": "top"}) for kind, pattern in _FORMATS.items()}
    total = {kind: book.add_format({"bold": True, "num_format": pattern}) for kind, pattern in _FORMATS.items()}

    page.write_string(0, 0, f"Dispatch manifest {manifest.number}", title)
    facts = [("Truck", manifest.truck), ("Loading", manifest.session), ("Buyer", manifest.party or ""), ("Loaded from", manifest.zone or "not one zone"), ("Loading started", local_time(manifest.started_at)),
             ("Approved", local_time(manifest.approved_at)), ("Operator", manifest.operator), ("Approved by", manifest.supervisor), ("Reason given", manifest.reason or ""),
             ("Diameter counted", manifest.rule + ("" if manifest.rule_confirmed else " (this rule is not confirmed yet)")), ("Revision", str(manifest.revision))]
    for place, (name, value) in enumerate(facts, start=1):
        page.write_string(place, 0, name, bold)
        page.write_string(place, 2, value, plain)

    top = len(facts) + 2
    columns = ["No", "Log", "Species", "Tag", "End A cm", "End B cm", "Diameter cm", "Girth cm", "Length m", "CBM", "CFT", "Known by", "Evidence", "Photos"]
    for place, name in enumerate(columns):
        page.write_string(top, place, name, head)
    for place, width in enumerate((5, 13, 14, 12, 9, 9, 10, 9, 9, 10, 10, 22, 60, 16)):
        page.set_column(place, place, width)
    for index, line in enumerate(manifest.lines):
        row = top + 1 + index
        excel = row + 1
        page.write_number(row, 0, index + 1, number["int"])
        for place, text in ((1, line.code), (2, line.species or ""), (3, line.tag or ""), (11, STANDING_NAMES[line.standing])):
            page.write_string(row, place, text, cell)
        for place, value, kind in ((4, line.end_a_cm, "cm"), (5, line.end_b_cm, "cm"), (6, line.diameter_cm, "cm"), (7, line.girth_cm, "int"), (8, line.length_m, "m")):
            page.write(row, place, value if value is not None else "", number[kind])
        if line.formula == HOPPUS:
            factor = "" if line.factor == 1.0 else f"*{line.factor!r}"
            page.write_formula(row, 9, f"=H{excel}*H{excel}*I{excel}/{ICBM_DIVISOR:.0f}{factor}", number["cbm"], line.icbm)
            page.write_formula(row, 10, f"=J{excel}*{CFT_PER_CBM}", number["cft"], line.cft)
        else:
            page.write_number(row, 9, line.icbm, number["cbm"])
            page.write_number(row, 10, line.cft, number["cft"])
        page.write_string(row, 12, line.evidence, wrap)
        page.write_string(row, 13, ", ".join(map(str, line.photo_ids)), cell)

    first, last, row = top + 2, top + 1 + len(manifest.lines), top + 2 + len(manifest.lines)
    for standing, name in STANDING_NAMES.items():
        some = [line for line in manifest.lines if line.standing == standing]
        page.write_string(row, 1, name, bold)
        page.write_formula(row, 0, f'=COUNTIF(L{first}:L{last},"{name}")', total["int"], len(some))
        page.write_formula(row, 10, f'=SUMIF(L{first}:L{last},"{name}",K{first}:K{last})', total["cft"], sum(line.cft for line in some))
        row += 1
    sure = manifest.totals.confirmed_cft
    page.write_string(row, 1, "Confirmed CFT (verified and confirmed by a person)", bold)
    page.write_formula(row, 10, f"=K{row - 2}+K{row - 1}", total["cft"], sure)
    page.write_string(row + 1, 1, "Provisional CFT (inferred only)", bold)
    page.write_formula(row + 1, 10, f"=K{row}", total["cft"], manifest.totals.provisional_cft)
    page.freeze_panes(top + 1, 2)
    page.set_landscape()
    page.fit_to_pages(1, 0)

    questions = Report("Open questions", [Column("What was open when this was approved")], [[problem.text] for problem in manifest.problems] or [["Nothing was open."]])
    _write_page(book, questions)
    book.close()
    return buffer.getvalue()


def manifest_report(manifest: Manifest) -> Report:
    """The manifest as one flat table, for CSV."""
    names = [("Manifest", "text"), ("Revision", "int"), ("Truck", "text"), ("Loading", "text"), ("Approved", "time"), ("Operator", "text"), ("Approved by", "text"), ("Log", "text"), ("Species", "text"), ("Tag", "text"),
             ("End A cm", "cm"), ("End B cm", "cm"), ("Diameter cm", "cm"), ("Girth cm", "int"), ("Length m", "m"), ("CBM", "cbm"), ("CFT", "cft"), ("Formula", "text"), ("Factor", "text"), ("Known by", "text"), ("Evidence", "text"), ("Photos", "text")]
    m = manifest
    rows = [[m.number, m.revision, m.truck, m.session, m.approved_at, m.operator, m.supervisor, line.code, line.species, line.tag, line.end_a_cm, line.end_b_cm, line.diameter_cm, line.girth_cm, line.length_m,
             line.icbm, line.cft, line.formula, line.factor, STANDING_NAMES[line.standing], line.evidence, " ".join(map(str, line.photo_ids))] for line in m.lines]
    return Report("Manifest", [Column(name, kind) for name, kind in names], rows)  # type: ignore[arg-type]


def manifest_tally(manifest: Manifest) -> bytes:
    """The logs of a manifest on the team's own tally sheet, without the evidence."""
    logs = [SheetLog.from_girth(line.girth_cm, length_m=line.length_m, note="" if line.standing != "inferred" else "not seen on the truck") for line in manifest.lines]
    return build_log_sheet(logs, manifest.lines[0].length_m, vehicle=manifest.truck, party=manifest.party or "", date_text=local_time(manifest.approved_at)[:10]).content


class Reports:
    """Lists and tables read from the database."""

    def __init__(self, db: YardDatabase) -> None:
        self._db = db

    def names(self) -> dict[str, str]:
        return {"inventory": "Logs in the yard", "measurements": "All measurements", "corrections": "Corrections and decisions", "movements": "Movements", "recognition": "Recognition on trucks", "loadings": "Loadings", "exceptions": "Needs attention"}

    def make(self, name: str, since: Optional[str] = None) -> Report:
        """A report by its name. ``since`` is a day, such as 2026-12-01, for the reports that grow without end."""
        makers: dict[str, Callable[[Tables, str], Report]] = {"inventory": self._inventory, "measurements": self._measurements, "corrections": self._corrections, "movements": self._movements,
                                                              "recognition": self._recognition, "loadings": self._loadings, "exceptions": self._exceptions}
        if name not in makers:
            raise NotThere("The report")
        with self._db.read() as q:
            return makers[name](q, since or "")

    def _inventory(self, q: Tables, _: str) -> Report:
        rows = q.rows(f"SELECT l.*, z.name AS zone FROM logs l LEFT JOIN zones z ON z.id = l.zone_id WHERE l.status IN ({marks(IN_YARD)}) ORDER BY l.id LIMIT {_MOST_ROWS}", *IN_YARD)
        columns = [Column("Log"), Column("Status"), Column("Zone"), Column("Species"), Column("Tag"), Column("Diameter cm", "cm"), Column("From end"), Column("Girth cm", "int"), Column("Length m", "m"), Column("CBM", "cbm"),
                   Column("CFT", "cft"), Column("Formula"), Column("Registered", "time"), Column("By"), Column("Note")]
        return Report("Logs in the yard", columns, [[r["code"], STATUS_NAMES[r["status"]], r["zone"], r["species"], r["tag"], r["diameter_cm"], r["chosen_end"], r["girth_cm"], r["length_m"], r["icbm"], r["cft"], r["formula"], r["registered_at"], r["registered_by"], r["note"]] for r in rows])

    def _measurements(self, q: Tables, since: str) -> Report:
        rows = q.rows(f"SELECT m.*, l.code FROM measurements m JOIN logs l ON l.id = m.log_id WHERE m.created_at >= ? ORDER BY m.id LIMIT {_MOST_ROWS}", since)
        columns = [Column("Log"), Column("End"), Column("Attempt", "int"), Column("State"), Column("Source"), Column("Area diameter cm", "cm"), Column("Tape diameter cm", "cm"), Column("Narrowest cm", "cm"), Column("Widest cm", "cm"),
                   Column("Error cm", "cm"), Column("Outline"), Column("Marker tilt", "int"), Column("Checks"), Column("Reason"), Column("Method"), Column("Photo", "int"), Column("Time", "time"), Column("By")]
        table = []
        for r in rows:
            reading = json.loads(r["reading"] or "{}")
            tilt = max((marker["tilt_deg"] for marker in reading.get("markers", [])), default=None)
            table.append([r["code"], r["log_end"], r["revision"], r["state"], r["source"], r["area_cm"], r["tape_cm"], r["narrowest_cm"], r["widest_cm"], r["error_cm"], reading.get("source"), tilt,
                          ", ".join(check["code"] for check in reading.get("checks", [])), r["reason"], reading.get("version", "tape"), r["photo_id"], r["created_at"], r["created_by"]])
        return Report("All measurements", columns, table)

    def _corrections(self, q: Tables, since: str) -> Report:
        rows = q.rows("SELECT a.*, CASE a.subject WHEN 'log' THEN (SELECT code FROM logs WHERE id = a.subject_id) WHEN 'session' THEN (SELECT code FROM sessions WHERE id = a.subject_id) "
                      f"WHEN 'scan' THEN (SELECT s.code FROM scans c JOIN sessions s ON s.id = c.session_id WHERE c.id = a.subject_id) END AS code FROM audit a WHERE a.at >= ? ORDER BY a.id LIMIT {_MOST_ROWS}", since)
        return Report("Corrections and decisions", [Column("Time", "time"), Column("By"), Column("What"), Column("About"), Column("Reason"), Column("Before"), Column("After")],
                      [[r["at"], r["by_name"], r["action"], r["code"] or f"{r['subject']} {r['subject_id']}", r["reason"], r["before"], r["after"]] for r in rows])

    def _movements(self, q: Tables, since: str) -> Report:
        rows = q.rows("SELECT m.*, l.code, a.name AS from_zone, b.name AS to_zone, s.code AS session, t.plate FROM movements m JOIN logs l ON l.id = m.log_id LEFT JOIN zones a ON a.id = m.from_zone_id LEFT JOIN zones b ON b.id = m.to_zone_id "
                      f"LEFT JOIN sessions s ON s.id = m.session_id LEFT JOIN trucks t ON t.id = s.truck_id WHERE m.at >= ? ORDER BY m.id LIMIT {_MOST_ROWS}", since)
        return Report("Movements", [Column("Time", "time"), Column("Log"), Column("What"), Column("How it is known"), Column("From"), Column("To"), Column("Truck"), Column("Loading"), Column("By"), Column("Note")],
                      [[r["at"], r["code"], STATUS_NAMES.get(r["kind"], r["kind"]), r["basis"], r["from_zone"], r["to_zone"], r["plate"], r["session"], r["by_name"], r["note"]] for r in rows])

    def _recognition(self, q: Tables, since: str) -> Report:
        rows = q.rows("SELECT f.id, f.state, f.reason, f.decision, f.decided_by, f.decision_note, f.spots, f.candidates, p.photo_id, p.view, p.added_at, c.kind, s.code AS session, t.plate, z.name AS zone, l.code FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id "
                      "JOIN scans c ON c.id = p.scan_id LEFT JOIN sessions s ON s.id = c.session_id LEFT JOIN trucks t ON t.id = s.truck_id LEFT JOIN zones z ON z.id = c.zone_id LEFT JOIN logs l ON l.id = f.log_id "
                      f"WHERE p.state = 'read' AND p.added_at >= ? ORDER BY f.id LIMIT {_MOST_ROWS}", since)
        columns = [Column("Time", "time"), Column("Truck or zone"), Column("Loading"), Column("Photo", "int"), Column("Taken from"), Column("Face", "int"), Column("TimberID says"), Column("Log"), Column("Best match"), Column("Points", "int"),
                   Column("Next match"), Column("Points of next", "int"), Column("Clear spots", "int"), Column("Why"), Column("Decision"), Column("Decided by"), Column("Note")]
        table = []
        for r in rows:
            best = json.loads(r["candidates"]) + [{}, {}]
            table.append([r["added_at"], r["plate"] or r["zone"], r["session"], r["photo_id"], r["view"], r["id"], STATE_NAMES[r["state"]], r["code"], best[0].get("log_id"), best[0].get("points"), best[1].get("log_id"), best[1].get("points"),
                          r["spots"], r["reason"], None if r["decision"] == "none" else r["decision"].replace("_", " "), r["decided_by"], r["decision_note"]])
        return Report("Recognition on trucks", columns, table)

    def _loadings(self, q: Tables, since: str) -> Report:
        rows = q.rows(f"SELECT s.*, t.plate, z.name AS zone, m.number, m.body FROM sessions s JOIN trucks t ON t.id = s.truck_id LEFT JOIN zones z ON z.id = s.zone_id LEFT JOIN manifests m ON m.session_id = s.id AND m.state = 'issued' WHERE s.started_at >= ? ORDER BY s.id LIMIT {_MOST_ROWS}", since)
        columns = [Column("Loading"), Column("Truck"), Column("Status"), Column("Buyer"), Column("Zone"), Column("Started", "time"), Column("By"), Column("Ended", "time"), Column("Approved by"), Column("Manifest"), Column("Logs", "int"),
                   Column("Confirmed CFT", "cft"), Column("Provisional CFT", "cft"), Column("Reason")]
        table = []
        for r in rows:
            m: Optional[Manifest] = Manifest.model_validate_json(r["body"]) if r["body"] else None
            table.append([r["code"], r["plate"], r["status"], r["party"], r["zone"], r["started_at"], r["started_by"], r["ended_at"], m.supervisor if m else None, r["number"], len(m.lines) if m else None,
                          m.totals.confirmed_cft if m else None, m.totals.provisional_cft if m else None, r["reason"]])
        return Report("Loadings", columns, table)

    def _exceptions(self, q: Tables, _: str) -> Report:
        return Report("Needs attention", [Column("What"), Column("Kind"), Column("Count", "int")], [[task.text, task.code, task.count] for task in self._tasks(q)])

    # --- for the home screen ---

    def tasks(self) -> list[Task]:
        with self._db.read() as q:
            return self._tasks(q)

    def _tasks(self, q: Tables) -> list[Task]:
        """Everything that waits for a person, most urgent first."""
        tasks: list[Task] = []
        for r in q.rows("SELECT l.id, l.code, l.session_id FROM logs l WHERE l.status = 'review' ORDER BY l.id LIMIT 20"):
            tasks.append(Task(code="log_review", text=f"{r['code']}: the evidence contradicts itself", log_id=r["id"], session_id=r["session_id"]))
        for r in q.rows("SELECT l.id, l.code, t.plate, z.name AS zone, m.session_id, MAX(p.added_at) AS at FROM manifest_items i JOIN manifests m ON m.id = i.manifest_id JOIN sessions s ON s.id = m.session_id JOIN trucks t ON t.id = s.truck_id "
                        "JOIN logs l ON l.id = i.log_id JOIN faces f ON f.log_id = l.id JOIN scan_photos p ON p.id = f.scan_photo_id JOIN scans c ON c.id = p.scan_id JOIN zones z ON z.id = c.zone_id "
                        "WHERE i.active = 1 AND c.kind = 'ground' AND p.state = 'read' AND p.too_old = 0 AND p.added_at > m.issued_at GROUP BY l.id, l.code, t.plate, z.name, m.session_id ORDER BY l.id LIMIT 20"):
            tasks.append(Task(code="gone_but_seen", text=f"{r['code']} left on {r['plate']}, but was seen in {r['zone']} on {local_time(r['at'])[:10]}", log_id=r["id"], session_id=r["session_id"]))
        for r in q.rows("SELECT s.id, t.plate, s.reason FROM sessions s JOIN trucks t ON t.id = s.truck_id WHERE s.status = 'held' ORDER BY s.id"):
            tasks.append(Task(code="loading_held", text=f"{r['plate']} is held: {r['reason']}", session_id=r["id"]))
        for r in q.rows("SELECT s.id, t.plate, COUNT(DISTINCT COALESCE(f.same_as, f.id)) AS n FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id JOIN scans c ON c.id = p.scan_id JOIN sessions s ON s.id = c.session_id JOIN trucks t ON t.id = s.truck_id "
                        "WHERE c.kind = 'truck' AND p.state = 'read' AND s.status IN ('open', 'held') AND f.decision = 'none' AND f.state <> 'accepted' GROUP BY s.id, t.plate ORDER BY s.id"):
            tasks.append(Task(code="faces_open", text=f"{r['plate']}: {r['n']} log {'end' if r['n'] == 1 else 'ends'} to check", count=r["n"], session_id=r["id"]))
        for r in q.rows("SELECT c.session_id, t.plate, COUNT(*) AS n FROM scan_photos p JOIN scans c ON c.id = p.scan_id LEFT JOIN sessions s ON s.id = c.session_id LEFT JOIN trucks t ON t.id = s.truck_id WHERE p.state = 'failed' AND (s.id IS NULL OR s.status IN ('open', 'held')) GROUP BY c.session_id, t.plate"):
            tasks.append(Task(code="photo_failed", text=f"{r['plate'] or 'Ground'}: {r['n']} {'photo' if r['n'] == 1 else 'photos'} could not be read", count=r["n"], session_id=r["session_id"]))
        weak = q.value("SELECT COUNT(*) FROM logs l WHERE l.status = 'available' AND (SELECT COUNT(DISTINCT f.log_end) FROM fingerprints f WHERE f.log_id = l.id AND f.surface = 'end' AND f.retired_at IS NULL AND f.quality LIKE ?) < 2", '%"good":true%')
        if weak:
            tasks.append(Task(code="weak_face", text=f"{weak} {'log has' if weak == 1 else 'logs have'} no good photo of both ends, so a truck photo may not recognise {'it' if weak == 1 else 'them'}", count=weak))
        yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        old = q.value("SELECT COUNT(*) FROM logs WHERE status = 'incomplete' AND created_at < ?", yesterday)
        if old:
            tasks.append(Task(code="unfinished", text=f"{old} {'registration was' if old == 1 else 'registrations were'} started more than a day ago and never finished", count=old))
        return tasks

    def activity(self, most: int = 12) -> list[Activity]:
        """What happened last, in words."""
        with self._db.read() as q:
            rows = q.rows("SELECT a.*, l.code, l.id AS log_id, s.id AS session_id, t.plate FROM audit a LEFT JOIN logs l ON a.subject = 'log' AND l.id = a.subject_id "
                          "LEFT JOIN sessions s ON a.subject = 'session' AND s.id = a.subject_id LEFT JOIN trucks t ON t.id = s.truck_id WHERE a.subject IN ('log', 'session') AND a.action <> 'log started' ORDER BY a.id DESC LIMIT ?", most)
        return [Activity(at=r["at"], by=r["by_name"], text=f"{r['code'] or r['plate']} {self._words(r)}", log_id=r["log_id"], session_id=r["session_id"]) for r in rows]

    @staticmethod
    def _words(row: Row) -> str:
        return row["action"].removeprefix("loading ") if row["session_id"] else row["action"]

    def left_today(self) -> dict[str, float]:
        midnight = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).isoformat()
        with self._db.read() as q:
            rows = q.rows("SELECT m.body FROM manifests m WHERE m.state = 'issued' AND m.issued_at >= ?", midnight)
            registered = q.one("SELECT COUNT(*) AS logs, COALESCE(SUM(cft), 0) AS cft FROM logs WHERE registered_at >= ? AND status <> 'void'", midnight) or {"logs": 0, "cft": 0}
        manifests = [Manifest.model_validate_json(row["body"]) for row in rows]
        return {"trucks": len(manifests), "logs": sum(len(m.lines) for m in manifests), "cft": sum(line.cft for m in manifests for line in m.lines), "registered": registered["logs"], "registered_cft": registered["cft"]}


__all__ = ["GONE", "Report", "Reports", "manifest_report", "manifest_tally", "manifest_xlsx", "to_csv", "to_xlsx"]
