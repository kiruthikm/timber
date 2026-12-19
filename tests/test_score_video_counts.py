"""Verification tests for scripts/score_video_counts.py (the truth sheet and the camera-count scorer)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import score_video_counts as sc


def _sheet(path: Path, rows: str) -> Path:
    path.write_text("clip,lift,logs,at_sec,note\n" + rows, encoding="utf-8")
    return path


def _truth(tmp_path: Path, rows: str) -> sc.Truth:
    return sc.read_truth_csv(_sheet(tmp_path / "truth.csv", rows))


def _report(lifts: list[tuple[float, int]], **meta: Any) -> dict[str, Any]:
    """A video report as the pipeline writes it: one log record per counted log."""
    logs = [{"log_id": i, "drop_timestamp": at} for i, (at, n) in enumerate(lifts) for _ in range(n)]
    return {"total_count": len(logs), "logs": logs, "metadata": meta}


# --------------------------------------------------------------------------------------------
# The truth sheet
# --------------------------------------------------------------------------------------------
def test_truth_sheet_reads_lifts_totals_and_pending_clips(tmp_path: Path) -> None:
    truth = _truth(
        tmp_path,
        "20261212_131838,1,6,12.5,\n"
        "20261212_131838,2,5,24,one log went back on the pile\n"
        "131916,,9,,watched twice\n"
        "20261212_132807,,0,,nothing loaded\n"
        "20261212_132318,,,,\n",
    )
    first = truth.clips["131838"]
    assert [(lift.index, lift.logs, lift.at_sec) for lift in first.lifts] == [(1, 6, 12.5), (2, 5, 24.0)]
    assert first.true_total == 11 and first.true_lifts == 2 and first.lift_level
    assert first.note == "one log went back on the pile"

    total_only = truth.clips["131916"]
    assert total_only.true_total == 9 and total_only.true_lifts is None and not total_only.lift_level

    empty = truth.clips["132807"]
    assert empty.true_total == 0 and empty.true_lifts == 0 and empty.lift_level

    assert truth.pending == ["132318"]  # listed, but nobody has counted it yet


def test_a_total_row_must_match_its_lifts(tmp_path: Path) -> None:
    ok = _truth(tmp_path, "131838,1,6,,\n131838,2,5,,\n131838,,11,,\n")
    assert ok.clips["131838"].true_total == 11
    with pytest.raises(ValueError, match="add up to 11"):
        _truth(tmp_path, "131838,1,6,,\n131838,2,5,,\n131838,,12,,\n")


@pytest.mark.parametrize(
    "rows, message",
    [
        ("131838,1,6,,\n131838,1,5,,\n", "listed twice"),
        ("131838,1,6,10,\n131838,2,5,,\n", "every lift or for none"),
        ("131838,1,6,30,\n131838,2,5,10,\n", "must increase"),
        ("131838,1,0,,\n", "at least one log"),
        ("131838,0,4,,\n", "start at 1"),
        ("131838,1,-2,,\n", "not negative"),
        ("131838,1,,,\n", "logs must be a number"),
        ("131838,,4,,\n131838,,4,,\n", "two total rows"),
        ("131838,,4,9,\n", "no time"),
        ("clip-a,1,4,,\n", "No six-digit"),
        ("131838,one,4,,\n", "invalid literal"),
        (",1,4,,\n", "clip is empty"),
    ],
)
def test_bad_rows_are_refused_with_a_reason(tmp_path: Path, rows: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _truth(tmp_path, rows)


def test_the_sheet_needs_its_columns(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    path.write_text("clip,logs\n131838,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs the columns"):
        sc.read_truth_csv(path)


def test_template_lists_every_raw_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("20261212_131838.mp4", "20261212_132807.mp4", "notes.txt", "20261212_133119.jpg"):
        (raw / name).write_bytes(b"")
    monkeypatch.setattr(sc, "probe_clip", lambda path: (30.4, 1920, 1080) if "131838" in path.name else (7.0, 1080, 1920))
    text = sc.template_text(raw)
    lines = text.splitlines()
    assert lines[0] == "clip,lift,logs,at_sec,note"
    assert len(lines) == 3
    assert lines[1].startswith("20261212_131838,,,,") and "30 s, landscape 1920x1080" in lines[1]
    assert "portrait 1080x1920" in lines[2]
    # An empty template counts nothing, and a clip the file names is listed as pending.
    path = tmp_path / "truth.csv"
    path.write_text(text, encoding="utf-8")
    assert sc.read_truth_csv(path).pending == ["131838", "132807"]


# --------------------------------------------------------------------------------------------
# What the camera counted, and how it is scored
# --------------------------------------------------------------------------------------------
def test_counted_lifts_are_the_logs_grouped_by_moment() -> None:
    counted = sc.counted_from_report(
        _report([(24.5, 3), (15.4, 4)], fallback_used=True, fallback_reason="eof", pan_paused_frames=5, detector_mode="custom")
    )
    assert counted.total == 7
    assert [(lift.at_sec, lift.logs) for lift in counted.lifts] == [(15.4, 4), (24.5, 3)]
    assert counted.fallback_used and counted.pan_paused_frames == 5 and counted.detector_mode == "custom"
    assert sc.counted_from_report(_report([])).lifts == []


def test_matching_pairs_lifts_that_are_close_in_time() -> None:
    assert sc.match_in_time([10, 30], [11, 29], 3) == [(0, 0), (1, 1)]
    assert sc.match_in_time([10, 30], [30], 3) == [(1, 0)]  # the first lift was missed
    assert sc.match_in_time([10], [2, 11, 40], 3) == [(0, 1)]  # extra lifts either side
    assert sc.match_in_time([10, 14], [12], 3) == [(0, 0)]  # one counted lift cannot match two
    assert sc.match_in_time([10], [20], 3) == []
    assert sc.match_in_time([], [5], 3) == [] and sc.match_in_time([5], [], 3) == []


def _truth_clip(tmp_path: Path, rows: str, clip: str = "131838") -> sc.ClipTruth:
    return _truth(tmp_path, rows).clips[clip]


def test_a_perfect_clip_scores_zero(tmp_path: Path) -> None:
    truth = _truth_clip(tmp_path, "131838,1,6,12,\n131838,2,5,24,\n")
    row = sc.score_clip(truth, sc.counted_from_report(_report([(13.5, 6), (25.0, 5)])), 6.0)
    assert row["difference"] == 0 and row["true_total"] == 11 and row["counted_lifts"] == 2
    assert [m["counted_logs"] - m["true_logs"] for m in row["matched"]] == [0, 0]
    assert row["missed"] == [] and row["false_lifts"] == []
    assert (row["from_log_counts"], row["from_missed_lifts"], row["from_false_lifts"]) == (0, 0, 0)
    assert row["flags"] == []


def test_error_is_split_into_its_three_causes(tmp_path: Path) -> None:
    # Real: 6 logs at 12 s, 5 at 24 s, 4 at 60 s.  Camera: 9 for the first (stacked masks), nothing
    # near 24 s, 4 at 60 s, and an invented 3 at 80 s.
    truth = _truth_clip(tmp_path, "131838,1,6,12,\n131838,2,5,24,\n131838,3,4,60,\n")
    row = sc.score_clip(truth, sc.counted_from_report(_report([(13.0, 9), (61.0, 4), (80.0, 3)])), 6.0)
    assert (row["true_total"], row["counted_total"], row["difference"]) == (15, 16, 1)
    assert row["from_log_counts"] == 3
    assert row["from_missed_lifts"] == -5
    assert row["from_false_lifts"] == 3
    assert row["from_log_counts"] + row["from_missed_lifts"] + row["from_false_lifts"] == row["difference"]
    assert [m["lift"] for m in row["matched"]] == [1, 3]
    assert [m["lift"] for m in row["missed"]] == [2]
    assert [f["counted_at"] for f in row["false_lifts"]] == [80.0]


def test_a_clip_with_only_a_total_is_scored_on_the_total(tmp_path: Path) -> None:
    truth = _truth_clip(tmp_path, "131916,,9,,\n", clip="131916")
    row = sc.score_clip(truth, sc.counted_from_report(_report([(5.0, 7), (30.0, 4)])), 6.0)
    assert row["difference"] == 2 and row["true_lifts"] is None
    assert not row["lift_level"] and row["matched"] == [] and row["from_log_counts"] is None
    assert "total only" in row["flags"][0]


def test_a_clip_with_nothing_loaded_counts_every_lift_as_extra(tmp_path: Path) -> None:
    truth = _truth_clip(tmp_path, "132807,,0,,\n", clip="132807")
    row = sc.score_clip(truth, sc.counted_from_report(_report([(3.0, 2)])), 6.0)
    assert row["lift_level"] and row["difference"] == 2
    assert row["from_false_lifts"] == 2 and row["missed"] == []
    quiet = sc.score_clip(truth, sc.counted_from_report(_report([])), 6.0)
    assert quiet["difference"] == 0 and quiet["false_lifts"] == []


def test_fallback_and_panning_are_flagged(tmp_path: Path) -> None:
    truth = _truth_clip(tmp_path, "131838,1,6,12,\n")
    counted = sc.counted_from_report(
        _report([(12.0, 6)], fallback_used=True, fallback_reason="video_ended_after_grapple_let_go", pan_paused_frames=8)
    )
    flags = sc.score_clip(truth, counted, 6.0)["flags"]
    assert any("fallback count (video_ended_after_grapple_let_go)" in f for f in flags)
    assert any("camera panned" in f for f in flags)


def test_a_clip_with_no_counts_cannot_be_scored() -> None:
    with pytest.raises(ValueError, match="no counts"):
        sc.score_clip(sc.ClipTruth(clip="131838", name="131838"), sc.CountedClip(total=3, lifts=[]), 6.0)


def test_summary_pools_the_clips(tmp_path: Path) -> None:
    truth = _truth(
        tmp_path,
        "131838,1,6,12,\n131838,2,5,24,\n132318,1,8,10,\n131916,,9,,\n",
    )
    rows = [
        sc.score_clip(truth.clips["131838"], sc.counted_from_report(_report([(12.0, 6), (24.0, 4)])), 6.0),
        sc.score_clip(truth.clips["132318"], sc.counted_from_report(_report([(10.0, 8), (50.0, 2)])), 6.0),
        sc.score_clip(truth.clips["131916"], sc.counted_from_report(_report([(5.0, 11)])), 6.0),
    ]
    s = sc.summarize(rows)
    assert (s["clips"], s["true_total"], s["counted_total"], s["difference"]) == (3, 28, 31, 3)
    assert s["difference_pct"] == 10.7
    assert s["mean_abs_error_logs"] == pytest.approx((1 + 2 + 2) / 3, abs=0.01)
    assert (s["clips_exact"], s["clips_within_one"]) == (0, 1)
    assert s["lift_level_clips"] == 2 and s["true_lifts"] == 3 and s["counted_lifts"] == 4
    assert (s["matched_lifts"], s["lifts_exact"], s["lifts_within_one"]) == (3, 2, 3)
    assert (s["missed_lifts"], s["false_lifts"]) == (0, 1)
    assert s["from_log_counts"] == -1 and s["from_false_lifts"] == 2 and s["from_missed_lifts"] == 0

    text = "\n".join(sc.format_report(rows, s, 6.0))
    assert "131838" in text and "EXTRA lift at 50.0 s" in text and "only their totals are scored" in text


# --------------------------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------------------------
@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path]:
    raw = tmp_path / "raw"
    raw.mkdir()
    for clip in ("131838", "132318"):
        (raw / f"20261212_{clip}.mp4").write_bytes(b"")
    truth = _sheet(
        tmp_path / "truth.csv",
        "20261212_131838,1,6,12,\n20261212_131838,2,5,24,\n20261212_132318,1,8,10,\n",
    )
    return {"raw": raw, "truth": truth, "out": tmp_path / "scores", "root": tmp_path}


def _fake_run(calls: list[dict[str, Any]]):
    def run(config: Any, videos: dict[str, Path], label: str, out_dir: Path, roi_profile: str, reuse: bool):
        calls.append({"videos": sorted(videos), "label": label, "weights": config.model.custom_weights_path,
                      "mode": config.video.detector_mode, "roi": roi_profile, "reuse": reuse})
        canned = {"131838": [(13.0, 6), (25.0, 5)], "132318": [(11.0, 9)]}
        return {key: _report(canned[key], detector_mode="custom") for key in videos}

    return run


def test_scoring_writes_a_score_file(workspace: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
                                     capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(sc, "run_clips", _fake_run(calls))
    fold_weights = workspace["root"] / "fold_1.pt"
    fold_weights.write_bytes(b"")
    code = sc.main([
        "--truth", str(workspace["truth"]), "--raw-dir", str(workspace["raw"]), "--out-root", str(workspace["out"]),
        "--weights", str(fold_weights), "--label", "fold_1", "--roi-profile", "configured",
    ])
    assert code == 0
    assert calls == [{"videos": ["131838", "132318"], "label": "fold_1", "weights": str(fold_weights),
                      "mode": "custom", "roi": "configured", "reuse": False}]
    saved = json.loads((workspace["out"] / "fold_1" / "score.json").read_text(encoding="utf-8"))
    assert saved["in_sample"] is False and saved["label"] == "fold_1"
    assert [c["clip"] for c in saved["clips"]] == ["131838", "132318"]
    assert saved["summary"]["true_total"] == 19 and saved["summary"]["counted_total"] == 20
    out = capsys.readouterr().out
    assert "trained on frames of these clips" not in out and "lift by lift" in out


def test_the_configured_model_is_marked_as_in_sample(workspace: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sc, "run_clips", _fake_run([]))
    code = sc.main([
        "--truth", str(workspace["truth"]), "--raw-dir", str(workspace["raw"]), "--out-root", str(workspace["out"]),
        "--clips", "20261212_131838",
    ])
    assert code == 0
    assert "ceiling, not an accuracy" in capsys.readouterr().out
    saved = json.loads((workspace["out"] / "current" / "score.json").read_text(encoding="utf-8"))
    assert saved["in_sample"] is True and [c["clip"] for c in saved["clips"]] == ["131838"]


def test_bad_requests_are_reported(workspace: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sc, "run_clips", _fake_run([]))
    base = ["--truth", str(workspace["truth"]), "--raw-dir", str(workspace["raw"]), "--out-root", str(workspace["out"])]
    assert sc.main([*base, "--clips", "999999"]) == 1
    assert "No counts" in capsys.readouterr().err
    assert sc.main([*base, "--weights", str(workspace["root"] / "missing.pt")]) == 1
    assert "Weights not found" in capsys.readouterr().err
    assert sc.main(["--truth", str(workspace["root"] / "none.csv"), "--raw-dir", str(workspace["raw"])]) == 1
    assert "Cannot score" in capsys.readouterr().err

    empty = _sheet(workspace["root"] / "empty.csv", "131838,,,,\n")
    assert sc.main(["--truth", str(empty), "--raw-dir", str(workspace["raw"])]) == 1
    assert "no counted clips" in capsys.readouterr().err


def test_a_clip_without_a_video_is_reported(workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    sheet = _sheet(workspace["root"] / "t.csv", "20261212_135959,1,4,5,\n")
    assert sc.main(["--truth", str(sheet), "--raw-dir", str(workspace["raw"])]) == 1
    assert "No video for clip 135959" in capsys.readouterr().err


def test_template_flag_writes_but_never_overwrites(workspace: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sc, "probe_clip", lambda path: (10.0, 1920, 1080))
    target = workspace["root"] / "sheets" / "video_truth.csv"
    assert sc.main(["--template", str(target), "--raw-dir", str(workspace["raw"])]) == 0
    assert target.read_text(encoding="utf-8").startswith("clip,lift,logs,at_sec,note")
    target.write_text("mine", encoding="utf-8")
    assert sc.main(["--template", str(target), "--raw-dir", str(workspace["raw"])]) == 1
    assert target.read_text(encoding="utf-8") == "mine"
    capsys.readouterr()
    assert sc.main(["--template", "--raw-dir", str(workspace["raw"])]) == 0
    assert capsys.readouterr().out.startswith("clip,lift,logs,at_sec,note")


def test_combine_pools_the_folds(workspace: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sc, "run_clips", _fake_run([]))
    base = ["--truth", str(workspace["truth"]), "--raw-dir", str(workspace["raw"]), "--out-root", str(workspace["out"])]
    weights = workspace["root"] / "w.pt"
    weights.write_bytes(b"")
    assert sc.main([*base, "--weights", str(weights), "--clips", "131838", "--label", "fold_1"]) == 0
    assert sc.main([*base, "--weights", str(weights), "--clips", "132318", "--label", "fold_2"]) == 0
    capsys.readouterr()

    assert sc.main(["--combine", "fold_1", "fold_2", "--out-root", str(workspace["out"])]) == 0
    out = capsys.readouterr().out
    assert "2 clip(s): 19 logs counted by hand, 20 by the camera" in out

    assert sc.main(["--combine", "fold_1", "fold_1", "--out-root", str(workspace["out"])]) == 1
    assert "more than one fold" in capsys.readouterr().err
    assert sc.main(["--combine", "fold_9", "--out-root", str(workspace["out"])]) == 1
    assert "score that fold first" in capsys.readouterr().err
