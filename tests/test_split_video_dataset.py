"""Verification tests for scripts/split_video_dataset.py (clip-group folds for the video counter)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from scripts import split_video_dataset as sv

# Start times of the sample clips: 131838+131916 and 132807+132832+132901 are filmed within two
# minutes of each other (the same scene), 132318 is alone.
CLIPS = ["131838", "131916", "132318", "132807", "132832", "132901"]
LANDSCAPE = {"131838", "131916", "132318"}


def _image(path: Path, portrait: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (64, 48, 3) if portrait else (48, 64, 3)
    assert cv2.imwrite(str(path), np.full(shape, 90, dtype=np.uint8))


def _dataset(
    root: Path,
    frames: dict[str, list[tuple[str, int]]],
    with_raw: bool = True,
    unlabeled: tuple[str, ...] = (),
) -> tuple[Path, Path]:
    """``frames`` maps a clip to ``(split, how many frames)`` pairs; each frame has a timber and a grapple."""
    dataset = root / "video_dataset"
    for clip, parts in frames.items():
        number = 0
        for split, count in parts:
            for _ in range(count):
                stem = f"{clip}_{number:03d}"
                number += 1
                _image(dataset / "images" / split / f"{stem}.jpg", portrait=clip not in LANDSCAPE)
                label = dataset / "labels" / split / f"{stem}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                if stem not in unlabeled:
                    label.write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n1 0.3 0.3 0.4 0.3 0.4 0.4\n", encoding="utf-8")
    (dataset / "data.yaml").write_text(
        yaml.safe_dump({"train": "images/train", "val": "images/val", "names": {0: "timber", 1: "grapple"}}),
        encoding="utf-8",
    )
    raw = root / "raw"
    raw.mkdir()
    if with_raw:
        for clip in CLIPS:
            (raw / f"20261212_{clip}.mp4").write_bytes(b"")
    return dataset, raw


def _sample(root: Path, **kwargs) -> tuple[Path, Path]:
    # Like the real dataset: 132807 has no labeled frames; the groups straddle the train/val split.
    return _dataset(
        root,
        {
            "131838": [("val", 3)],
            "131916": [("train", 2)],
            "132318": [("train", 4)],
            "132832": [("train", 2)],
            "132901": [("train", 3), ("val", 2)],
        },
        **kwargs,
    )


def test_clip_key_reads_the_time_of_day() -> None:
    assert sv.clip_key("131838_074.jpg") == "131838"
    assert sv.clip_key("20261212_131838.mp4") == "131838"
    assert sv.clip_key("131838") == "131838"
    with pytest.raises(ValueError):
        sv.clip_key("frame_12.jpg")


def test_groups_follow_the_recording_window(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for clip in CLIPS:
        (raw / f"20261212_{clip}.mp4").write_bytes(b"")
    groups, note = sv.group_clips(CLIPS, raw, 120.0)
    assert groups == [["131838", "131916"], ["132318"], ["132807", "132832", "132901"]]
    assert "raw clips" in note
    # Without the raw clips the time of day alone gives the same groups.
    groups, note = sv.group_clips(CLIPS, tmp_path / "nowhere", 120.0)
    assert groups == [["131838", "131916"], ["132318"], ["132807", "132832", "132901"]]
    assert "time of day" in note
    # A window of 0 puts every clip alone.
    groups, _ = sv.group_clips(CLIPS, raw, 0.0)
    assert all(len(group) == 1 for group in groups)


def test_audit_finds_groups_on_both_sides(tmp_path: Path) -> None:
    dataset, raw = _sample(tmp_path)
    frames, _ = sv.read_source(dataset)
    groups, _ = sv.group_clips(sorted({f.clip for f in frames}), raw, 120.0)
    problems = sv.audit_source_split(frames, groups, 120.0)
    assert len(problems) == 2
    assert "131838: 0 train / 3 val" in problems[0] and "131916: 2 train / 0 val" in problems[0]
    assert "132901: 3 train / 2 val" in problems[1]

    # A split that keeps each recording group on one side has nothing to report.
    clean_dataset, clean_raw = _dataset(
        tmp_path / "clean",
        {"131838": [("val", 2)], "131916": [("val", 2)], "132318": [("train", 2)]},
    )
    frames, _ = sv.read_source(clean_dataset)
    groups, _ = sv.group_clips(sorted({f.clip for f in frames}), clean_raw, 120.0)
    assert sv.audit_source_split(frames, groups, 120.0) == []


def test_default_folds_leave_one_group_out() -> None:
    groups = [["131838", "131916"], ["132318"], ["132807", "132832", "132901"]]
    folds = sv.plan_folds(groups)
    assert [f.val_clips for f in folds] == [["131838", "131916"], ["132318"], ["132807", "132832", "132901"]]
    for fold in folds:
        assert not set(fold.val_clips) & set(fold.train_clips)
        assert set(fold.val_clips) | set(fold.train_clips) == {c for g in groups for c in g}


def test_a_holdout_is_widened_to_its_whole_group() -> None:
    groups = [["131838", "131916"], ["132318"]]
    (fold,) = sv.plan_folds(groups, [["131838"]])
    assert fold.val_clips == ["131838", "131916"]
    assert fold.train_clips == ["132318"]
    assert "131916 held out too" in fold.notes[0]


def test_plan_folds_rejects_bad_requests() -> None:
    groups = [["131838", "131916"], ["132318"]]
    with pytest.raises(ValueError, match="Not in the dataset"):
        sv.plan_folds(groups, [["999999"]])
    with pytest.raises(ValueError, match="nothing to train on"):
        sv.plan_folds(groups, [["131838"], ["132318", "131838"]])
    with pytest.raises(ValueError, match="at least two"):
        sv.plan_folds([["131838"]])


def test_main_builds_folds_that_keep_each_group_whole(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset, raw = _sample(tmp_path)
    out = tmp_path / "folds"
    code = sv.main(["--dataset", str(dataset), "--raw-dir", str(raw), "--out-dir", str(out)])
    assert code == 0
    manifest = json.loads((out / "folds.json").read_text(encoding="utf-8"))
    assert [f["name"] for f in manifest["folds"]] == ["fold_1", "fold_2", "fold_3"]

    for fold in manifest["folds"]:
        root = out / fold["name"]
        train = {sv.clip_key(p.name) for p in (root / "images" / "train").iterdir()}
        val = {sv.clip_key(p.name) for p in (root / "images" / "val").iterdir()}
        assert train and val and not train & val
        assert train == set(fold["train_clips"]) and val == set(fold["val_clips"])
        # every image has its label file next to it, in the same split
        for split in ("train", "val"):
            images = {p.stem for p in (root / "images" / split).iterdir()}
            labels = {p.stem for p in (root / "labels" / split).iterdir()}
            assert images == labels
        data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
        assert data["names"] == {0: "timber", 1: "grapple"} and data["train"] == "images/train"

    fold_3 = manifest["folds"][2]
    assert fold_3["val_clips"] == ["132832", "132901"]
    assert fold_3["score_clips"] == ["132807", "132832", "132901"]  # the clip with no frames is scored too
    assert fold_3["val_frames"] == 7 and fold_3["val_instances"] == {"timber": 7, "grapple": 7}
    assert manifest["groups"] == [["131838", "131916"], ["132318"], ["132807", "132832", "132901"]]

    printed = capsys.readouterr().out
    assert "The dataset's own train/val split leaks" in printed
    assert "--output models/folds/fold_1.pt" in printed
    assert "--clips 132807 132832 132901 --label fold_3" in printed
    assert "fold_3 holds out only portrait clips" in printed


def test_main_holdout_option_and_audit_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset, raw = _sample(tmp_path)
    out = tmp_path / "folds"
    assert sv.main(["--dataset", str(dataset), "--raw-dir", str(raw), "--out-dir", str(out), "--audit"]) == 0
    assert not out.exists()

    assert sv.main(["--dataset", str(dataset), "--raw-dir", str(raw), "--out-dir", str(out), "--holdout", "132318"]) == 0
    manifest = json.loads((out / "folds.json").read_text(encoding="utf-8"))
    assert [f["val_clips"] for f in manifest["folds"]] == [["132318"]]
    capsys.readouterr()


def test_main_will_not_overwrite_folds_unless_forced(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset, raw = _sample(tmp_path)
    out = tmp_path / "folds"
    args = ["--dataset", str(dataset), "--raw-dir", str(raw), "--out-dir", str(out)]
    assert sv.main(args) == 0
    assert sv.main(args) == 1
    assert "use --force" in capsys.readouterr().err
    assert sv.main([*args, "--force"]) == 0

    stranger = tmp_path / "precious"
    stranger.mkdir()
    (stranger / "keep.txt").write_text("x", encoding="utf-8")
    assert sv.main(["--dataset", str(dataset), "--raw-dir", str(raw), "--out-dir", str(stranger), "--force"]) == 1
    assert (stranger / "keep.txt").exists()
    assert "was not made by this script" in capsys.readouterr().err


def test_a_frame_without_a_label_file_becomes_an_empty_label(tmp_path: Path) -> None:
    dataset, raw = _sample(tmp_path, unlabeled=("132318_001",))
    out = tmp_path / "folds"
    assert sv.main(["--dataset", str(dataset), "--raw-dir", str(raw), "--out-dir", str(out)]) == 0
    empty = out / "fold_2" / "labels" / "val" / "132318_001.txt"
    assert empty.exists() and empty.read_text(encoding="utf-8") == ""


def test_main_reports_a_missing_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert sv.main(["--dataset", str(tmp_path / "none"), "--out-dir", str(tmp_path / "o")]) == 1
    assert "Cannot split" in capsys.readouterr().err
