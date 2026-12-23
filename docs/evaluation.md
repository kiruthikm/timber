# Baseline evaluation summary

[← Back to the README](../README.md)

> **A dated snapshot.** These figures come from the first local evaluation, before the later rear-audit passes (see [rear-audit.md](rear-audit.md) for what changed since). Counts and test totals here are not current.

Observed results on the current local CPU (`torch` CPU, `mode=zero_shot`, `conf_threshold=0.20`) evaluation (`data/outputs/eval/reports/eval_summary.md`) and test suite:

- **Automated Tests**: `364` tests passing across `tests/` (`pytest -v`).
- **Rear-View Log Stack Audit** (`RearAuditPipeline` with CLAHE dark-log recovery and missed-log rescue; logs on the truck floor are not counted):
  - `20261212_133119.jpg`: `47` logs, `235.88 px` median, `1` thin
  - `20261212_133120.jpg`: `48` logs, `239.21 px` median, `2` thin
  - `20261212_133121.jpg`: `48` logs, `246.71 px` median, `5` thin
  - Against the 8 hand-checked records for these photos (`scripts/eval_rear_corrections.py`, stack logs only): `383` of `383` confirmed logs found, all `10` hand-added logs found (the rescue pass recovers the faint ones, including the dark log half-hidden behind the floor logs that was added by hand in three saves), and `1` circle the check did not confirm (that same dark log, in the one save of the photo where it was not marked by hand). Before the rescue pass the three photos gave `46`/`47`/`46` stack logs and none of the four faint ones were found.
- **Yard Tag Reader** (`scripts/run_tag_reader.py` on `20261212_133406.jpg`): `10` of `10` yellow circular tags detected and all `10` numbers read correctly; `9` painted-ID crops.
- **Video Loading Evaluation** (`1,188` sampled frames across all `6` raw `.mp4` clips, `counting_mode=hybrid`):
  - Grapple ROI tracking and state transitions (`1`–`9` `CLEAR` events per clip) with handheld pan guarding (`1`–`26` `pan_paused_frames` on moving handheld clips; `0` on steady `20261212_132318.mp4`).
  - Zero-shot `yolov8s-worldv2.pt` scored weathered stacked timber logs below `0.20` (`0` bed logs logged across the 6 clips; 9-image sweep yielded `timber` detection on `1/9` frames at `0.10`/`0.05`), motivating fine-tuning `yolo11s-seg.pt` (`model.mode: custom`) on the exported `294`-image (`178` train / `116` val, `1` occluded skipped, `362` draft polygons) dataset in `data/dataset/`.
