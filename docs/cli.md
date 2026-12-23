# Command-line workflows

[← Back to the README](../README.md)

Scripts under `scripts/` for running the pipelines, preparing data, training and scoring.

## Prototype Run (Rear Audit + Video Loading)

```bash
python scripts/run_prototype.py \
  --config config/settings.yaml \
  --rear-image data/raw/20261212_133121.jpg \
  --video data/raw/20261212_132807.mp4
```

Key flags:
- `--all-videos` to process all `.mp4` / `.mov` / `.avi` files in `paths.raw_dir`
- `--roi-profile` (`landscape_side`, `portrait_side`, `overhead`) and `--max-seconds`
- `--skip-video`, `--skip-rear`, `--output-dir`

## Keyframe Extraction

Sample `.mp4`, `.mov`, and `.avi` clips at a fixed FPS into `data/keyframes/<video_stem>/frame_000001.jpg`:

```bash
python scripts/extract_keyframes.py --raw-dir data/raw --out-dir data/keyframes --fps 1.0
```

Optional cap per video: `--max-frames-per-video N`.

## Dataset Preparation & Draft Prelabeling

Build a `YOLOv11-seg` dataset (`images/{train,val}`, `labels/{train,val}`, `data.yaml` with `0: timber`, `1: grapple`, `2: rear_log_end`, and `dataset_manifest.json`) with burst/session timestamp grouping so near-identical burst shots and frames from the same video never leak across splits:

```bash
python scripts/prepare_dataset.py --prelabel --skip-occluded
```

Key flags:
- `--burst-window-sec` (default `120.0`), `--val-ratio` (default `0.2`), `--seed` (default `42`)
- `--val-videos` / `--val-raw-images` for explicit validation splits, `--no-raw-images`, `--max-frames-per-clip`
- `--skip-occluded` with `--min-sharpness` (default `900.0`, 4x4 block median Laplacian variance)
- `--prelabel-conf` (uses `model.conf_threshold` when omitted), `--timber-prelabel-conf` (default `0.06` in `zero_shot` mode), `--rear-stems`

## Fine-Tuning Custom `YOLOv11s-seg`

After reviewing and refining labels in `data/dataset/` (e.g., via CVAT or Roboflow), train `yolo11s-seg.pt` and export `models/best.pt`:

```bash
python scripts/train_yolo_seg.py \
  --data data/dataset/data.yaml \
  --model yolo11s-seg.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 16 \
  --device auto \
  --output models/best.pt
```

Additional flags: `--project`, `--name`, `--patience`, `--workers`. Once trained, set `model.mode: custom` in `config/settings.yaml`.

## Training the Video Counter (logs in the grapple)

The zero-shot model finds no logs in the yard clips, so video counts stay `0` until a model is trained. `data/video_dataset/` (local, not in git) holds 87 frames from the six clips: class `timber` marks only the logs held by the grapple, `grapple` is a box around the grapple. Bed and yard logs are deliberately left unmarked.

1. Check the draft labels (changes are saved as you move between pictures):

   ```bash
   python scripts/review_labels.py data/video_dataset
   ```

2. Train. With a GPU (or Google Colab), zip `data/video_dataset` and use the commands below. Without one, the nano model is small enough for an 8 GB CPU-only computer: about 70 seconds per epoch at 800 px with batch 4, so 80 epochs take roughly 1.5 hours. Close the browser and other heavy programs first, since free memory is tight.

   ```bash
   python scripts/train_yolo_seg.py --data data/video_dataset/data.yaml --model yolo11n-seg.pt \
     --epochs 80 --imgsz 800 --batch 4 --device cpu --workers 0 --patience 25 --name video_counter
   ```

   That writes `models/best.pt` directly, so skip the copy step below. For a GPU:

   ```bash
   pip install ultralytics
   unzip video_dataset.zip
   yolo segment train model=yolo11s-seg.pt data=video_dataset/data.yaml imgsz=960 epochs=100 batch=8 patience=20
   ```

3. Copy the resulting `runs/segment/train*/weights/best.pt` to `models/best.pt`. The shipped `config/settings.yaml` already uses it for videos:

   ```yaml
   video:
     detector_mode: custom       # videos and live streams use models/best.pt
     counting_mode: grapple_drop
   ```

   Leave `model.mode: zero_shot` so rear photos keep their model (the trained one has no rear-log-end class). Set `video.detector_mode: null` to run everything on `model.mode`.

A load is counted when the grapple leaves the truck-bed ROI, or at the end of the video if the grapple was last seen empty. If a video has no completed load at all, the biggest load seen in the grapple is counted as a fallback, even if it was still in the air, and the report marks `fallback_used`. A model without a `rear_log_end` class leaves rear-photo counting on shape-finding, as before.

This is a small dataset from one site and one day, so expect to add footage and retrain. Test the trained model on clips it has not seen before relying on its counts.

**Measuring it honestly**: the validation frames of this dataset are not independent of the training frames (clips filmed within two minutes of each other show the same scene, and each validation frame has such a neighbour in training; `python scripts/split_video_dataset.py --audit` lists them), and `models/best.pt` was trained on frames of five of the six clips, so neither the mAP nor a count on these clips says how well it counts a scene it has not seen. `docs/video_counter_validation.md` is the way to get a real number: hand-count the lifts of each clip into `data/video_truth.csv` (`python scripts/score_video_counts.py --template data/video_truth.csv` writes the empty sheet), build folds that each hold out a whole recording group (`python scripts/split_video_dataset.py`), train each fold with its own `--output`, score it on its held-out clips (`python scripts/score_video_counts.py --weights ... --clips ... --label fold_1`) and pool the folds (`--combine fold_1 fold_2 fold_3`). The score splits the error into wrong log counts inside real lifts, lifts that were not there, and lifts the camera missed. The scripts are tested on made-up data only; no hand counts or fold models exist yet.

## Yard Log Tag & Painted-ID Reader

Detect yellow circular `SUN` tags, parent log end-face regions, and painted white-ID crops:

```bash
python scripts/run_tag_reader.py --image data/raw/20261212_133406.jpg
```

Flags: `--config`, `--image`, `--output-dir`, `--session-id`, `--min-circularity` (default `0.45`).

## Full-Corpus Evaluation

Run rear audits, all raw videos (with automatic upright orientation -> `landscape_side` / `portrait_side` ROI mapping), zero-shot confidence sweep, and dataset summary into `<output-dir>/reports/eval_summary.{json,md}`:

```bash
python scripts/run_eval.py --output-dir data/outputs/eval
```

Flags: `--config`, `--roi-profile`, `--videos`, `--rear-images`, `--sweep-images`, `--sweep-confs` (default `0.20 0.10 0.05`), `--dataset-manifest`, `--max-seconds`, `--skip-videos`, `--skip-rear`, `--skip-sweep`.

## Scoring the Rear Audit Against Hand-Checked Counts

Every count saved from the demo page is stored in `data/outputs/corrections/`. This script re-runs the audit on the original photo of each record and reports how many of the logs you confirmed it now finds, how many of the logs you had to add by hand it now finds, and how many marks it makes that you did not confirm:

```bash
python scripts/eval_rear_corrections.py
```

Flags: `--config`, `--corrections-dir`, `--session` (score one record), `--with-model` (also run the detector model; off by default because the model finds nothing on these photos). The numbers are only as independent as the records: the pass was tuned on the same three photos, so treat them as a regression check, not as an accuracy estimate for new loads.

## Scoring the Rear Audit Against Tally Sheets (held out)

`config/held_out.json` lists scenes: a rear photo, that truck's hand tally sheet, and the truck body's width as the scale (read off the photo at several heights, so the scale carries a range). `scripts/eval_held_out.py` runs the audit on each photo, compares it with the sheet (`src/tally_compare.py`) and holds the result against the baseline recorded in the manifest.

```bash
python scripts/eval_held_out.py                      # run the full audit (loads the models) on every scene
python scripts/eval_held_out.py --no-model           # shape-finding only: quicker, less memory
python scripts/eval_held_out.py --report saved.json --scene NAME   # score a saved report instead of running the audit
python scripts/eval_held_out.py --write-baseline     # record this result as the bar to hold
```

It exits 0 when no scene is worse than its baseline, 1 when one is worse (or the audit refuses a photo), and 2 when no scene could be scored, so a machine without the files does not pass silently. A figure counts as worse only beyond a small slack (count error: any more; sorted sizes and noise: 1 to 1.5 points; cft: 2 points), which absorbs the run-to-run wobble of the shape finders.

Rules that keep it honest:

- **Check, never tune.** No threshold, rule or constant in `src/` may be chosen by looking at a scene's tally figures. A rule fitted to them would pass this check and say nothing about the next truck.
- **The hazy photo is only partly held out.** It was used while the audit was developed (the outer-edge search, the SAM check and the shrink rule were all looked at on it), so its count is not a test on an unseen scene; the manifest says so (`photo_used_in_development`) and every run prints it. What was never used is the tally: the sizes and the volume are an honest check. A full test needs a truck photographed and tallied after the work is finished, added as a new scene.
- **The baseline is "no worse than the day it was recorded"**, not an accuracy. On the hazy photo that day: count 54 of 54, sorted sizes 3.6% apart on average, the photo's sizes about 7.6% noisier per log than the tape's, cft 0.6% under the sheet (between 2.2% under and 2.0% over for the scale's own uncertainty; the 245 cm is the outside width of the body, read on the side walls, and the wider tailboard would give 6% under). The cft match is partly two errors cancelling (a median 3.6% too small, a spread too wide), so it is not evidence that the sizes are right.
- **One scene is one truck.** Add scenes as real photos and sheets arrive; the baseline is per scene.
