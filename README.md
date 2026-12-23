# Timber Loading Check

Computer vision and a small web service for checking timber trucks: **count the logs and work out the volume (cft) from a phone photo of the load**, count each lift from a fixed bay camera, and read the tags on yard logs.

[![CI](https://github.com/kiruthikm/timber/actions/workflows/ci.yml/badge.svg)](https://github.com/kiruthikm/timber/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-CPU%20%2B%20GPU-2496ED?logo=docker&logoColor=white)

<p align="center">
  <img src="docs/images/rear-audit-page.png" alt="The rear photo page: 54 logs marked on a loaded truck, with the count, thin logs and cft above the photo" width="760">
  <br>
  <sub>The rear photo page. Every mark can be corrected by hand before the count is saved.</sub>
</p>

> **Status: working prototype.** Counts are drafts for a person to check, not final figures. How far each number can be trusted is set out in [What has been measured](#what-has-been-measured).

## Contents

[What it does](#what-it-does) · [How it works](#how-it-works) · [What has been measured](#what-has-been-measured) · [Quickstart](#quickstart) · [The web page](#the-web-page) · [API](#api) · [Scripts](#scripts) · [Configuration](#configuration) · [Project layout](#project-layout) · [Documentation](#documentation) · [Tests and CI](#tests-and-ci)

## What it does

| | Input | Output |
| --- | --- | --- |
| **Rear photo audit** | A phone photo of the loaded truck from behind, cut ends facing the camera | Log count, each log's diameter, thin-log flags, volume in cft, an Excel tally sheet, retake checks (blur, too dark, stack cut off, side view) |
| **Bay camera counter** | A video file or a live `rtsp://` / `http://` stream of the loading bay | Logs counted per grapple lift, length and diameter per log, outlier flags (`SHORT`, `THIN`) |
| **Truck loads** | The camera count and a phone photo for each round of loading (a "set") | Per-set comparison of the two counts, new logs matched between photos, sizes checked across photos |
| **Tally check** | The team's tape tally sheet (`.xlsx` or `.csv`) and a photo's logs | How the photo's count, size spread, median log and volume compare with the sheet |
| **Yard tag reader** | A photo of yard logs with yellow `SUN` tags | Tag numbers and painted-ID crops |

Logs lying on the truck floor are not part of the load, so they are not counted (`rear_audit.count_floor_logs: false`).

## How it works

```mermaid
flowchart LR
    A1["Rear photo"] --> B1["Rear audit<br/>shape-finding + SAM check"] --> C1["Annotated photo · count<br/>diameters · cft · Excel tally sheet"]
    A2["Bay camera<br/>video or live stream"] --> B2["Video counter<br/>fine-tuned YOLO11-seg"] --> C2["Annotated video<br/>count · sizes"]
    A3["Yard photo<br/>tagged logs"] --> B3["Tag reader<br/>colour, shape, OCR"] --> C3["Tag numbers<br/>and crops"]
```

- **Rear audit.** The zero-shot model finds no log ends in the sample photos, so the count comes from shape-finding (Hough circles, CLAHE dark-log recovery, contour fallback). Later passes then refine each circle onto its log's rim, rescue missed edge logs, drop circles that are not on the stack, vote across three copies of the photo, and check the result with SAM. The pass-by-pass notes, with the numbers behind every limit, are in [docs/rear-audit.md](docs/rear-audit.md).
- **Truck loads.** For each set of a truck, the bay camera's count and a phone photo's count are compared and a set whose counts differ is flagged ([docs/architecture.md](docs/architecture.md)).
- **Volume.** Each log is worked out from its own diameter with the quarter-girth (Hoppus) rule, `(π · d / 4)² · length`. The scale comes from a printed reference board, a fixed camera setting, or a line drawn on the photo.
- **Video counter.** A state machine (`IDLE → LOADING → CLEAR`) watches the grapple enter and leave the truck-bed zone and counts the logs it sets down. See [docs/architecture.md](docs/architecture.md).

## What has been measured

Every figure below comes from very few scenes. Read the last column before quoting a number.

| Area | Result | How far to trust it |
| --- | --- | --- |
| Rear audit, three sample photos of one load | 48 / 48 / 48 logs; 671 of 672 logs in the hand-checked saves found | Limits were set on these same photos |
| Rear audit against a real tape tally, one truck | Count 54 = 54; median log 27.9 cm against 29.0 cm (−3.6%); volume 360.9 against 363.1 cft (−0.6%) | The photo was used while the audit was built, so the count is not an unseen test. The tally was never used for tuning, so sizes and volume are a fair check, but the volume match is partly two errors cancelling (see below). One truck, and the scale is read off the truck body to about ±2% |
| Yard tag reader, one photo | 10 of 10 tags found and read | A single photo |
| Video counter, trained model | Validation mask mAP50 0.86 | The validation set shares scenes with the training set, and no clip has a hand-counted total yet |

The chart shows the second row: the sizes of the 54 logs on the photo against the tape tally, each divided by its own group's median. They agree at the middle and the photo is wider at both ends (a spread of 13.7% against 11.3%). That extra spread adds about 7% to the volume, and a median that is 3.6% small takes about 7% off, so the near-perfect volume figure hides two real errors.

![Sorted log sizes of one photo against the tape tally](docs/images/photo-vs-tally.svg)

## Quickstart

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell; on Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/build_prompt_cache.py   # once, while online

uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/> for the page and <http://127.0.0.1:8000/docs> for the interactive API docs. There is no login, so do not expose the service to a network.

Docker (CPU) and Docker Compose (NVIDIA GPU), the disk and memory needed, and a new-computer checklist are in [docs/installation.md](docs/installation.md).

## The web page

One page, five tabs: **Rear stack photo**, **Truck loads**, **Yard tags photo**, **Loading video** and **Live camera**.

- Click a mark to remove it, click or drag to add one, then **Save checked count**. Corrections are saved under `data/outputs/corrections/`, with YOLO-seg training labels when every log has an outline.
- Set the scale with a reference board, a fixed-camera setting or a line drawn on the photo, and the page shows each log's diameter and cft and the **Tally sheet** as it will download.
- **Check against the team's tally sheet** compares the photo with the sheet for the same truck.
- A photo that is blurry, too dark, cut off or a side view is refused with the reason, so the truck can be photographed again while it is still there.

Everything the page does is described in [docs/demo-page.md](docs/demo-page.md).

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Device, precision and model mode |
| `POST` | `/analyze/rear-image` | Rear photo audit: count, diameters, thin flags, annotated image |
| `POST` | `/analyze/video` | Count a loading video |
| `POST` | `/analyze/stream` | Count a live `rtsp://` / `http://` stream for a set time |
| `POST` | `/analyze/tags` | Read yard tags |
| `POST` / `GET` | `/loads`, `/loads/{id}` | Start a truck load, then read it with its sets compared |
| `POST` | `/corrections/rear` | Save a hand-checked rear count |
| `POST` | `/export/rear-xlsx` | Download the logs as an Excel tally sheet |
| `POST` | `/compare/tally` | Compare a photo's logs with the team's tally sheet |

The full list, with inputs and example requests, is in [docs/api.md](docs/api.md).

```bash
curl -X POST http://127.0.0.1:8000/analyze/rear-image -F "file=@truck_rear.jpg"
```

## Scripts

| Script | What it does |
| --- | --- |
| `run_prototype.py` | Run the rear audit and the video counter from the command line |
| `run_tag_reader.py` | Read yard tags |
| `set_roi.py` | Click the truck-bay zone on a camera frame and print the config lines |
| `extract_keyframes.py`, `prepare_dataset.py`, `review_labels.py`, `train_yolo_seg.py` | Build a dataset from videos and fine-tune the model |
| `split_video_dataset.py`, `score_video_counts.py` | Split the video data by recording and score the counter against hand counts |
| `eval_rear_corrections.py`, `eval_held_out.py` | Score the rear audit against hand-checked counts and against real tally sheets |
| `calibrate_volume.py`, `study_report.py`, `make_reference_board.py` | Calibrate cft against tape-measured loads, report a study, print the ArUco reference board |
| `pilot_intake.py` | Send one pilot truck's videos, photos and hand counts into the system |
| `run_eval.py`, `build_prompt_cache.py` | Full-corpus evaluation; build the zero-shot prompt cache |

Usage for each is in [docs/cli.md](docs/cli.md).

## Configuration

All settings live in [`config/settings.yaml`](config/settings.yaml) and are validated by [`src/schemas.py`](src/schemas.py). The ones to know first:

| Setting | Meaning |
| --- | --- |
| `model.mode` | `zero_shot` (YOLO-World + SAM) or `custom` (`models/best.pt`), for photos |
| `video.detector_mode` | The model for videos; `custom` is the shipped setting |
| `video.counting_mode` | `hybrid` (default), `bed_delta` or `grapple_drop` |
| `video.roi_polygon_norm` | The fixed camera's truck-bay zone |
| `rear_audit.pixel_to_cm`, `rear_audit.log_length_m` | Scale and log length for a fixed camera |
| `rear_audit.count_floor_logs` | Count logs lying on the truck floor (off by default) |
| `loads.count_tolerance_logs`, `loads.count_tolerance_pct` | How far a set's camera and photo counts may differ before it is flagged |

Every setting is explained in [docs/configuration.md](docs/configuration.md).

## Project layout

```text
timber/
├── src/            the service and the pipelines (api, detector, rear_audit, video_pipeline, tag_reader, ...)
├── scripts/        command-line tools for running, training and scoring
├── tests/          pytest suite
├── config/         settings.yaml, and held_out.json for scoring against real tally sheets
├── docs/           guides, engineering notes and images
├── models/         trained weights and the prompt cache
├── data/           raw videos and photos, datasets and outputs (gitignored)
├── Dockerfile      CPU image          Dockerfile.gpu  CUDA 12.4 image
└── docker-compose.yml, pyproject.toml, requirements.txt
```

Every file is listed in [docs/project-structure.md](docs/project-structure.md).

## Documentation

| Page | Read it for |
| --- | --- |
| [installation.md](docs/installation.md) | Local Python, Docker and GPU setup |
| [demo-page.md](docs/demo-page.md) | Everything the web page does |
| [rear-audit.md](docs/rear-audit.md) | How the photo audit finds and sizes logs, pass by pass |
| [architecture.md](docs/architecture.md) | System overview, the video state machine, the other pipelines |
| [api.md](docs/api.md) | Every endpoint |
| [cli.md](docs/cli.md) | Every script, with training and scoring workflows |
| [configuration.md](docs/configuration.md) | Every setting |
| [evaluation.md](docs/evaluation.md) | The first baseline evaluation (a dated snapshot) |
| [pilot_protocol.md](docs/pilot_protocol.md) | The 5 to 10 truck pilot to run before the study |
| [tape_measure_study.md](docs/tape_measure_study.md) | How to run the 30-load tape-measure study |
| [video_counter_validation.md](docs/video_counter_validation.md) | Hand-count the sample clips and score the video counter |

## Tests and CI

```bash
pytest -v
```

More than 550 tests cover the pipelines, the API, the scoring scripts and the Docker files. GitHub Actions runs them on every push and pull request to `main` ([`ci.yml`](.github/workflows/ci.yml), Python 3.11, CPU PyTorch).

## License

No license has been set yet.
