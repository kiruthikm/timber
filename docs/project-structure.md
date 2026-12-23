# Project structure

[← Back to the README](../README.md)

Every tracked file and folder, with what it is for.

```text
timber/
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions pytest CI (Python 3.11 + CPU PyTorch)
├── config/
│   ├── held_out.json              # Rear photos with a real tally sheet (and the truck body width) to check the audit against, plus the baseline to hold
│   └── settings.yaml              # Hardware, model prompts, ROI profiles, geometry, and paths
├── data/
│   ├── raw/                       # Raw loading videos (.mp4) and yard/rear images (.jpg) [gitignored]
│   ├── keyframes/                 # Sampled video frames per clip [gitignored]
│   ├── dataset/                   # Clip/burst-split YOLOv11-seg dataset & data.yaml [gitignored]
│   └── outputs/
│       ├── snapshots/             # Annotated snapshots & tag crops [gitignored]
│       └── reports/               # JSON and Markdown audit/eval reports [gitignored]
├── models/                        # Custom trained weights (e.g., models/best.pt) [gitignored]
├── scripts/
│   ├── build_prompt_cache.py      # Save the zero-shot text embeddings once so the app never loads CLIP
│   ├── extract_keyframes.py       # Sample .mp4/.mov/.avi videos at configurable FPS
│   ├── prepare_dataset.py         # Build burst/clip-grouped YOLO-seg dataset + optional --prelabel
│   ├── review_labels.py           # Check and correct YOLO-seg labels, one picture at a time
│   ├── train_yolo_seg.py          # Fine-tune yolo11s-seg.pt and export models/best.pt
│   ├── run_prototype.py           # Run rear audit + video loading CLI prototype
│   ├── run_tag_reader.py          # Run yard yellow SUN tag & painted-ID cropper
│   ├── set_roi.py                 # Click the truck-bay zone on a camera frame, print config lines
│   ├── split_video_dataset.py     # Split the video-counter dataset by recording group; audit where the existing split leaks
│   ├── score_video_counts.py      # Score the bay camera's lift and log counts against a hand-counted truth sheet
│   ├── calibrate_volume.py        # Fit cft to tape-measured loads; print the correction factor and error range
│   ├── eval_rear_corrections.py   # Score the rear audit against the hand-checked corrections
│   ├── eval_held_out.py           # Score the rear audit against real tally sheets (check, never tune), held to a recorded baseline
│   ├── make_reference_board.py    # Print ArUco reference markers of an exact size
│   ├── pilot_intake.py            # Send one pilot truck's videos, photos and hand counts into the system; print the pilot checks
│   ├── study_report.py            # Score camera counts, photo counts and cft against a hand-tallied, tape-measured study
│   └── run_eval.py                # Full-corpus rear, video, and confidence-sweep evaluator
├── src/
│   ├── __init__.py
│   ├── api.py                     # FastAPI service + /outputs static mount
│   ├── detector.py                # TimberDetector (zero-shot YOLO-World+SAM & custom YOLOv11-seg)
│   ├── export_xlsx.py             # The rear audit's logs as an Excel tally sheet (rounded girths, volumes as formulas)
│   ├── geometry.py                # minAreaRect sizing, homography calibration, vectorized mask IoU
│   ├── loads.py                   # Truck loads: sets counted by bay camera and phone photo, compared per set
│   ├── load_matching.py           # Matches each set's photo with the previous photo and stores the result on the load
│   ├── photo_quality.py           # Retake checks for a rear photo: blur, too dark, stack cut off, board missing or tilted
│   ├── rear_audit.py              # RearAuditPipeline (stack circles, CLAHE recovery, missed-log rescue, optional floor poles)
│   ├── photo_match.py             # Lines up two photos of a stack and pairs their logs: which are new, which are lost
│   ├── schemas.py                 # Pydantic v2 configs & report models + load_settings
│   ├── size_consensus.py          # Checks each log's size against the same log in the other photos: corrects clear misreads, flags disagreements, applies a person's choice
│   ├── tag_reader.py              # TagReaderPipeline (yellow circular tags + painted-ID crops)
│   ├── tally_compare.py           # Reads the team's tally sheet (.xlsx/.csv) and compares a photo's logs with it: count, size spread, median, cft
│   ├── video_pipeline.py          # VideoLoadingPipeline (state machine, pan guard, delta/grapple drop)
│   ├── reference_board.py         # Scale from printed ArUco markers placed against the log ends
│   └── volume.py                  # Quarter-girth cft, correction factor and error range
├── docs/                          # Guides and engineering notes
│   ├── images/                    # Screenshot and chart used by the README
│   ├── camera_angles/             # Example camera angles for the pilot
│   ├── api.md                     # Every endpoint
│   ├── architecture.md            # System overview, video state machine, other pipelines
│   ├── cli.md                     # Every script, with training and scoring workflows
│   ├── configuration.md           # Every setting
│   ├── demo-page.md               # Everything the web page does
│   ├── evaluation.md              # The first baseline evaluation (a dated snapshot)
│   ├── installation.md            # Local Python, Docker and GPU setup
│   ├── project-structure.md       # This file
│   ├── rear-audit.md              # How the photo audit finds and sizes logs, pass by pass
│   ├── pilot_protocol.md          # The 5-10 truck pilot to run before the study
│   ├── tape_measure_study.md      # How to run the 30-load tape-measure study
│   └── video_counter_validation.md # Hand-count the sample clips, split by recording group, score the video counter
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_calibrate_volume.py
│   ├── test_dataset_and_train.py
│   ├── test_detector.py
│   ├── test_docker_consistency.py
│   ├── test_eval.py
│   ├── test_eval_held_out.py
│   ├── test_eval_rear_corrections.py
│   ├── test_export_xlsx.py
│   ├── test_geometry.py
│   ├── test_load_matching.py
│   ├── test_loads.py
│   ├── test_make_reference_board.py
│   ├── test_photo_match.py
│   ├── test_photo_quality.py
│   ├── test_pilot_intake.py
│   ├── test_rear_audit.py
│   ├── test_reference_board.py
│   ├── test_schemas.py
│   ├── test_score_video_counts.py
│   ├── test_set_roi.py
│   ├── test_size_consensus.py
│   ├── test_split_video_dataset.py
│   ├── test_study_report.py
│   ├── test_tag_reader.py
│   ├── test_tally_api.py
│   ├── test_tally_compare.py
│   ├── test_video_pipeline.py
│   └── test_volume.py
├── .dockerignore
├── .gitattributes
├── .gitignore
├── Dockerfile                     # CPU runtime image (python:3.11-slim + uvicorn)
├── Dockerfile.gpu                 # CUDA 12.4 runtime image (nvidia/cuda:12.4.1-runtime-ubuntu22.04)
├── docker-compose.yml             # GPU API service mounting ./models, ./config, ./data
├── pyproject.toml                 # Project metadata, pytest & ruff configuration
├── requirements.txt               # Python 3.11+ dependencies
└── README.md
```
