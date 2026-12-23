# Architecture notes: video counter, yard tags, detector

[← Back to the README](../README.md)

Short descriptions of the other pipelines. The rear photo audit has its own page: [rear-audit.md](rear-audit.md).

## System overview

Every box runs inside the FastAPI service (`src/api.py`). `TimberDetector` (`src/detector.py`) supplies the model for each pipeline: zero-shot YOLO-World + SAM, or the fine-tuned YOLO11-seg. The modules are `rear_audit.py`, `video_pipeline.py`, `tag_reader.py`, `volume.py` and `loads.py` (with `load_matching.py` and `size_consensus.py`).

```mermaid
flowchart LR
    A1["Rear photo"] --> B1["Rear audit<br/>shape-finding + SAM check"] --> C1["Annotated photo · count<br/>diameters · cft · Excel tally sheet"]
    A2["Bay camera<br/>video or live stream"] --> B2["Video counter<br/>fine-tuned YOLO11-seg"] --> C2["Annotated video<br/>count · sizes"]
    A3["Yard photo<br/>tagged logs"] --> B3["Tag reader<br/>colour, shape, OCR"] --> C3["Tag numbers<br/>and crops"]
```

## Truck loads, set by set

A truck is loaded in rounds called sets. The bay camera counts the logs of each set, and a phone photo of the rear of the stack gives a second count.

```mermaid
flowchart LR
    V["Bay camera count<br/>for the set"] --> L["Compare the two counts<br/>loads.py"]
    P["Phone photo count<br/>for the same set"] --> L
    L --> F{"Differ by more than<br/>1 log or 5%?"}
    F -- no --> OK["Set agrees"]
    F -- yes --> FL["Set flagged for a check"]
```

## Video counter state machine

The bay camera counts the logs each grapple lift sets down. A cycle starts when the grapple enters the truck-bed zone and ends when it leaves.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LOADING: grapple enters the truck-bed zone
    LOADING --> CLEAR: grapple leaves, logs it set down are counted
    CLEAR --> IDLE: reset, so the next lift starts a new cycle
```

## Pipeline notes

- **Video Loading Counting & Size Classification (`src/video_pipeline.py`)**
  - Event-triggered state machine (`IDLE -> LOADING -> CLEAR`) tracking `grapple` entries/exits inside a configured truck-bed ROI (`supervision.PolygonZone`) across local video files and live `rtsp://` / `rtsps://` / `http://` / `https://` streams.
  - Supports three `counting_mode` strategies (`bed_delta`, `grapple_drop`, `hybrid`) to handle both clear bed-top delta counting and sideboard-occluded drops, plus a `cv2.phaseCorrelate` handheld camera-pan guard (`pan_paused_frames`) and oversized-machine/below-ROI filtering.
  - Measures timber length (`m`) and diameter (`cm`) via `cv2.minAreaRect` + optional perspective homography (`src/geometry.py`), and flags batch outliers (`NORMAL`, `SHORT`, `THIN`, `SHORT_AND_THIN`).

- **Yard Log Tag & Painted-ID Reader (`src/tag_reader.py`)**
  - Detects bright yellow circular `SUN` tags (`HSV` thresholding + contour/circularity filtering + local `cv2.HoughCircles` refinement), segments parent log end-face bounding boxes, extracts nearby white painted-ID crops, and reads the tag number with `rapidocr` at any rotation. A number is reported only when several rotations agree; otherwise it is left blank. The `SUN` prefix is configurable (`tag_prefix`). Painted IDs are returned as crops only (`rapidocr_onnxruntime` or `pytesseract` are still used if `rapidocr` is absent).
- **Unified Detector & FastAPI Deployment (`src/detector.py`, `src/api.py`)**
  - `TimberDetector` supports zero-shot `YOLOWorld` (`yolov8s-worldv2.pt`) + `SAM` (`mobile_sam.pt` / `FastSAM-s.pt` fallback) and one-line swap to custom fine-tuned `YOLOv11s-seg` (`models/best.pt`) on CUDA FP16 or CPU FP32.
  - Exposes REST endpoints (`GET /health`, `POST /analyze/video`, `POST /analyze/rear-image`, `POST /analyze/stream`) and serves annotated snapshots, videos, and JSON reports under `/outputs`.
