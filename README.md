# Timber Loading CV Prototype

Computer vision prototype and FastAPI service for automated timber truck loading verification, rear-view log stack cross-section auditing, and yard log tag localization.

## Overview & Capabilities

- **Video Loading Counting & Size Classification (`src/video_pipeline.py`)**
  - Event-triggered state machine (`IDLE -> LOADING -> CLEAR`) tracking `grapple` entries/exits inside a configured truck-bed ROI (`supervision.PolygonZone`) across local video files and live `rtsp://` / `rtsps://` / `http://` / `https://` streams.
  - Supports three `counting_mode` strategies (`bed_delta`, `grapple_drop`, `hybrid`) to handle both clear bed-top delta counting and sideboard-occluded drops, plus a `cv2.phaseCorrelate` handheld camera-pan guard (`pan_paused_frames`) and oversized-machine/below-ROI filtering.
  - Measures timber length (`m`) and diameter (`cm`) via `cv2.minAreaRect` + optional perspective homography (`src/geometry.py`), and flags batch outliers (`NORMAL`, `SHORT`, `THIN`, `SHORT_AND_THIN`).
- **Rear-View Log Stack Audit (`src/rear_audit.py`)**
  - Loads phone photos upright via EXIF orientation (`load_image_bgr`).
  - Combines primary `TimberDetector.segment_rear_logs` detections with a localized truck-bed HoughCircles + CLAHE dark-log recovery + circular contour fallback, and wall/overlap outlier suppression. Oblique poles lying on the truck floor in front of the stack are detected only when `rear_audit.count_floor_logs` is turned on (`floor_poles_count`).
  - A **size refinement** pass then re-measures every Hough/contour circle. The finders work on a photo shrunk to 1024 px and can lock onto a neighbour's rim or a ring inside the log, so the same log measured on three near-identical photos came out up to 25% apart (typically 8-11% robust spread). Each circle is snapped onto the strongest, round outline around it in the full-size photo (contrast-evened, so dark logs show a rim) and the snapped circle replaces the finder's only when the outline is clear (edge on at least half of it, within 8% of a circle), is within 0.75-1.3x the finder's radius, moves the centre by at most a quarter of a diameter, and does not run into a neighbour; otherwise the finder's circle stays. Model masks and floor poles are not touched. On the three sample photos the spread of one log's diameter across photos fell from 8-11% to under 1%. The diameter is the strongest edge, which for a log with a dark bark rim is the wood face just inside it, so it can sit a few percent under an over-bark tape reading; the volume correction factor from the tape-measure study absorbs a steady offset like that. `metadata.circles_refined` says how many circles changed.
  - A last **rescue pass** looks for logs the circle finders miss because their outline is faint: it only searches free-space holes inside the stack and circles the finders rejected, snaps a candidate outline to the edge from several starting points, and adds it only when the outline is clear all the way round, the right size, and enclosed by neighbours (so a log lying on the truck floor is not added). It only adds logs - it never moves or removes a confirmed one - and they are reported as `detection_method.rescue` (`R=` in the photo banner). A hole open towards the floor (a log half-hidden behind the floor logs) is searched from a grid of starting points instead of five, because the log's rim only attracts a snap that starts within about a quarter of a radius of its centre; the outline found must still be enclosed by neighbours and clear enough (evidence at least 0.55, edge on at least 45% of it, lit face at least 45%), which on the three sample photos separates the logs (0.56-0.86) from the non-log leftovers (0.38 or less; one outline along the side of the long bark log scored 0.55 and fails the lit-face check). Each added outline is then polished: a snap can settle on a ring a little off the log's centre, so a few starts around it are tried and the best-scoring outline replaces it when it scores at least 0.02 higher (on the sample photos this moved one rescued log from 168 px to 178 px and left the other four within a few pixels).
  - The rescue pass also has an **outer-edge search**, because a log on the outer edge of the stack has nothing on its open side: the checks above refuse it (open on more than 200 degrees), and the hole search never seeds next to it (free space only grows outward, so there is no peak). It is searched separately from a ring of spots just outside each accepted log (spots at least half a radius from every accepted log, merged when close) and an outline is kept only under stricter rim rules in place of the open-sector limit: evidence at least 0.55, rim edge on at least 60% of it, lit face at least 40%, outline within 8% of a circle, radius 0.8-1.2x the median, and it must touch an accepted log (gap under a quarter of a median diameter). Only circles the off-stack filter would keep can anchor one, otherwise a chain of circles grew along the truck's side wall (4 false circles on a mirrored sample photo before this). Checked on 19 variants of 4 photos (3 sample photos x 5 variants, the hazy rear photo x 4): real logs found 894 to 909, false circles 6 to 8. On the hazy rear photo the audit went from 48 to 52 of about 54 (left edge x2, bottom-left and bottom-right found; top-right and the dark inner log are still missed, their rim is too faint or too open). The 2 new false circles are on a 1.5x enlarged copy of that photo, on the bumper board under the load and on a yard log beside the bed; they score higher than the real edge logs on every measure, so no stricter cut-off removes them without losing real logs. The limits were tuned on the 3 sample photos only and then tested unchanged on the hazy photo (7-9 real logs found, 0 false); tuned on the hazy photo alone they added false circles on the others. Two scenes is still a thin basis, so recheck on pilot photos.
  - A **SAM check** runs once, after the count is settled and the vote is done (zero-shot model mode only, since that loads SAM; about 10-15 s more CPU per photo; `rear_audit.sam_check: false` turns it off). The rim rules above judge a log by its outline; SAM judges it by what it looks like as a whole, and the two fail differently. SAM is asked for the mask at every circle's centre and at every spot a log could be missing (holes in the stack and just outside its edge), in batches of 32 so the masks fit in memory (167 at once asked for 700 MB and failed beside the other models on an 8 GB machine; SAM also silently drops masks it is unsure of, so its own confidence filter is off and the roundness test below does the filtering). Only a clean mask is used: the disc with the mask's own area and centre must overlap the mask by at least 0.85 (masks that spilled into a log's long side or are cut by something in front scored 0.66-0.73 on the sample photos; sound ones 0.86-0.93). (1) A clean, round mask of a log's size (0.8-1.25x the median) that touches the stack and overlaps no circle is added (at most 15% of the logs already found). Over the three sample photos and the hazy rear photo (411 prompts) this added exactly the two logs that were still missing (the dark inner log and the top-right edge log, the two the rim rules could not get) and no other circle, whatever the roundness cut-off from 0.80 to 0.90; over 10 degraded copies (mirrored, blurred, enlarged, dimmed) it added 16 circles, all on hand-checked logs, none false. (2) A circle whose clean mask is centred more than 0.2 diameters away (it covers a different patch from its log) is moved onto the mask, but only when the image backs the new place clearly: rim edge cover at least 0.75 and at least 0.15 above the old circle's, and the result must not overlap another circle. On the hazy photo this fixed one circle, the edge log the outer-edge search had drawn at 60 px, 24 px off its log (now 87 px on it); the two borderline moves (rim cover 0.75 to 0.51 and 0.65 to 0.57) and one wrong move onto a mask that had spilled into the log behind (rim 0.42 to 0.67) are refused. That is a single real case, so recheck on pilot photos. (3) A circle that is drawn too big and spills into the dark gap beside its log is shrunk onto the mask, when all of these hold: the mask is round (roundness 0.80 or more, a little looser than for a move because a dark log's mask is ragged), its diameter is at most 0.9 times the circle's and at least 0.65 times the median, its centre is within 0.2 circle diameters of the circle's, at least 0.85 of the mask lies inside the circle, and the crescent between the two is darker than the log face (mean grey at most 0.76 times that of the face). The darkness test is what tells a spill from a mask that only found the log's heart: on 1584 synthetic heart-only masks inside correct circles the ratio had median 0.96 and 4.4% fell under 0.80, while the five real spills read 0.67-0.73. Rim cover does not separate the two cases, so it is not used. It fires on 5 circles in all: four on the three sample photos (240 to 198 px, 239 to 199, 267 to 231 and 228 to 199, the first two being the same log in two photos) and one on the hazy photo (circle 35, 104 to 90 px, the face measures about 87 px). Nothing else among about 150 circles qualified, and all five were right by eye; but the thresholds were set on exactly these five, so recheck on pilot photos. The other two circles that were reported as oversized on the hazy photo were measured and are not: #17 (93 px, face 98-100 px) is slightly small and #34 (91 px, face about 93 px) fits. Sizes are not taken from the mask otherwise: it runs 2% larger on average, includes the bark, and where it differs from a circle by 10-25% it is as often wrong as right (on the sample photos it was wrong where it spilled into a log's side, and right where the circle spilled into the dark gap; the shrink rule above is the one case where the darkness test makes it safe to follow). SAM gives a more repeatable size than the circles (spread of one log over the three sample photos: mean 1.2% against 1.8%, worst 3.8% against 29.9%) but is not used for sizes, because the circles follow the same rim in every photo. On the three sample photos it adds and moves nothing (the counts stay at 48) and only the four shrinks above change. `metadata.sam_check` says whether SAM was asked, `circles_sam_added`, `circles_sam_moved` and `circles_sam_shrunk` what it did. Still open: circle sizes are judged by eye, not against measured logs, and the false circles on the yard logs and the bumper board beside the load, for which `rear_audit.bed_region` is the remedy.
  - A final **settling pass** runs after the rescue. One snap only looks between 0.7 and 1.3 times the circle's radius, so a finder circle drawn on a ring well inside a log (or on a neighbour's rim) stopped on the first ring it met, part of the way to the log's own rim: on the three sample photos 3 of 144 readings were 13-23% off the same log in the other photos (a log with a thick bark rim read 230 px against 265 px, a circle on a stick and a bark flap read 235 px against 192 px). The pass snaps each Hough/contour circle again from where it landed, up to four times until it stops moving, and keeps the result under the same rules as the refinement (clear, round outline) as long as it stays within 0.7-1.6 times the size the pass started with, near where the circle was, and clear of its neighbours; a second sweep lets a circle grow once a neighbour has shrunk out of its way. It only moves circles: it runs after the rescue and keeps the same logs in the same order, so it can never change the count. (Doing the same before the rescue changed the counts, because the rescue judges holes by the neighbours' sizes: it lost the dark log behind the floor logs in one photo and added a false log in another. Starting each snap from several sizes and keeping the most complete ring was also tried and was worse, because it sometimes kept a neighbour's rim.) On the three sample photos the mean spread of one log's size across the photos went from 4.3% to 2.9% (90th percentile 12.7% to 3.8%), readings 10% or more off from 5 to 2, the counts stayed 48, 48, 48, and the hand-checked sessions still scored 527/527 logs found and 10/10 hand-added logs found. The limits were set on those three photos only. `metadata.circles_settled` says how many circles moved. It cannot fix a log whose rim is not the strongest clear outline around it (one log in photo 2 read 170 px against 257 px; the regrow pass below handles that case); the size check across the photos of a load corrects other misreads.
  - A **regrow pass** runs after the settling pass and only looks at stack circles under the THIN limit. A circle on a bright ring inside a log (the log's heart, off to one side of the face) is a clean round edge, so every check passes it, yet the log's own rim is outside one snap's reach and its centre is up to a quarter of a diameter away: in photo 2 one log read 170 px (0.71x the median, flagged THIN, rim 0.56 clear) against 257 px in the other two photos, and the finder, the refinement and the settling pass all left it there. The pass starts new snaps from the typical log size with the centre moved off in eight directions (3 sizes x 17 starts) and replaces the thin circle only when the bigger outline passes the rescue's checks for a log, is at least 12% wider and at most 1.3x the typical size, has a rim at least 0.05 clearer (or at least 0.9 clear), encloses the thin circle (it really is a ring inside it) and runs into no neighbour. It only moves and resizes circles, so the count is unchanged; the reading order is worked out afterwards from the new centres, so a regrown circle can take a different number. On the three sample photos it changed that one circle (170 to 255 px, rim 0.56 to 0.69, THIN to normal; the other two photos read 257), the spread of that log across the photos went from 33.9% to 0.6%, the mean spread of all 48 logs from 2.5% to 1.8% (90th percentile 3.7% to 3.2%), the counts stayed 48, 48, 48 with the vote off and on, and the hand-checked sessions scored the same with the pass off and on (671/672 logs found, 11/12 hand-added; the one miss is a saved record that has the same log twice). On 15 degraded copies (re-saved, mirrored, shrunk, blurred, dimmed) it fired 4 times, never changed a count, and of the 3 firings that can be scored against the clean photo's reading all moved toward it (-22% to +5%, -20% to -1%, -47% to -16%); the other was on a circle the clean photo has no log for. The limits were set and checked on those three photos of one scene, so recheck on pilot photos. It does not touch a log read too big (one log in photo 3 reads 267 px against 206 px in the others, a circle spilling into the gap) or a log that really is small (three of the other four THIN logs read 178 px in all three photos, a wood face that fits tightly; the fourth has a faint rim, 0.28 clear, and reads 173-193 px). `metadata.circles_regrown` says how many circles were replaced; `rear_audit.regrow_thin_circles: false` turns it off.
  - **A side view is refused, with the reason** (`photo_checks` code `wrong_view`, a retake check; the photo is reported with no logs, like a photo with no stack, unless the page's "count it anyway" is used). A side view of a load shows the logs' long sides, whose bark and grain lines nearly all run one way, so a circle on it is not a log end; the shape finders drew 37 circles on a side photo of a loaded truck (log sides, wheels) and the page showed a draft count with only a "low resolution" note. `photo_quality.edge_alignment` measures how parallel the edges are inside the circles (the structure tensor of the gradient, 0 = every direction alike, 1 = all parallel) and the photo is a side view at 0.40 or more. Rear photos read 0.02-0.09 (the three samples and their mirrored, blurred, shrunk and darkened copies), the hazy rear photo 0.06 after the off-stack filter (0.19 before it, with five circles on the yard), and the side photo and its crops and mirror image 0.56-0.65; the check is not made when the AI model found end faces itself. `metadata.view_alignment` has the number. **Only one side photo exists to test this on**, so check the limit on pilot photos.
  - **Circles that are not on the stack are dropped** (last step of the shape-finding, on the refined circles; only shape-found circles are judged and nothing is moved or resized). With no model detections the finders search a fixed box of the photo, so a hand-held photo that shows the yard around the truck got circles on yard logs, a tree and the bumper board: on a hazy 1600 x 1200 rear photo (truck TN69 BD1967, logs about 70 px wide) 5 of the 53 circles were outside the truck bed while 6 real logs were missed, so the total looked right only because the errors cancelled. Three rules take such circles out: (1) a bed region for a camera that does not move (`rear_audit.bed_region: [left, top, right, bottom]` as shares of the photo, off by default): the finders search only there and a circle centred outside it is dropped; (2) a group of up to 3 circles that does not touch the main body of the stack (circles are linked when the gap between them is at most half their mean diameter; the main body must hold 60% of the circles, and 12 or more circles are needed); (3) a circle whose inside is far greener (Lab a*, 11 or more below the photo's median circle) than the logs, as trees are. Scored against the hand-checked marks and my own count on 19 versions of the 4 photos (the 3 sample photos and the hazy one, each re-saved, mirrored, blurred, shrunk or darkened) the false circles fell from 29 to 6 and the real logs found stayed 894 of 894 (none removed); that photo went from 53 circles to exactly the 48 real ones, and the hand-checked sessions still score 671/672 logs found and 11/12 hand-added. Not caught: a cluster of false circles that touches the stack and is not green (yard logs behind a corner of the truck): use the bed region, or remove the marks on the page. Running the pass earlier, on the raw Hough circles, lost 3 real logs at the stack's edge (those circles are undersized and leave gaps), so it runs last. `metadata.circles_off_stack` says how many were dropped. Limits were set on those photos only.
  - Each circle found by shape (Hough, contour, rescue) carries **`rim_edge_cover`**: the share (0-1) of its rim that lies on a clear edge in the full-size photo, measured on the final circle with the same test the refinement uses (0.5 or more is "clear"). `confidence` stays empty for these circles, because a rim measure is not the probability that something is a log; model detections keep their own `confidence` and have no `rim_edge_cover`. It only describes the circles, so it cannot change a count or a size. On sample photo 133119 it ranges 0.29-0.99 (median 0.85) and 2 of 48 circles are under 0.5. It is a weak flag: it picks out circles whose rim is faint (3 of the 6 circles known to be misread on that photo are among the lowest 8), but a circle that sits cleanly on a wrong inner ring scores high, and the log a person resized by 15% scores 0.74.
  - **Dim photos are brightened before the circle finders** (`rear_audit.lift_dim_photos`, on by default). The finders' edge limits are fixed grey levels, so a photo taken in poor light lost its edges and the count collapsed with no warning: copies of the sample photos at 60/50/40/30% light gave 44/26/6/2 logs of 48 (31/2/2/1 on 133121, the dimmest sample). Gradients scale with the light, so a straight gain brings them back. It is applied only when the median grey of the truck-bed region (`photo_quality.SCENE_ROI`) is under 66, the dimmest sample photo being 69, so a photo that is bright enough reaches the finders exactly as before; the gain is `66 / median`, at most 4. The model and the saved/annotated photo are not changed. On the same copies the count is now 48/48/46/47 and 47/48/49/48 (all but one or two hand-checked logs found, at most one extra mark). `metadata.exposure_gain` says what was applied (1.0 = nothing). A photo with no stack found is now also called *too dark* when the whole truck-bed region is dark (median under 30), and keeps its *too dark* and *low resolution* hints instead of an empty list, so the page can say why. Tested only on straight brightness copies of the three sample photos (one scene): real dim photos also have noise, colour cast and uneven light, so check this on pilot photos.
  - **Three runs vote on the circles** (`rear_audit.consensus_vote`, on by default; photos at least 2400 px on the short side, with no model detections). The shape finders count a few logs more or fewer on a mirrored, re-saved or resized copy of the same photo (the three sample photos: 48/48/48 became 49/49/50 on a JPEG re-save and 52/49/47 mirrored). The finders now also run on a mirrored copy and a half-size copy, and a circle is kept when two of the three runs draw it. A circle the photo's own run drew keeps the size it always had; one that only the two copies agree on is added at their median position and size, unless it would overlap a kept circle. If the vote would drop more than 20% of the photo's own circles, the copies are not trusted and the photo's own result stands. Against the hand-checked marks on the originals, a JPEG re-save and a mirror image of the three sample photos, extra marks fell from 18 to 8 (net count error +8 to -1) and the originals stayed at 48 of 48 found with no extras; recall did not change (97.7% to 97.9%): the logs missed on a mirrored photo sit at the edge of the fixed search region and no vote recovers them. It costs about three times the finding time (about 25 s for a 12 MP photo on this CPU, against 9 s). `metadata.consensus` holds the three runs' counts, how many circles were kept, dropped and added, and a `count_unstable` note appears on the photo when the runs differ by more than `rear_audit.consensus_max_spread` (3) logs. The limits come from the three sample photos only (one scene). Each copy is given the same part of the scene to search as the photo (the photo's search box, mirrored or halved with it). A fixed box sits right of centre on the sample photos, so a mirrored copy lost the logs at its edge and the runs disagreed for that reason alone: removing the false circles showed it, because the mirrored run of one sample photo found 43 logs where 48 had been counted with 5 false circles hiding the gap, and the sample photos got a "count unstable" note they do not deserve. Now their three runs read 48/51/48, 48/49/47 and 48/48/49.
  - The saved report's `source_file` is the name of the uploaded photo when the page or API made it, not the path of the temporary copy the audit read (that folder is deleted when the request ends). Run from a script, it is the path given.
  - **Logs lying on the truck floor are not counted** (`rear_audit.count_floor_logs: false`, the default): they are not part of the load, so they are not marked, not in the total and not in the cft, and the page hides the floor controls. With the setting on they are counted again, are not sized or flagged, and take the stack median in the cft. `confidence` is reported only for model detections.
  - Flags thin stack cross-sections relative to the stack median (`thin_diameter_ratio`) and exposes stack-only mask/polygon exports (`extract_log_masks`, `export_yolo_seg_labels`) for dataset prelabeling.
- **Yard Log Tag & Painted-ID Reader (`src/tag_reader.py`)**
  - Detects bright yellow circular `SUN` tags (`HSV` thresholding + contour/circularity filtering + local `cv2.HoughCircles` refinement), segments parent log end-face bounding boxes, extracts nearby white painted-ID crops, and reads the tag number with `rapidocr` at any rotation. A number is reported only when several rotations agree; otherwise it is left blank. The `SUN` prefix is configurable (`tag_prefix`). Painted IDs are returned as crops only (`rapidocr_onnxruntime` or `pytesseract` are still used if `rapidocr` is absent).
- **Unified Detector & FastAPI Deployment (`src/detector.py`, `src/api.py`)**
  - `TimberDetector` supports zero-shot `YOLOWorld` (`yolov8s-worldv2.pt`) + `SAM` (`mobile_sam.pt` / `FastSAM-s.pt` fallback) and one-line swap to custom fine-tuned `YOLOv11s-seg` (`models/best.pt`) on CUDA FP16 or CPU FP32.
  - Exposes REST endpoints (`GET /health`, `POST /analyze/video`, `POST /analyze/rear-image`, `POST /analyze/stream`) and serves annotated snapshots, videos, and JSON reports under `/outputs`.

## Repository Structure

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
│   ├── extract_keyframes.py       # Sample .mp4/.mov/.avi videos at configurable FPS
│   ├── prepare_dataset.py         # Build burst/clip-grouped YOLO-seg dataset + optional --prelabel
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
├── docs/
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

## Quickstart

### 1. Local Python Setup (Python 3.11 / 3.12)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/build_prompt_cache.py   # once, while online
```

`build_prompt_cache.py` saves the zero-shot text embeddings to `models/prompt_cache/`. The app then never loads the CLIP text model, which needs about 1 GB more memory than detection itself. Without the cache it is built on first use.

**On a new computer:** `git clone -b feat/demo-page <repo url>` already includes `models/best.pt` (the trained video counter) and `models/prompt_cache/`, so skip `build_prompt_cache.py`. The larger zero-shot weights (`mobile_sam.pt`, `yolov8s-worldv2.pt`) are not in git and download on first use, so run the rear-photo tab once while online. Site clips and the training dataset (`data/`) are not in git either: copy `data/video_dataset/` over by hand if you want to retrain.

The environment and weights need about 3 GB of disk. Keep free space on the system drive too: uploads pass through the temp folder, and Windows needs room there to extend memory. Videos peak at about 1.5 GB of memory on CPU.

Run the unit and integration test suite:

```bash
pytest -v
```

Start the FastAPI service locally:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### Demo Page

Open `http://127.0.0.1:8000/` to upload a rear stack photo, a yard tag photo, or a loading video, or to watch a live RTSP/HTTP camera with annotated frames and a running count.

- Run `uvicorn src.api:app --host 127.0.0.1 --port 8000`. There is no login, so do not expose it to a network.
- Model weights download on first use. Run each tab once while online before an offline demo.
- A rear photo whose marks vary widely in size and overlap is treated as not a log stack: no count is shown, with a button to count it anyway (`force=true` on the API), and any yard tags in it are read and drawn on the annotated image and report instead. This is a rule of thumb from one truck and does not catch every non-stack photo.
- If the model cannot load for lack of memory, the rear count continues with circle-finding and says so.
- **Models**: videos and live streams run on the trained `models/best.pt` (`video.detector_mode: custom`); rear photos and yard tags keep using `model.mode`. The page header shows both, and every video report records the model in `metadata.detector_mode`. If the weights file is missing, video requests fail with a message saying so instead of silently counting 0. Restart the server after changing the config or replacing `models/best.pt`.
- **Camera angle** defaults to **Configured zone (fixed camera)**: the `video.roi_polygon_norm` in `config/settings.yaml`. Set it once for your camera with `python scripts/set_roi.py --source <video or rtsp url>` (click the corners of the truck bay, paste what it prints). **Auto** is for handheld test clips: it uses the landscape or portrait side zone according to the video's shape (`roi_profile=auto` on the API). A zone that also covers the log piles counts the grapple's work there as loads.
- One video or live analysis runs at a time. A live view analyzes the newest frame (up to `video.target_fps`) and does not reconnect if the camera drops.
- Counts are drafts. Rear results say when every mark came from circle-finding and none from the model.
- Correct a rear result on the photo: click a mark to remove it, click or drag to add one, then **Save checked count**. The record goes to `data/outputs/corrections/<session>.json`.
- When every kept log has an outline, a YOLO-seg image and label (class `2: rear_log_end`) are also saved under `data/outputs/corrections/images/` and `labels/`. If floor logs are being counted (`count_floor_logs: true`), they start as dots with no outline: remove each and drag a circle over its end. `prepare_dataset.py` does not read these yet.
- **Volume (cft)**: each log's volume is the quarter-girth (Hoppus) rule, `(pi * diameter / 4)^2 * length`, so a 20 cm log of 3 m is 2.61 cft. This is 78.5% of the full-cylinder volume, so do not mix the two rules. A rear photo shows only the log ends, so the length is entered once for the whole load, and the scale (cm per pixel) comes from one of four places, most accurate first:
  1. **Reference board in the photo**: print an ArUco marker of a known size (`python scripts/make_reference_board.py --marker-cm 20 --ids 0 1 2`), hold it flat against the log ends (level with them, not in front of or behind them, and not over a log), measure its black square with a ruler, and set `rear_audit.reference_marker_cm` to that figure. The audit finds the marker and takes the scale from it, outlines it on the annotated image, and the page selects it by default. With several markers it warns when they disagree by more than 8% (a tilted board), and with three or more it ignores one that is far off the others. A marker only gives the right scale for logs at the same depth: logs that stick out look bigger than they are. If the board is configured but not seen, the report says so and falls back to the camera setup.
  2. **Camera setup**: for a fixed camera, set `rear_audit.pixel_to_cm` (and `rear_audit.log_length_m`) in `config/settings.yaml`; every report then carries `volume_cft` per log, `total_volume_cft` and `metadata.volume`, and the annotated image shows the total.
  3. **Line drawn on the photo**: on the page choose *Adding: measuring line*, drag along an object of known length that lies level with the log ends (a measuring stick or the truck bed), and enter its real length in cm.
  4. **Typical log diameter**: enter the tape-measured diameter of the load's median log. This is only as good as those measurements.

  Every log is worked out from its own diameter, and the vehicle total is the sum. The page lists the logs in a table laid out like the Excel tally sheet (below), and shows each log's diameter (cm) and cft on hover; the annotated image labels each log `#12 25.0cm / 5.17cft`. The page recomputes everything as logs are added or removed, and **Save checked count** stores the total plus each log's `diameter_cm` and `volume_cft` in the record. Logs with an outline use their own diameter; logs with none (floor logs, only when they are being counted) are counted at the stack median and reported separately as estimated. Volume grows with the square of the diameter, so a 5% diameter error is about a 10% volume error, and each missed log removes its whole volume. The photo shows one end of each log only, so taper is not measured.
- **Calibrating the volume against tape-measured loads**: the quarter-girth figure from a photo differs from a tape tally by taper, bark and oval ends. Measure a number of loads by hand (10 or more is a usable minimum), list them in a CSV (`python scripts/calibrate_volume.py --template`), and run `python scripts/calibrate_volume.py tallies.csv`. Each row names a photo (the audit is run on it) or a saved count from the page (its checked logs are used, which is closer to what will be invoiced) and the tape-measured cft. The script prints each load's error, the best single factor, and how far off the corrected volumes are when each load is left out of the fit, then prints two lines for `config/settings.yaml`: `volume_correction_factor` (applied to every log's volume and the total) and `volume_error_pct` (the page then shows the total as a range, for example "likely between 1180.0 and 1320.0 cft (±6%)"). Until these are set the page says there is no error range yet. A factor fitted on a few loads is only a rough guide, and the range is only as good as the loads it was measured on.
- **Excel tally sheet**: once the page has a scale and a log length, the **Tally sheet** table shows the sheet as it will download: the same columns, rounded girths, volumes and totals, in Times with boxed cells, and the party, vehicle number and date you type shown in its top row (with a `FACTOR` line and a `NOTE` column only when the sheet will have them). **Download Excel** writes those logs, in the table's order and without any you removed, as an `.xlsx` that follows the layout of the tally team's hand-kept sheet (`src/export_xlsx.py`): party, truck number and date in the top row, one row per log under `SR NO`, `LOG NO`, `LEN`, `GIRTH`, `ICBM`, `JAS CBM` and `CFT`, and a totals row. Fill in the party (remembered in the browser), the vehicle number (kept as capitals and digits, so `TN 69 BU 8041` becomes `TN69BU8041`) and the date (today by default, written `dd.mm.yyyy`). The file and its sheet are named from the last digits of the truck number and the date, for example `8041. 18.12.2026.xlsx` (`Logs. <date>.xlsx` when there is no vehicle number). The girth is pi x the log's diameter **rounded to the whole centimetre**, as a tape reads it, and every volume is worked out from that rounded girth by formulas in the sheet: ICBM = girth² x length (m) / 160000 (the quarter-girth rule the page uses), JAS CBM = ICBM / 0.7854, CFT = ICBM x 35.315. Correcting a girth in Excel therefore updates the log, the totals and the CFT, and the formulas also carry their results, so a viewer that does not calculate still shows numbers. Because each girth is rounded, the sheet's CFT total (the one in the table's heading) differs a little from the vehicle total above it, which works from the unrounded diameters; the page works the table out with the sheet's own formulas, and a test checks that its constants are the sheet's. When `volume_correction_factor` is set, it multiplies every ICBM and the sheet shows it in a labelled `FACTOR` cell (`J1`), so the correction is applied as on the page and can be seen. A `NOTE` column appears only when some log's size is an estimate (a floor log counted at the stack median) and marks it `median size, not measured`. The sheet prints one A4 page wide. It writes the marks on the page whether or not they have been saved as a checked count, so check the count first. The export needs `xlsxwriter` (in `requirements.txt`), and the tests read the generated workbook back to check its cells, formulas and totals.
- **Check against the team's tally sheet**: under the editor, **Check against the team's tally sheet** reads the sheet for this truck (`.xlsx` as the team writes it, or `.csv`; columns are found by their headings, wherever the table starts, and the sheet's own total is cross-checked) and compares it with the logs as the page shows them now. The sheet lists logs, not where they lie in the photo, so the photo is compared as a group: the count; the shape of the sizes (each size over its own median, from the smallest log to the largest, which needs no scale); how much more spread out the photo's sizes are than the tape's (read as per-log noise if the tape is exact); and, once a scale is set, the median log and the cft by the sheet's own formulas. It also says whether the photo's THIN logs are backed by the sheet, and when a median that is too small is offset by a spread that is too wide, so that a matching volume is not read as proof that the sizes are right. `POST /compare/tally` is the same check for scripts. Sheets in the repo: the 8041 sheet has no photo; the hazy rear photo of TN69 BD1967 has the CREST sheet (54 logs, 363.07 cft).
- **Photo checks (retake while the truck is still there)**: every rear photo is checked for blur, a stack that is too dark, a stack running off the edge of the photo, and (when `rear_audit.reference_marker_cm` is set) a reference board that is missing or turned away from the camera. Glare, a low-resolution photo and very small logs are listed as notes. The result is in the report (`metadata.photo_checks`), is stored with each set's photo, and shows on the page as a red *Retake this photo* panel with the reasons (amber for notes only, green when nothing was found); on the Truck loads tab the set's *Retake* button is highlighted and the reasons are listed under the photo. The limits in `src/photo_quality.py` were set from the three sample photos and blurred, darkened and brightened copies of them, so treat them as a starting point and check them against the pilot photos. On a phone each set is shown as a card and the tables scroll sideways instead of overflowing.
- **Pilot before the study**: `docs/pilot_protocol.md` describes a pilot of 5 to 10 trucks that answers six practical questions before the 30-load study (does the bay-camera count work on the real fixed camera, what a set is, whether the reference board is visible in each photo, whether the photos of one truck can be matched, how the photo count goes wrong, whether hand counting is workable). For each truck, put the videos and photos in `data/pilot/<plate>_<date>/` with a `sheet.csv` of the hand counts (`python scripts/pilot_intake.py --template` prints the layout), then `python scripts/pilot_intake.py data/pilot/<truck>` (the server must be running) creates the truck on the **Truck loads** tab, counts every set's video and photo, prints the hand, camera and photo counts side by side with the pilot checks (board found in x of y photos, photos matched in x of y pairs, camera against hand), and writes `pilot_truth.csv` for `scripts/study_report.py`. The photo counts are drafts until a person saves the checked count on the page. The script has only been run against the test app with made-up files; there has been no real pilot yet.
- **Tape-measure study**: `docs/tape_measure_study.md` explains how to run a study of about 30 loads, hand-tallying each set while loading and tape-measuring the finished load. `python scripts/study_report.py --truth study_truth.csv` (`--template` prints the file layout) reads those tallies, the saved loads and the saved photo results and prints: the bay camera's count of each set against the hand tally; each photo's total as the audit drew it (draft) and after a person checked it; the new-log count of each set as the page shows it; whether the camera/photo cross-check caught the errors (counts that agreed but were both wrong are listed separately, because the check cannot see them); and the cft against the tape volume with the `volume_correction_factor` and `volume_error_pct` to paste into the config. A load whose photo count differs from its hand tally is shown but kept out of the correction fit, so the factor does not absorb missing logs. Optional tape-measured log diameters (`--diameters`) separate a wrong scale from taper and bark. The script has only been run on made-up data so far; no real study has been done.

- **Truck loads, set by set**: a truck is loaded in rounds, called sets. The fixed bay camera counts the logs loaded in each set, and after each set a phone photo of the rear of the stack gives the count and the diameters. Open the **Truck loads** tab, enter the truck plate, and add a set for each round. For each set type the bay camera's count (or choose the load and set under *Count into* on the **Loading video** and **Live camera** tabs, and the final count is filled in when the analysis ends), and upload the phone photo; the draft photo count is attached to the set, and **Save checked count** confirms it. The page compares the two counts set by set and marks each set *agree*, *check* (the counts differ by more than `loads.count_tolerance_logs` or `loads.count_tolerance_pct`, whichever is larger), *waiting for photo*, *no camera count* or *check photo* (a cumulative photo shows fewer logs than the one before). The load is *all sets agree* only when every set agrees and every photo count has been checked by a person. By default each photo shows the whole stack so far, so a set's new logs are the photo's count minus the previous photo's (choose *only the logs of its own set* when each photo shows just that set); a set with no photo of its own is compared with the next photo together with the sets since the last one. **Matching logs between photos**: subtracting counts cannot tell a missed old log from a new one, so each photo's logs are also matched, one by one, with the photo before it (`src/photo_match.py`, run by `src/load_matching.py` whenever a photo is attached or its count is checked, and only for pairs whose logs changed). The second photo is first lined up with the first (the printed reference board if both photos show it, else SIFT keypoints on the log faces, else the arrangement of the log centres alone), then each log is paired with the nearest log of the other photo of a similar size, one to one. Logs of the later photo with no partner are the set's **new** logs; logs of the earlier photo with no partner are **not found again** (missed in the later photo, wrongly counted in the earlier one, or taken off). The match is trusted only when at least 60% of the earlier photo's logs are found again and they sit within 20% of a diameter once lined up; the page then shows the matched count of new logs (and what subtracting would have said), a *see which logs are new* picture (new logs green, logs seen before grey, missing ones red), and flags the set as *check photo* when more earlier logs are missing than the tolerance allows. When the match is not trusted, or there is no earlier photo to match against, the counts are subtracted as before and the set says so. Set `loads.match_photos: false` to always subtract. It has been checked on the three sample photos (which are almost the same view, so it is an easy case) and on simulated moves of the camera, not yet on real photos taken set by set from different positions. The cft is the last photo's total for whole-stack photos. Loads are saved as `data/outputs/loads/<load>.json`; the same actions are available on the API (below).
- **Checking each log's size against the other photos**: the audit measures every log on its own, and on a hard log it can lock onto a ring inside the log or onto a neighbour's rim. On the three sample photos (the same 48 logs seen three times) the typical log varied 0.7% between photos, but 6 logs came out 10.6% to 39% apart. Once the photos of a cumulative load are matched, every matched log has a reading in each photo, and `src/size_consensus.py` compares them (`src/load_matching.py` runs it whenever the matches are refreshed, following each pair of matched logs through the photos). The photos are first brought to one scale (the median ratio of the sizes of their matched logs). Readings of a log within 5% of each other agree. When most of the photos agree and one reading is 10% or more away from them, that reading is **corrected** to the size the others agree on, in its own photo's pixels, so the circle's centre does not move. When the photos do not agree with each other (no majority, or only two photos) no reading can be called right, so the log is only **flagged**: the middle reading is not taken, because it is wrong as often as right (a log read 20, 23 and 30 cm has one good reading, the largest), and the pixels cannot break the tie, because the outline finder prefers the ring inside a log, which is the very error being corrected. A flagged log is settled by a person: under each photo the page shows every flagged log with a picture of each photo's reading drawn on it (one tile per photo, the circle of that photo's size) and a button "Use set N's size" for each reading. The choice decides the log in every photo of the load (it is the same log), is kept by the log's position in the photo, not its number, so it survives a recount, wins over the vote, and can be changed or taken back ("Undo my choice") from any photo's cell; the newest 500 choices of a load are kept as `size_picks`. A choice is ignored when the photo it was made on is replaced or the log is no longer matched. Nothing is overwritten: a photo's count, sizes, saved volume and `volume_cft` stay as they were. Each set gets a `sizes` record (`corrected`, `picked` and `disagree`, each with every photo's reading of the log), the load report gets `sizes_corrected`, `sizes_picked`, `sizes_disagree` and `photo_volume_checked_cft` per set (the photo's volume with the corrections and choices, shown only when some were made) and `volume_size_checked_cft` for the load (the last photo's, which is the load's volume), and the **Truck loads** tab shows them beside each photo with a picture of the checked logs (blue: size corrected, the old size in red inside or outside it; orange: the photos disagree, numbered to match the picker; green: size chosen by a person). A person who saves a checked count changes what the other photos are compared with, and the check is redone. On the three sample photos it corrected 3 logs, all in the second photo (raising its volume from 284.8 to 288.5 cft), and flagged the 2 logs that no vote can settle (each read three different sizes in the three photos); a sixth log, whose readings were 20.4, 21.3 and 19.1 cm, was left alone, because the odd one was 8.4% off the other two. The 5% and 10% limits were set from those photos (logs that agreed varied by at most 4%, the misreads by 10.6% or more), and the check has been tried only on them and on simulated stacks, so check it on real photos taken set by set.

### 2. Docker (CPU)

```bash
docker build -t timber-cv-api:cpu .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/config:/app/config" \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/data:/app/data" \
  timber-cv-api:cpu
```

### 3. Docker Compose (NVIDIA CUDA GPU / FP16)

`docker-compose.yml` builds `Dockerfile.gpu` (`nvidia/cuda:12.4.1-runtime-ubuntu22.04`, CUDA 12.4 PyTorch), mounts `./models`, `./config`, and `./data`, reserves all host GPUs, and configures a `/health` check:

```bash
docker compose up --build -d
```

## CLI Workflows

### Prototype Run (Rear Audit + Video Loading)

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

### Keyframe Extraction

Sample `.mp4`, `.mov`, and `.avi` clips at a fixed FPS into `data/keyframes/<video_stem>/frame_000001.jpg`:

```bash
python scripts/extract_keyframes.py --raw-dir data/raw --out-dir data/keyframes --fps 1.0
```

Optional cap per video: `--max-frames-per-video N`.

### Dataset Preparation & Draft Prelabeling

Build a `YOLOv11-seg` dataset (`images/{train,val}`, `labels/{train,val}`, `data.yaml` with `0: timber`, `1: grapple`, `2: rear_log_end`, and `dataset_manifest.json`) with burst/session timestamp grouping so near-identical burst shots and frames from the same video never leak across splits:

```bash
python scripts/prepare_dataset.py --prelabel --skip-occluded
```

Key flags:
- `--burst-window-sec` (default `120.0`), `--val-ratio` (default `0.2`), `--seed` (default `42`)
- `--val-videos` / `--val-raw-images` for explicit validation splits, `--no-raw-images`, `--max-frames-per-clip`
- `--skip-occluded` with `--min-sharpness` (default `900.0`, 4x4 block median Laplacian variance)
- `--prelabel-conf` (uses `model.conf_threshold` when omitted), `--timber-prelabel-conf` (default `0.06` in `zero_shot` mode), `--rear-stems`

### Fine-Tuning Custom `YOLOv11s-seg`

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

### Training the Video Counter (logs in the grapple)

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

### Yard Log Tag & Painted-ID Reader

Detect yellow circular `SUN` tags, parent log end-face regions, and painted white-ID crops:

```bash
python scripts/run_tag_reader.py --image data/raw/20261212_133406.jpg
```

Flags: `--config`, `--image`, `--output-dir`, `--session-id`, `--min-circularity` (default `0.45`).

### Full-Corpus Evaluation

Run rear audits, all raw videos (with automatic upright orientation -> `landscape_side` / `portrait_side` ROI mapping), zero-shot confidence sweep, and dataset summary into `<output-dir>/reports/eval_summary.{json,md}`:

```bash
python scripts/run_eval.py --output-dir data/outputs/eval
```

Flags: `--config`, `--roi-profile`, `--videos`, `--rear-images`, `--sweep-images`, `--sweep-confs` (default `0.20 0.10 0.05`), `--dataset-manifest`, `--max-seconds`, `--skip-videos`, `--skip-rear`, `--skip-sweep`.

### Scoring the Rear Audit Against Hand-Checked Counts

Every count saved from the demo page is stored in `data/outputs/corrections/`. This script re-runs the audit on the original photo of each record and reports how many of the logs you confirmed it now finds, how many of the logs you had to add by hand it now finds, and how many marks it makes that you did not confirm:

```bash
python scripts/eval_rear_corrections.py
```

Flags: `--config`, `--corrections-dir`, `--session` (score one record), `--with-model` (also run the detector model; off by default because the model finds nothing on these photos). The numbers are only as independent as the records: the pass was tuned on the same three photos, so treat them as a regression check, not as an accuracy estimate for new loads.

### Scoring the Rear Audit Against Tally Sheets (held out)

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

## FastAPI Endpoints

Static artifacts (annotated snapshots, annotated videos, JSON reports) are mounted at `/outputs` from `config.paths.outputs_dir`.

| Method | Path | Input | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | — | Returns `{"status": "ok", "device", "fp16", "mode"}` from the lazy `TimberDetector` singleton |
| `POST` | `/analyze/video` | Multipart `file` (+ optional query `session_id`, `load_id` + `set_index`) | Runs `VideoLoadingPipeline` and returns `TruckSessionReport` fields with `/outputs/...` URLs + `output_urls`; with `load_id` and `set_index` the count becomes that set's bay-camera count |
| `POST` | `/analyze/rear-image` | Multipart `file` (+ optional query `session_id`, `force`) | Runs `RearAuditPipeline` and returns `RearAuditReport` fields with `/outputs/...` URLs + `output_urls`; with query `load_id` and `set_index` the draft count is also attached to that set (not for a photo that is not a log stack) |
| `POST` | `/loads` | JSON `{"plate", "photo_scope" ("cumulative" or "set_only"), "notes"}` | Starts a truck load; returns it with its comparison report |
| `GET` | `/loads`, `/loads/{load_id}` | — | The loads (newest first) with their status, or one load with every set compared, its photos matched, and each photo's sizes checked against the other photos (`sets[].sizes`, `size_picks`; `report.sets[].sizes_corrected`, `sizes_picked`, `sizes_disagree`, `photo_volume_checked_cft`; `report.volume_size_checked_cft`) |
| `POST` | `/loads/{load_id}/sets` | — | Adds the next set |
| `PUT` | `/loads/{load_id}/sets/{n}/video` | JSON `{"count"}` or `{"session_id"}` of a finished video analysis | Sets the bay camera's count for a set |
| `PUT` | `/loads/{load_id}/sets/{n}/size-pick` | JSON `{"index", "reading"}`: the flagged log's number in set n's photo and which reading (0-based, in the order of the log's `sets`) to use, or `"reading": null` to take the choice back | Chooses the size of a log the photos disagree about, for every photo of the load; 400 if the log is not flagged or the photo has not been checked |
| `PUT` | `/loads/{load_id}/sets/{n}/photo` | JSON `{"session_id"}` of a rear photo | Uses a rear photo (its checked count if one was saved) as the photo of a set |
| `POST` | `/analyze/stream` | JSON `{"rtsp_url", "max_seconds", "roi_profile", "session_id"}` | Validates `rtsp://`/`rtsps://`/`http://`/`https://`, runs `VideoLoadingPipeline`, and returns `/outputs/...` URLs + `output_urls` |
| `GET` | `/` | — | Demo page |
| `POST` | `/corrections/rear` | JSON `{"session_id", "marks", "removed_log_ids"}` plus optional `cm_per_px`, `log_length_m`, `scale_source` | Saves a hand-checked rear count (with its quarter-girth `volume`, corrected by `volume_correction_factor`, when the scale and length are given) and, when complete, training labels |
| `POST` | `/export/rear-xlsx` | JSON `{"logs": [{"diameter_cm", "estimated"}], "log_length_m", "vehicle", "party", "date"}` (the last three optional) | Returns the logs as an Excel tally sheet: girths rounded to the whole cm, volumes as formulas, `volume_correction_factor` applied. The file name is in `Content-Disposition` and the total cft in the `X-Total-Cft` header. 1-2000 logs of 1-300 cm and a length up to 30 m; anything outside, or a vehicle or party over 40 characters, is refused with `422` |
| `POST` | `/compare/tally` | Multipart `file` (the tally sheet, `.xlsx` or `.csv`, up to 5 MB) + form `diameters_px` (JSON list of the stack logs' diameters in photo pixels), optional `cm_per_px`, `log_length_m`, `photo_count` (the stack count when some logs have no outline) | The photo's logs compared with the sheet as a group: `sheet` (its logs, heading, totals, warnings) and `comparison` (count, size quantiles, spread and noise, median and cft at the scale, THIN check, plain-language `notes`); `400` with a plain message for a file that is not a tally sheet |
| `POST` | `/analyze/tags` | Multipart `file` | Runs `TagReaderPipeline` and returns tags with `/outputs/...` crop URLs |
| `POST` | `/live/stream` | JSON as `/analyze/stream` (`max_seconds` optional) | Starts a background live analysis; `409` if one is running |
| `POST` | `/live/video` | Multipart `file` (+ optional query `roi_profile`) | Starts a background analysis of an uploaded clip |
| `GET` | `/live`, `/live/frame.jpg` | — | Progress, final report, and latest annotated frame |
| `POST` | `/live/stop` | — | Stops the running analysis and writes its report |

Example stream request:

```bash
curl -X POST http://127.0.0.1:8000/analyze/stream \
  -H "Content-Type: application/json" \
  -d '{"rtsp_url": "rtsp://camera.local/stream1", "max_seconds": 30, "roi_profile": "landscape_side"}'
```

## Configuration & Calibration

All runtime parameters live in [`config/settings.yaml`](config/settings.yaml) and are validated via `load_settings` in [`src/schemas.py`](src/schemas.py):

- **`model.mode`**: `"zero_shot"` (`yolov8s-worldv2.pt` + `mobile_sam.pt`) or `"custom"` (`models/best.pt`). It applies to photos, and to videos unless `video.detector_mode` names another model.
- **`video.detector_mode`**: `"custom"` (the shipped setting), `"zero_shot"`, or `null` (follow `model.mode`).
- **`loads.count_tolerance_logs` / `loads.count_tolerance_pct`**: how far the bay-camera and phone-photo counts of a set may differ before the set is flagged (the larger of the two; default 1 log or 5%).
- **`loads.match_photos`**: match each photo's logs with the previous photo's to find the new logs of a set (default `true`); `false` always subtracts the counts.
- **`video.counting_mode`**: `"hybrid"` (default; runs `"bed_delta"` first and falls back to `"grapple_drop"` if bed logs are occluded), `"bed_delta"`, or `"grapple_drop"`.
- **`video.roi_polygon_norm`**: the fixed-camera truck-bay zone; mark it with `scripts/set_roi.py`.
- **`video.roi_profiles` & `video.active_roi_profile`**: Built-in normalized ROI presets for `landscape_side`, `portrait_side`, and `overhead`, plus fallback `roi_polygon_norm` / explicit pixel `roi_polygon`.
- **Metric Bed Calibration (`src/geometry.py`)**: Use `calibrate_homography_from_bed_dimensions(src_points, bed_length_m, bed_width_m, pixels_per_meter=200.0)` with four measured truck-bed corner image points to compute `(homography_3x3, rectified_pixel_to_meter)` for `geometry.homography_src_points`, `geometry.homography_dst_points`, and `geometry.pixel_to_meter`.

## Baseline Evaluation Summary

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
