# FastAPI endpoints

[← Back to the README](../README.md)

Interactive OpenAPI docs are served at `/docs` when the service is running.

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
