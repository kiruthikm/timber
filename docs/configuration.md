# Configuration and calibration

[← Back to the README](../README.md)

All runtime parameters live in [`config/settings.yaml`](../config/settings.yaml) and are validated via `load_settings` in [`src/schemas.py`](../src/schemas.py):

- **`model.mode`**: `"zero_shot"` (`yolov8s-worldv2.pt` + `mobile_sam.pt`) or `"custom"` (`models/best.pt`). It applies to photos, and to videos unless `video.detector_mode` names another model.
- **`video.detector_mode`**: `"custom"` (the shipped setting), `"zero_shot"`, or `null` (follow `model.mode`).
- **`loads.count_tolerance_logs` / `loads.count_tolerance_pct`**: how far the bay-camera and phone-photo counts of a set may differ before the set is flagged (the larger of the two; default 1 log or 5%).
- **`loads.match_photos`**: match each photo's logs with the previous photo's to find the new logs of a set (default `true`); `false` always subtracts the counts.
- **`video.counting_mode`**: `"hybrid"` (default; runs `"bed_delta"` first and falls back to `"grapple_drop"` if bed logs are occluded), `"bed_delta"`, or `"grapple_drop"`.
- **`video.roi_polygon_norm`**: the fixed-camera truck-bay zone; mark it with `scripts/set_roi.py`.
- **`video.roi_profiles` & `video.active_roi_profile`**: Built-in normalized ROI presets for `landscape_side`, `portrait_side`, and `overhead`, plus fallback `roi_polygon_norm` / explicit pixel `roi_polygon`.
- **Metric Bed Calibration (`src/geometry.py`)**: Use `calibrate_homography_from_bed_dimensions(src_points, bed_length_m, bed_width_m, pixels_per_meter=200.0)` with four measured truck-bed corner image points to compute `(homography_3x3, rectified_pixel_to_meter)` for `geometry.homography_src_points`, `geometry.homography_dst_points`, and `geometry.pixel_to_meter`.
