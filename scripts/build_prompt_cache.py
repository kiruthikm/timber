"""Save the zero-shot text embeddings once so the app never has to load CLIP again."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLOWorld  # noqa: E402

from src.detector import PROMPT_CACHE_DIR, TimberDetector, apply_prompts  # noqa: E402
from src.schemas import load_settings  # noqa: E402

# The role sets the pipelines ask for (see rear_audit.py and video_pipeline.py).
ROLE_SETS = (("rear_log_end",), ("timber", "grapple"))


def main() -> int:
    config = load_settings(PROJECT_ROOT / "config" / "settings.yaml")
    weights = config.model.yolo_world_weights
    local = PROJECT_ROOT / "models" / weights
    model = YOLOWorld(str(local) if local.exists() else weights)

    # Only the prompt helper is needed, so the SAM model is never loaded.
    helper = TimberDetector.__new__(TimberDetector)
    helper.config = config
    for roles in ROLE_SETS:
        prompts, _ = helper._build_prompt_mapping(roles)
        apply_prompts(model, weights, prompts)
        print(f"Ready: {', '.join(roles)} ({len(prompts)} prompts)")
    print(f"Saved in {PROMPT_CACHE_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
