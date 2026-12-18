"""Train a custom YOLOv11-seg model on a prepared timber segmentation dataset."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
import yaml  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def _resolve_input_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute() or path.exists():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else path


def _resolve_output_path(path_str: str, default_value: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    if path_str == default_value and Path.cwd() != PROJECT_ROOT and not Path("models").exists():
        return PROJECT_ROOT / path
    return path


def _resolve_device(device_pref: str) -> str:
    pref = device_pref.strip()
    if pref.lower() == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return pref


def _validate_dataset_yaml(data_yaml: Path) -> dict[str, int]:
    """Validate dataset YAML existence and report split image/label counts."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    base_raw = payload.get("path")
    # A missing `path:` means "the folder holding the YAML". Resolve it as-is: joining a
    # relative YAML folder onto itself doubles the path (data/video_dataset/data/video_dataset).
    base_dir = Path(base_raw) if base_raw else data_yaml.parent
    if not base_dir.is_absolute():
        base_dir = (base_dir if not base_raw else data_yaml.parent / base_dir).resolve()

    stats: dict[str, int] = {}
    for split in ("train", "val"):
        rel_split = payload.get(split)
        if not rel_split:
            raise ValueError(f"Dataset YAML missing '{split}' entry: {data_yaml}")
        img_dir = Path(rel_split)
        if not img_dir.is_absolute():
            img_dir = base_dir / img_dir
        if not img_dir.exists():
            raise FileNotFoundError(f"Dataset '{split}' images directory missing: {img_dir}")
        images = [
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not images:
            raise ValueError(f"Dataset '{split}' directory has no images: {img_dir}")

        lbl_dir = img_dir.parent.parent / "labels" / img_dir.name
        non_empty_labels = 0
        if lbl_dir.exists():
            for lbl_path in lbl_dir.glob("*.txt"):
                if lbl_path.read_text(encoding="utf-8").strip():
                    non_empty_labels += 1
        stats[f"{split}_images"] = len(images)
        stats[f"{split}_labels"] = non_empty_labels

    if stats.get("train_labels", 0) == 0:
        raise ValueError(
            "No non-empty training label .txt files found. "
            "Run prepare_dataset.py --prelabel and review/complete annotations before training."
        )
    return stats


def _find_trained_weights(yolo_model: Any, train_results: Any) -> Path:
    """Locate best.pt (or fallback last.pt) produced by Ultralytics training."""
    candidates: list[Path] = []
    trainer = getattr(yolo_model, "trainer", None)
    if trainer is not None:
        for attr in ("best", "last"):
            val = getattr(trainer, attr, None)
            if val:
                candidates.append(Path(val))
        save_dir = getattr(trainer, "save_dir", None)
        if save_dir:
            candidates.append(Path(save_dir) / "weights" / "best.pt")
            candidates.append(Path(save_dir) / "weights" / "last.pt")

    save_dir_res = getattr(train_results, "save_dir", None)
    if save_dir_res:
        candidates.append(Path(save_dir_res) / "weights" / "best.pt")
        candidates.append(Path(save_dir_res) / "weights" / "last.pt")

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Training finished but best/last weights were not found in {[str(c) for c in candidates]}"
    )


def train_yolo_seg(
    data_yaml: Path,
    model_weights: str = "yolo11s-seg.pt",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "auto",
    output_path: Path = Path("models/best.pt"),
    project: str = "runs/segment",
    name: str = "timber_yolo11s_seg",
    patience: int = 20,
    workers: int = 4,
) -> Path:
    """Train YOLOv11-seg on ``data_yaml`` and copy the best checkpoint to ``output_path``."""
    from ultralytics import YOLO

    stats = _validate_dataset_yaml(data_yaml)
    resolved_device = _resolve_device(device)
    print(
        f"[train] data={data_yaml} model={model_weights} epochs={epochs} "
        f"imgsz={imgsz} batch={batch} device={resolved_device} stats={stats}"
    )

    yolo = YOLO(model_weights)
    results = yolo.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=resolved_device,
        project=project,
        name=name,
        patience=patience,
        workers=workers,
        exist_ok=True,
    )

    best_weights = _find_trained_weights(yolo, results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if best_weights.resolve() != output_path.resolve():
        shutil.copy2(best_weights, output_path)
    print(f"[train] Exported trained weights to {output_path}")
    return output_path


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for YOLOv11-seg fine-tuning."""
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv11-seg on the prepared timber loading dataset."
    )
    parser.add_argument(
        "--data",
        default="data/dataset/data.yaml",
        help="Path to YOLO dataset data.yaml (default: data/dataset/data.yaml).",
    )
    parser.add_argument(
        "--model",
        default="yolo11s-seg.pt",
        help="Base Ultralytics segmentation checkpoint (default: yolo11s-seg.pt).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training image size (default: 640).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size (default: 16).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Training device ('auto', 'cpu', '0', etc.; default: auto).",
    )
    parser.add_argument(
        "--output",
        default="models/best.pt",
        help="Destination path for exported best weights (default: models/best.pt).",
    )
    parser.add_argument(
        "--project",
        default="runs/segment",
        help="Ultralytics training output project dir (default: runs/segment).",
    )
    parser.add_argument(
        "--name",
        default="timber_yolo11s_seg",
        help="Ultralytics training run name (default: timber_yolo11s_seg).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience epochs (default: 20).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="DataLoader worker processes (default: 4).",
    )
    args = parser.parse_args(argv)
    if args.epochs <= 0:
        parser.error("--epochs must be positive.")
    if args.imgsz <= 0:
        parser.error("--imgsz must be positive.")
    if args.batch <= 0:
        parser.error("--batch must be positive.")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for training YOLOv11-seg."""
    args = parse_args(argv)
    try:
        train_yolo_seg(
            data_yaml=_resolve_input_path(args.data),
            model_weights=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            output_path=_resolve_output_path(args.output, "models/best.pt"),
            project=args.project,
            name=args.name,
            patience=args.patience,
            workers=args.workers,
        )
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
