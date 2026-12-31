"""Verification tests for Dockerfile and requirements.txt consistency."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMPORT_TO_PIP_PKG = {
    "PIL": "pillow",
    "cv2": "opencv-python",
    "yaml": "pyyaml",
    "dotenv": "python-dotenv",
    "psycopg_pool": "psycopg-pool",
}

LOCAL_MODULES = {
    "src", "scripts", "detector", "geometry", "rear_audit", "schemas", "sam_decoder", "video_pipeline", "tag_reader",
    "calibrate_volume", "prepare_dataset", "run_eval", "split_video_dataset",
}
OPTIONAL_MODULES = {"rapidocr_onnxruntime", "pytesseract"}  # older OCR fallbacks


def _parse_req_names(req_path: Path) -> set[str]:
    names: set[str] = set()
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pkg = re.split(r"[<>=!~@\[\s;]+", line, maxsplit=1)[0].strip().lower()
        if pkg:
            names.add(pkg)
    return names


def test_dockerfile_and_requirements_consistency() -> None:
    """Dockerfile exposes API, installs CV system deps, and matches requirements.txt."""
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    req_names = _parse_req_names(PROJECT_ROOT / "requirements.txt")

    assert "FROM python:3.11" in dockerfile
    for sys_pkg in ("libgl1", "libglib2.0-0", "ffmpeg", "git"):
        assert sys_pkg in dockerfile, f"Missing system package {sys_pkg} in Dockerfile"
    assert "COPY requirements.txt" in dockerfile
    assert "pip install -r requirements.txt" in dockerfile
    assert "COPY config/" in dockerfile
    assert "COPY src/" in dockerfile
    assert "COPY scripts/" in dockerfile
    assert "EXPOSE 8000" in dockerfile
    assert "src.api:app" in dockerfile

    for expected_pip in (
        "ultralytics",
        "supervision",
        "opencv-python",
        "numpy",
        "fastapi",
        "uvicorn",
        "python-multipart",
        "pydantic",
        "pyyaml",
        "pillow",
        "pytest",
        "httpx",
        "clip",
    ):
        assert expected_pip in req_names, f"Missing {expected_pip} in requirements.txt"

    # Check every third-party top-level import across src/ and scripts/ is covered.
    stdlib = sys.stdlib_module_names
    imported_top: set[str] = set()
    for py_file in list((PROJECT_ROOT / "src").rglob("*.py")) + list(
        (PROJECT_ROOT / "scripts").glob("*.py")
    ):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_top.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_top.add(node.module.split(".")[0])

    for mod in imported_top:
        if mod in stdlib or mod in LOCAL_MODULES or mod in OPTIONAL_MODULES or mod == "__future__":
            continue
        pip_name = IMPORT_TO_PIP_PKG.get(mod, mod.lower())
        # torch is pulled in transitively by ultralytics
        if pip_name == "torch":
            assert "ultralytics" in req_names
        else:
            assert pip_name in req_names, f"Imported module '{mod}' not in requirements.txt"


def test_gpu_dockerfile_and_compose_consistency() -> None:
    """Dockerfile.gpu and docker-compose.yml align on CUDA base, volumes, port, and healthcheck."""
    gpu_dockerfile = (PROJECT_ROOT / "Dockerfile.gpu").read_text(encoding="utf-8")
    assert "FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04" in gpu_dockerfile
    for token in ("python3.11", "libgl1", "libglib2.0-0", "ffmpeg", "git", "cu124", "requirements.txt", "EXPOSE 8000", "src.api:app"):
        assert token in gpu_dockerfile, f"Missing {token} in Dockerfile.gpu"

    compose_data = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    svc = compose_data["services"]["timber-api"]
    assert svc["build"]["dockerfile"] == "Dockerfile.gpu"
    assert "8000:8000" in svc["ports"]
    assert "./models:/app/models" in svc["volumes"]
    assert "./config:/app/config" in svc["volumes"]
    assert "./data:/app/data" in svc["volumes"]
    assert "/health" in " ".join(svc["healthcheck"]["test"])
    devices = svc["deploy"]["resources"]["reservations"]["devices"]
    assert any(d.get("driver") == "nvidia" for d in devices)
