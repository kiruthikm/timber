# Installation

[← Back to the README](../README.md)

Three ways to run the service: a local Python environment, Docker on CPU, or Docker Compose on an NVIDIA GPU.

## 1. Local Python Setup (Python 3.11 / 3.12)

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

**On a new computer:** `git clone <repo url>` already includes `models/best.pt` (the trained video counter) and `models/prompt_cache/`, so skip `build_prompt_cache.py`. The larger zero-shot weights (`mobile_sam.pt`, `yolov8s-worldv2.pt`) are not in git and download on first use, so run the rear-photo tab once while online. Site clips and the training dataset (`data/`) are not in git either: copy `data/video_dataset/` over by hand if you want to retrain.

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


## 2. Docker (CPU)

```bash
docker build -t timber-cv-api:cpu .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/config:/app/config" \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/data:/app/data" \
  timber-cv-api:cpu
```

## 3. Docker Compose (NVIDIA CUDA GPU / FP16)

`docker-compose.yml` builds `Dockerfile.gpu` (`nvidia/cuda:12.4.1-runtime-ubuntu22.04`, CUDA 12.4 PyTorch), mounts `./models`, `./config`, and `./data`, reserves all host GPUs, and configures a `/health` check:

```bash
docker compose up --build -d
```
