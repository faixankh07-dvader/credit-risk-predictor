"""Assemble the folder to upload to a Hugging Face Docker Space (the prediction API only).

    python deploy/prepare_hf_space.py

Output: build/hf_space/  (README.md with the Space settings, Dockerfile, api/, src/, models/, requirements-api.txt)
Upload the CONTENTS of that folder to the Space (browser upload or git). The folder is rebuilt from the
repository every time, so nothing in it is edited by hand.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "hf_space"

README = """---
title: Credit Default Risk API
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
---

# Credit Default Risk API

FastAPI service that estimates the probability that a credit card customer defaults next month.
Open `/docs` for the interactive documentation, `/health` for a status check and `/model-info` for model details.

Learning project, not a lending tool. Source code, model card and tests:
https://github.com/faixankh07-dvader/credit-risk-predictor
"""

# Hugging Face runs Docker Spaces as user 1000 and routes traffic to `app_port` (8000, set above).
DOCKERFILE = """FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user requirements-api.txt .
RUN pip install --no-cache-dir --user -r requirements-api.txt

COPY --chown=user api/ api/
COPY --chown=user src/ src/
COPY --chown=user models/ models/

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
"""

MODEL_FILES = ["champion.joblib", "champion_metadata.json", "reference_values.json"]


def main():
    missing = [f for f in MODEL_FILES if not (ROOT / "models" / f).exists()]
    if missing:
        sys.exit(f"Missing files in models/: {missing}")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    shutil.copytree(ROOT / "api", OUT / "api", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (OUT / "src").mkdir()
    for name in ("__init__.py", "preprocess.py"):       # the saved model refers to src.preprocess.clean_codes
        shutil.copy(ROOT / "src" / name, OUT / "src" / name)
    (OUT / "models").mkdir()
    for name in MODEL_FILES:
        shutil.copy(ROOT / "models" / name, OUT / "models" / name)
    shutil.copy(ROOT / "requirements-api.txt", OUT / "requirements-api.txt")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    (OUT / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")

    print(f"Wrote {OUT}")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print("  ", p.relative_to(OUT).as_posix())


if __name__ == "__main__":
    main()
