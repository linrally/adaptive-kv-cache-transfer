"""Launch notebooks/predictor/handoff_predictor.ipynb on its own Modal GPU.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

import modal

APP_NAME = "ece661-predictor-notebook"
GPU = "L4"  # Separate GPU allocation; change if you need a different GPU.
SESSION_SECONDS = 8 * 60 * 60
PORT = 8888
LOCAL_NOTEBOOK = Path(__file__).resolve().with_name("handoff_predictor.ipynb")
SEED_NOTEBOOK = Path("/root/predictor_seed/handoff_predictor.ipynb")
SESSION_ROOT = Path("/data/predictor_notebook/sessions")
DATA_ROOT = Path("/coqa/coqa_shared_v1")

# Existing volumes only: a misspelled/missing volume fails instead of creating
# an empty replacement. Prepared data is read-only in this container.
outputs = modal.Volume.from_name("ece661-adakv")
prepared_data = modal.Volume.from_name("coqa-shared-data", version=2)

# Transformers/tokenizers/Jinja match the supplied preparation script.
# Torch and analysis/UI packages are explicit pins for this NEW environment;
# the original experiment3_launcher.py was not provided, so this is not a claim
# that its entire package environment is identical. Record versions in results.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.57.3",
        "tokenizers==0.22.2",
        "jinja2==3.1.6",
        "numpy==2.2.6",
        "scikit-learn==1.7.2",
        "joblib==1.5.2",
        "matplotlib==3.10.7",
        "pandas==2.3.3",
        "jupyterlab==4.4.10",
        "ipykernel==6.30.1",
        f"modal=={importlib.metadata.version('modal')}",
    )
    .env({
        "HF_HOME": "/data/predictor_hf_home",
        "TOKENIZERS_PARALLELISM": "false",
        "MPLBACKEND": "Agg",
        "PYTHONUNBUFFERED": "1",
    })
    # Resolve relative to this launcher, independent of the terminal's cwd.
    # Every launch packages the notebook currently on your laptop.
    .add_local_file(str(LOCAL_NOTEBOOK), str(SEED_NOTEBOOK), copy=True)
)
app = modal.App(APP_NAME)


def prepare_session(seed_path=SEED_NOTEBOOK, session_root=SESSION_ROOT):
    """Copy this launch's exact local notebook without overwriting older edits."""
    content = Path(seed_path).read_bytes()
    notebook = json.loads(content)
    if notebook.get("nbformat") != 4 or "cells" not in notebook:
        raise ValueError("handoff_predictor.ipynb is not a valid v4 notebook")
    digest = hashlib.sha256(content).hexdigest()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(session_root) / f"{stamp}_{digest[:8]}_{secrets.token_hex(3)}"
    folder.mkdir(parents=True, exist_ok=False)
    destination = folder / "handoff_predictor.ipynb"
    shutil.copy2(seed_path, destination)
    (folder / "launcher_session.json").write_text(json.dumps({
        "app": APP_NAME, "notebook_sha256": digest,
        "gpu_requested": GPU, "session_limit_seconds": SESSION_SECONDS,
        "source": "notebook uploaded beside predictor_launcher.py",
        "notebook": str(destination),
    }, indent=2) + "\n")
    return folder, digest


def wait_for_jupyter(process, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Jupyter exited during startup: {process.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", PORT), timeout=1):
                return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError("Jupyter did not start within 60 seconds; inspect its logs")


@app.function(
    image=image,
    gpu=GPU,
    cpu=4,
    memory=16384,
    timeout=SESSION_SECONDS,
    max_containers=1,
    volumes={
        "/data": outputs,
        "/coqa": prepared_data.with_mount_options(read_only=True),
    },
)
def notebook():
    import torch

    manifest = DATA_ROOT / "split_and_usage_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Prepared data missing: {manifest}. Use the same Modal workspace "
            "and environment as experiment 3; do not rerun split preparation.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This notebook requires a BF16-capable GPU")
    folder, digest = prepare_session()
    outputs.commit()
    token = secrets.token_urlsafe(32)
    command = [
        sys.executable, "-m", "jupyter", "lab",
        "--no-browser", "--allow-root", "--ip=0.0.0.0", f"--port={PORT}",
        "--ServerApp.port_retries=0",
        "--ServerApp.allow_remote_access=True",
        f"--ServerApp.root_dir={folder}",
    ]
    process = None
    try:
        with modal.forward(PORT) as tunnel:
            process = subprocess.Popen(
                command, cwd=folder,
                env={**os.environ, "JUPYTER_TOKEN": token, "SHELL": "/bin/bash"},
            )
            wait_for_jupyter(process)
            print(f"Predictor GPU: {torch.cuda.get_device_name(0)}", flush=True)
            print(f"Notebook SHA-256: {digest}", flush=True)
            print(f"Persistent session: {folder}", flush=True)
            print("Open this predictor notebook URL:", flush=True)
            print(f"{tunnel.url}/lab/tree/handoff_predictor.ipynb?token={token}", flush=True)
            print("No cells have been executed. Keep this terminal running.", flush=True)
            try:
                code = process.wait(timeout=SESSION_SECONDS - 90)
            except subprocess.TimeoutExpired:
                print("Session time limit reached; stopping Jupyter.", flush=True)
            else:
                if code:
                    raise RuntimeError(f"Jupyter exited with status {code}")
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        outputs.commit()


@app.local_entrypoint()
def main():
    if not LOCAL_NOTEBOOK.is_file():
        raise FileNotFoundError(f"Put handoff_predictor.ipynb beside {__file__}")
    notebook.remote()
