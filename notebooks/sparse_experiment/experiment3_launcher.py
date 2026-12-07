
import os
import secrets
import shutil
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "sparse_experiment_notebook.ipynb"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.57.3",
        "tokenizers==0.22.2",
        "jinja2==3.1.6",
        "numpy==2.2.6",
        "pandas==2.3.3",
        "notebook==7.4.5",
        "ipykernel==6.30.1",
        "modal==1.7.0",
    )
    .env({"HF_HOME": "/data/huggingface_models", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(str(NOTEBOOK), "/opt/sparse_experiment.ipynb", copy=True)
)
app = modal.App("experiment3-notebook", image=image)
# These names are looked up in YOUR currently selected workspace/environment.
# Refuse to create empty lookalike volumes when the wrong profile is selected.
output_volume = modal.Volume.from_name("ece661-adakv")
coqa_volume = modal.Volume.from_name("coqa-shared-data")


@app.function(
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=4 * 60 * 60,
    max_containers=1,
    volumes={"/data": output_volume, "/coqa": coqa_volume},
)
def run_jupyter(fresh: bool = False):
    # Keep edited work across restarts. --fresh saves a backup before refreshing.
    work = Path("/data/sparse_experiment_notebook")
    work.mkdir(parents=True, exist_ok=True)
    notebook = work / "sparse_experiment_notebook.ipynb"
    if fresh or not notebook.exists():
        if notebook.exists():
            backup = work / f"sparse_experiment_backup_{secrets.token_hex(4)}.ipynb"
            shutil.copy2(notebook, backup)
            print("Saved previous working notebook:", backup, flush=True)
        shutil.copy2("/opt/sparse_experiment.ipynb", notebook)
    else:
        print("Reusing saved working notebook:", notebook, flush=True)
        print("To load an updated local notebook, rerun this launcher with --fresh; it saves a backup first.", flush=True)
    # Always expose the latest uploaded original separately, without replacing edits.
    shutil.copy2("/opt/sparse_experiment.ipynb", work / "sparse_experiment_uploaded_original.ipynb")
    output_volume.commit()
    token = secrets.token_urlsafe(32)
    with modal.forward(8888) as tunnel:
        print(f"Open {tunnel.url}/tree/sparse_experiment_notebook?token={token}", flush=True)
        print("Open sparse_experiment_notebook.ipynb. Stop this terminal run to stop GPU billing.", flush=True)
        try:
            subprocess.run(
                ["jupyter", "notebook", "--no-browser", "--allow-root", "--ip=0.0.0.0",
                 "--port=8888", "--ServerApp.port_retries=0", "--ServerApp.allow_remote_access=True",
                 "--ServerApp.root_dir=/data"],
                env={**os.environ, "JUPYTER_TOKEN": token}, check=True,
            )
        finally:
            output_volume.commit()


@app.local_entrypoint()
def main(fresh: bool = False):
    run_jupyter.remote(fresh=fresh)
