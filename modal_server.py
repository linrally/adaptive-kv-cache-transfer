import os
import secrets
import subprocess
import modal

REPO = "https://github.com/linrally/adaptive-kv-cache-transfer"
DIR = "/data/repo"
VENV = "/opt/venv"

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .pip_install("uv")
    .env({"UV_PROJECT_ENVIRONMENT": VENV})
    .add_local_file("pyproject.toml", "/build/pyproject.toml", copy=True)
    .add_local_file("uv.lock", "/build/uv.lock", copy=True)
    .run_commands(
        "cd /build && uv sync --frozen --no-install-project"
    )
)

app = modal.App("adakv", image=image)

coqa_volume = modal.Volume.from_name(
    "coqa-shared-data", create_if_missing=True, version=2,
)

volume = modal.Volume.from_name(
    "ece661-adakv", create_if_missing=True
)


# L4: fits the top-k fit's float64 statistics (~9 GB) and matches the GPU
# experiment 3 was timed on, so latency numbers are comparable.
@app.function(
    gpu="L4",
    volumes={"/data": volume, "/coqa-data": coqa_volume,},
    secrets=[modal.Secret.from_dotenv()],
    timeout=10800,
)
def run_jupyter():
    subprocess.run([
        "git", "config", "--global",
        "credential.https://github.com.helper",
        '!f() { echo username=x-access-token; echo password="$GITHUB_TOKEN"; }; f',
    ], check=True)

    if not os.path.exists(f"{DIR}/.git"):
        subprocess.run(["git", "clone", REPO, DIR], check=True)

    os.chdir(DIR)

    token = secrets.token_urlsafe(32)

    with modal.forward(8888) as tunnel:
        print(f"{tunnel.url}/?token={token}", flush=True)

        try:
            subprocess.run([
                f"{VENV}/bin/jupyter", "notebook",
                "--no-browser",
                "--allow-root",
                "--ip=0.0.0.0",
                "--port=8888",
                "--ServerApp.port_retries=0",
                "--ServerApp.allow_remote_access=True",
            ], env={
                **os.environ,
                "JUPYTER_TOKEN": token,
                "PATH": f"{VENV}/bin:{os.environ['PATH']}",
            }, check=True)
        finally:
            volume.commit()
