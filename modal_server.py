import os
import secrets
import subprocess
import modal

REPO = "https://github.com/linrally/adaptive-kv-cache-transfer"
DIR = "/data/repo"

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .pip_install("uv", force_build=True)
)

app = modal.App("adakv", image=image)

volume = modal.Volume.from_name(
    "ece661-adakv", create_if_missing=True
)


@app.function(
    gpu="T4",
    volumes={"/data": volume},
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
    subprocess.run(["uv", "sync"], check=True)

    token = secrets.token_urlsafe(32)

    with modal.forward(8888) as tunnel:
        print(f"{tunnel.url}/?token={token}")

        try:
            subprocess.run([
                "uv", "run", "jupyter", "notebook",
                "--no-browser",
                "--allow-root",
                "--ip=0.0.0.0",
                "--port=8888",
                "--ServerApp.allow_remote_access=True",
            ], env={**os.environ, "JUPYTER_TOKEN": token}, check=True)
        finally:
            volume.commit()
