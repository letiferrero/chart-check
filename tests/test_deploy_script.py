"""scripts/deploy.sh in a throwaway repository, with docker, gcloud and curl replaced by stubs."""
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "deploy.sh"

STUB = """#!/usr/bin/env bash
echo "$(basename "$0") $*" >> "$STUB_LOG"
if [[ "$(basename "$0")" == docker && "$1" == build ]]; then
  cat > "$STUB_TARS/$(ls "$STUB_TARS" | wc -l | tr -d ' ').tar"
fi
if [[ "$(basename "$0")" == gcloud && "$3" == describe ]]; then echo "https://$4.example"; fi
if [[ "$(basename "$0")" == curl ]]; then echo ok; fi
"""

pytestmark = pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None,
                                reason="needs git and bash")


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    for name in ["scripts/deploy.sh", "Dockerfile", "src/chart_check/app.py", "frontend/Dockerfile",
                 "pyproject.toml", ".gitignore"]:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(SCRIPT.read_text() if name == "scripts/deploy.sh" else
                        ".env\nraw_data/\n" if name == ".gitignore" else f"# {name}\n")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ["docker", "gcloud", "curl"]:
        (bin_dir / tool).write_text(STUB)
        (bin_dir / tool).chmod(0o755)
    (tmp_path / "tars").mkdir()
    return repo


def deploy(repo, **env):
    tmp = repo.parent
    environment = {**os.environ, "PATH": f"{tmp / 'bin'}:{os.environ['PATH']}",
                   "STUB_LOG": str(tmp / "log"), "STUB_TARS": str(tmp / "tars"), **env}
    environment.pop("SUPPORTED_MODELS", None) if "SUPPORTED_MODELS" not in env else None
    result = subprocess.run(["bash", "scripts/deploy.sh"], cwd=repo, env=environment,
                            capture_output=True, text=True)
    log = (tmp / "log").read_text().splitlines() if (tmp / "log").exists() else []
    return result, log


def built_files(repo):
    names = []
    for tar in sorted((repo.parent / "tars").iterdir()):
        with tarfile.open(tar) as archive:
            names.append(sorted(m.name for m in archive.getmembers() if m.isfile()))
    return names


def test_deploys_without_supported_models(repo):
    result, log = deploy(repo)
    assert result.returncode == 0, result.stderr
    backend = next(line for line in log if line.startswith("gcloud run deploy chart-check-backend"))
    assert "--update-env-vars" not in backend
    frontend = next(line for line in log if line.startswith("gcloud run deploy chart-check-frontend"))
    assert "CHART_CHECK_URL=https://chart-check-backend.example/check-chart" in frontend
    assert "CHART_MEDIA_URL=https://chart-check-backend.example/media" in frontend
    assert "check-axis" not in frontend


def test_passes_supported_models(repo):
    result, log = deploy(repo, SUPPORTED_MODELS="a,b")
    assert result.returncode == 0, result.stderr
    backend = next(line for line in log if line.startswith("gcloud run deploy chart-check-backend"))
    assert "--update-env-vars ^@^SUPPORTED_MODELS=a,b" in backend


def test_dry_run_builds_and_deploys_nothing(repo):
    result, log = deploy(repo, DRY_RUN="1")
    assert result.returncode == 0, result.stderr
    assert not any(line.startswith(("docker", "gcloud run deploy")) for line in log)
    assert "git archive" in result.stdout


def test_refuses_an_untracked_file_in_the_build_context(repo):
    (repo / "src" / "chart_check" / "new.py").write_text("print('not committed')\n")
    result, log = deploy(repo)
    assert result.returncode == 1
    assert "src/chart_check/new.py" in result.stderr
    assert log == []                                     # nothing built, pushed or deployed


def test_refuses_an_uncommitted_change(repo):
    (repo / "Dockerfile").write_text("# changed\n")
    result, log = deploy(repo)
    assert result.returncode == 1 and log == []


def test_images_hold_only_the_commit(repo):
    (repo / "notes.txt").write_text("untracked, outside the build inputs\n")
    (repo / "src" / ".env").write_text("SECRET=1\n")      # ignored
    result, _ = deploy(repo)
    assert result.returncode == 0, result.stderr
    backend, frontend = built_files(repo)
    assert "src/chart_check/app.py" in backend
    assert "notes.txt" not in backend and "src/.env" not in backend
    assert frontend == ["Dockerfile"]                    # the frontend folder only
