"""Shared project paths, resolved from this file rather than the working directory."""

from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent


def project_path(*parts: str) -> Path:
    return REPO_ROOT.joinpath(*parts)
