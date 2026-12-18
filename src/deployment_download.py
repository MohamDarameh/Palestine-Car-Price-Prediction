"""Download only approved app assets from a private, revision-pinned HF dataset.

No upload, training-data access, package installation, or deserialization occurs here.
"""

from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from src.deployment_assets import (
    BUNDLE, CATALOG, EXPLORATION, catalog_counts, load_reference, validate_exploration,
)
from src.model_artifacts import PINS

MODELS = {f"models/{stem}.joblib": PINS[stem] for stem in (
    "tuned_svr", "real_training_only_linear_regression", "tuned_decision_tree",
    "tuned_random_forest", "tuned_xgboost",
)}
REQUIRED = {CATALOG, EXPLORATION, *MODELS}
OPTIONAL = {"models/conformal_v1.joblib", "models/conformal_v1.json"}


class _PrivateRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Insecure artifact redirect refused")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and urlsplit(req.full_url).netloc != urlsplit(newurl).netloc:
            # Signed CDN URLs authorize themselves; never forward the HF token.
            redirected.remove_header("Authorization")
        return redirected


def _fetch(url, token, limit):
    request = Request(url, headers={"Authorization": f"Bearer {token}"})
    with build_opener(_PrivateRedirect()).open(request, timeout=60) as response:
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Artifact exceeds expected size")
    return raw


def _write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(raw)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def prepare_bundle(root, *, repo_id, revision, token, manifest_sha256):
    """Install a known manifest. Existing matching files need no network request."""
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repo_id)
            or not re.fullmatch(r"[0-9a-f]{40}", revision)
            or not re.fullmatch(r"[0-9a-f]{64}", manifest_sha256)
            or not token.strip()):
        raise ValueError("Invalid private artifact settings")
    base = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/"
    destination = Path(root) / BUNDLE
    manifest_path = destination / "manifest.json"
    raw = manifest_path.read_bytes() if manifest_path.is_file() else b""
    if sha256(raw).hexdigest() != manifest_sha256:
        raw = _fetch(base + "manifest.json", token, 64 * 1024)
    if sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("Unapproved deployment manifest")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or set(manifest) != {"schema_version", "files"} or manifest["schema_version"] != 1:
        raise ValueError("Unsupported deployment manifest")
    files = manifest["files"]
    if not isinstance(files, dict) or not REQUIRED <= files.keys() or not files.keys() <= REQUIRED | OPTIONAL:
        raise ValueError("Deployment manifest contains missing or unapproved paths")
    if bool(OPTIONAL & files.keys()) and not OPTIONAL <= files.keys():
        raise ValueError("Incomplete optional interval artifacts")
    for name, info in files.items():
        if (not isinstance(info, dict) or set(info) != {"sha256", "bytes"}
                or not isinstance(info["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", info["sha256"])
                or type(info["bytes"]) is not int or not 0 < info["bytes"] <= 256 * 1024 * 1024):
            raise ValueError("Invalid artifact descriptor")
        if name in MODELS and info["sha256"] != MODELS[name]:
            raise ValueError("Unapproved prediction model")
    for name, info in files.items():
        path = destination / name
        existing = path.read_bytes() if path.is_file() else b""
        if len(existing) == info["bytes"] and sha256(existing).hexdigest() == info["sha256"]:
            continue
        blob = _fetch(base + name, token, info["bytes"])
        if len(blob) != info["bytes"] or sha256(blob).hexdigest() != info["sha256"]:
            raise ValueError("Artifact integrity check failed")
        _write(path, blob)
    catalog = load_reference(destination / CATALOG, "vehicle_catalog")
    catalog_counts(catalog)
    exploration = validate_exploration(load_reference(destination / EXPLORATION, "exploration"))
    if (catalog["train_rows"] != exploration["train_rows"]
            or catalog["source_hashes"] != exploration["source_hashes"]):
        raise ValueError("References come from different training sources")
    _write(manifest_path, raw)
