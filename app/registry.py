"""File-based model registry, one per profile: immutable versions, checksums, atomic promote and rollback."""
import hashlib
import json
import os

from . import profiles
from .config import ARTIFACTS


def root(profile=None):
    return ARTIFACTS / "registry" / (profile or profiles.active().name)


def _atomic_write(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pointer(profile=None) -> dict:
    path = root(profile) / "current.json"
    return json.loads(path.read_text()) if path.exists() else {"version": None, "history": []}


def current_version(profile=None):
    return pointer(profile)["version"]


def version_dir(version=None, profile=None):
    version = version or current_version(profile)
    if not version:
        raise FileNotFoundError("No promoted model. Run: python -m pipeline.run")
    return root(profile) / version


def manifest(version=None, profile=None) -> dict:
    return json.loads((version_dir(version, profile) / "manifest.json").read_text())


def verify(version, profile=None) -> None:
    folder = version_dir(version, profile)
    for name, digest in manifest(version, profile)["checksums"].items():
        if sha256(folder / name) != digest:
            raise RuntimeError(f"Checksum mismatch for {version}/{name}")


def promote(version: str, profile=None) -> None:
    verify(version, profile)
    p = pointer(profile)
    history = p["history"] + ([p["version"]] if p["version"] else [])
    _atomic_write(root(profile) / "current.json", json.dumps({"version": version, "history": history}, indent=2))


def rollback(profile=None) -> str:
    p = pointer(profile)
    if not p["history"]:
        raise RuntimeError("No earlier version to roll back to")
    previous = p["history"][-1]
    verify(previous, profile)
    _atomic_write(root(profile) / "current.json",
                  json.dumps({"version": previous, "history": p["history"][:-1]}, indent=2))
    return previous
