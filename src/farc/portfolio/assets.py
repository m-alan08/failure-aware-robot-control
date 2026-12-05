"""Versioned, hash-pinned runtime installation. Normalizers are inside the SAC checkpoints."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "configs/portfolio/runtime_manifest.json"
MODEL_SHA = "8a960329371c7b31d81ae2e2dc16998fde75d4b4feeeb59b624900127befe363"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST.read_text())


def verify(data: Path) -> dict[str, str]:
    records = runtime_manifest()["files"]
    for name, entry in records.items():
        p = data / name
        if not p.is_file() or p.is_symlink():
            raise ValueError(f"missing runtime asset: {name}")
        if p.stat().st_size != entry["bytes"] or digest(p) != entry["sha256"]:
            raise ValueError(f"corrupt runtime asset: {name}")
    return {name: entry["sha256"] for name, entry in records.items()}


def build(source: Path, output: Path) -> None:
    """Build a deterministic local bundle; no upload or publication."""
    manifest = runtime_manifest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle, tarfile.open(fileobj=handle, mode="w") as archive:
        for name, entry in manifest["files"].items():
            src = source / name if name.startswith(("checkpoints/", "models/")) else ROOT / name
            content = src.read_bytes()
            if hashlib.sha256(content).hexdigest() != entry["sha256"]:
                raise ValueError(f"source hash mismatch: {name}")
            item = tarfile.TarInfo(name)
            item.size, item.mode, item.mtime = len(content), 0o444, 0
            archive.addfile(item, io.BytesIO(content))
        content = MANIFEST.read_bytes()
        item = tarfile.TarInfo("runtime_manifest.json")
        item.size, item.mode = len(content), 0o444
        archive.addfile(item, io.BytesIO(content))


def install(bundle: Path, target: Path) -> None:
    """Validate before publishing an installation; never replace an existing directory."""
    if target.exists():
        raise ValueError("installation target must not exist")
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = runtime_manifest()["files"]
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        stage = Path(temporary) / "data"
        stage.mkdir()
        with tarfile.open(bundle, "r") as archive:
            members = archive.getmembers()
            names = [m.name for m in members]
            if len(names) != len(set(names)) or set(names) != set(expected) | {
                "runtime_manifest.json"
            }:
                raise ValueError("unexpected or duplicate bundle members")
            for member in members:
                if (
                    not member.isfile()
                    or member.name.startswith("/")
                    or ".." in Path(member.name).parts
                ):
                    raise ValueError("unsafe bundle member")
                limit = (
                    expected[member.name]["bytes"]
                    if member.name in expected
                    else MANIFEST.stat().st_size
                )
                if member.size != limit:
                    raise ValueError(f"unexpected asset size: {member.name}")
                stream = archive.extractfile(member)
                assert stream is not None
                dest = stage / member.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(stream.read())
            if (stage / "runtime_manifest.json").read_bytes() != MANIFEST.read_bytes():
                raise ValueError("bundle manifest differs from pinned release manifest")
        verify(stage)
        for p in stage.rglob("*"):
            if p.is_file():
                p.chmod(0o444)
        os.rename(stage, target)
