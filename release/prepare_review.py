"""Prepare local release attachments and an exact source/model verification handoff; no upload."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sanitize(text: str) -> str:
    text = text.replace(str(ROOT), "<REPO>")
    text = text.replace(str(ROOT.parent), "<WORKSPACE>")
    text = text.replace(str(Path.home()), "<HOME>")
    text = re.sub(r'hostname="[^"]*"', 'hostname="redacted-development-host"', text)
    return re.sub(r"/(?:private/)?(?:tmp|var/folders)/[^\s\"<>)]*", "<TASK_TEMP>", text)


def prepare(source_ref: str | None = None, *, code_only: bool = False) -> None:
    public = ROOT / "release/public"
    evidence = ROOT / "release/verification/evidence"
    public.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    header = (
        "Public derivative prepared during final release review. Developer paths were replaced; "
        "original local evidence is preserved. Earlier access-status statements are historical; "
        "the repository is now public. Consult FINAL_RELEASE_CHECKLIST.md for current blockers. "
        "Original report-builder commands describe local evidence generation; the independent "
        "verification instructions are authoritative for a fresh machine.\n\n"
    )
    if (ROOT / "release/notes/MODEL_WEIGHTS_LICENSE.md").exists():
        header += (
            "Model/numerical-figure redistribution is now owner-authorized; "
            "see release/notes/MODEL_WEIGHTS_LICENSE.md. Robot footage remains withheld.\n\n"
        )
    for source, dest in [
        ("PORTFOLIO_V1_AUDIT.md", "portfolio_v1_audit.md"),
        ("artifacts/portfolio_v1_audit.html", "portfolio_v1_audit.html"),
        ("PORTFOLIO_V1_RELEASE_REPORT.md", "portfolio_v1_release_report.md"),
        ("artifacts/portfolio_v1_release_report.html", "portfolio_v1_release_report.html"),
    ]:
        content = sanitize((ROOT / source).read_text())
        if dest.endswith(".md"):
            content = header + content
            content = content.replace(
                "](artifacts/",
                "](https://github.com/m-alan08/failure-aware-robot-control/"
                "releases/download/portfolio-v1.0.0/",
            )
            content = content.replace(
                header,
                header + "Standalone asset URLs below are planned and become live only "
                "after approved publication. The HTML companion embeds both videos locally.\n\n",
            )
        else:
            content = content.replace("<main>", "<main><p>" + header + "</p>", 1)
        if code_only:
            content = content.replace(
                "The HTML report embeds the MP4s and plots inline; "
                "it works without fetching media from the network.",
                "The original local report embedded recordings and plots. "
                "This code-only derivative omits binary media; numerical evidence is retained.",
            )
            if dest.endswith(".html"):
                content = re.sub(
                    r"<video\b.*?</video>",
                    "<p>Robot footage omitted: Fetch-asset redistribution clearance pending.</p>",
                    content,
                    flags=re.DOTALL,
                )
                content = re.sub(
                    r"<img\b[^>]*>",
                    "<p>Binary figures omitted; numerical evidence retained.</p>",
                    content,
                )
            else:
                content = re.sub(
                    r"^\[Play MP4\].*$",
                    "Robot footage withheld pending asset clearance.",
                    content,
                    flags=re.MULTILINE,
                )
                content = re.sub(
                    r"^!\[.*$",
                    "Binary figure omitted from code-only candidate.",
                    content,
                    flags=re.MULTILINE,
                )
            content = content.replace(
                "The HTML companion embeds both videos locally.",
                "The code-only HTML companion omits robot footage.",
            )
        (public / dest).write_text(content)
    for stem in () if code_only else ("persistent_recovery_final", "intermittent_limitation_final"):
        shutil.copyfile(ART / f"{stem}.png", public / f"{stem}.png")
    copies = {
        "verification/bundle-content-review.json": "bundle-content-review.json",
        "verification/frozen-integrity.json": "frozen-integrity.json",
        "verification/preservation.json": "preservation.json",
        "verification/media-integrity.json": "media-integrity.json",
        "verification/pytest.log": "implementation-tests.log",
        "evaluation/report.json": "engineering-report.json",
        "evaluation/rates.csv": "engineering-rates.csv",
        "evaluation/per_policy.csv": "engineering-per-policy.csv",
        "selection/selection.json": "selection.json",
        "archived/point_estimates.json": "archived-point-estimates.json",
        "verification/final-review-tests.log": "final-review-tests.log",
        "verification/final-review-ruff.log": "final-review-ruff.log",
        "verification/final-review-format.log": "final-review-format.log",
        "verification/final-review-mypy.log": "final-review-mypy.log",
        "verification/final-essential.xml": "final-essential.xml",
        "verification/final-essential-gate.log": "final-essential-gate.log",
    }
    for source, dest in copies.items():
        if (ART / source).is_file():
            (evidence / dest).write_text(sanitize((ART / source).read_text()))

    assets = {
        "portfolio-v1-runtime-1.tar": ART / "portfolio-v1-runtime-1.tar",
        "persistent_recovery_final.mp4": ART / "persistent_recovery_final.mp4",
        "intermittent_limitation_final.mp4": ART / "intermittent_limitation_final.mp4",
        "persistent_recovery_final.png": ART / "persistent_recovery_final.png",
        "intermittent_limitation_final.png": ART / "intermittent_limitation_final.png",
        "runtime_manifest.json": ROOT / "configs/portfolio/runtime_manifest.json",
        "portfolio_v1_release_report.html": public / "portfolio_v1_release_report.html",
        "portfolio_v1_release_report.md": public / "portfolio_v1_release_report.md",
        "RELEASE_NOTES.md": ROOT / "release/notes/RELEASE_NOTES.md",
    }
    terms = ROOT / "release/notes/MODEL_WEIGHTS_LICENSE.md"
    if terms.is_file():
        assets["MODEL_WEIGHTS_LICENSE.md"] = terms
    # Package hash is outside this source manifest to avoid a self-referential checksum cycle.
    inventory = {
        "status": "local review; public redistribution pending owner rights approval",
        "tag_proposed": "portfolio-v1.0.0",
        "assets": {
            name: {"sha256": sha(path.read_bytes()), "bytes": path.stat().st_size}
            for name, path in assets.items()
        },
    }
    (ROOT / "release/release-assets.json").write_text(json.dumps(inventory, indent=2) + "\n")
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    additions = [
        ".github/workflows/portfolio-release.yml",
        "FINAL_RELEASE_CHECKLIST.md",
        "docs/PORTFOLIO_ARTIFACTS.md",
        "scripts/portfolio.py",
        "scripts/build_portfolio_report.py",
        "scripts/check_portfolio_junit.py",
        "tests/test_portfolio.py",
        "tests/test_portfolio_release_gate.py",
    ]
    for directory in ("src/farc/portfolio", "configs/portfolio", "release"):
        additions += [
            str(p.relative_to(ROOT))
            for p in (ROOT / directory).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        ]
    additions += [
        ".gitignore",
        "README.md",
        "pyproject.toml",
        "uv.lock",
        "release/COMMIT_ALLOWLIST.txt",
    ]
    additions = sorted(set(additions))
    if code_only:
        additions = [
            p
            for p in additions
            if p not in ("release/PORTFOLIO_COPY.md", "release/COMMIT_ALLOWLIST.txt")
            and not (p.startswith("release/public/") and p.endswith(".png"))
        ]
        additions.append("release/COMMIT_ALLOWLIST_CODE_ONLY.txt")
        additions = sorted(set(additions))
    list_name = "COMMIT_ALLOWLIST_CODE_ONLY.txt" if code_only else "COMMIT_ALLOWLIST.txt"
    (ROOT / "release" / list_name).write_text("\n".join(additions) + "\n")
    if source_ref:
        names = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", source_ref], cwd=ROOT, text=True
        ).splitlines()
        source = {
            name: subprocess.check_output(["git", "show", f"{source_ref}:{name}"], cwd=ROOT)
            for name in names
        }
    else:
        names = sorted(set(p for p in tracked if p) | set(additions))
        source = {name: (ROOT / name).read_bytes() for name in names}
    files = {"source/" + name: content for name, content in source.items()}
    for name in ("verify.sh", "verify_package.py", "INDEPENDENT_VERIFICATION.md"):
        files[name] = source["release/verification/" + name]
    if not code_only:
        files["portfolio-v1-runtime-1.tar"] = (ART / "portfolio-v1-runtime-1.tar").read_bytes()
    for stem in () if code_only else ("persistent_recovery_final", "intermittent_limitation_final"):
        for suffix in (".mp4", ".png"):
            files[stem + suffix] = (ART / (stem + suffix)).read_bytes()
    state = {
        "source_ref": source_ref,
        "status": "committed source" if source_ref else "uncommitted reviewed source snapshot",
        "base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "independent_verification": "not performed by preparing this package",
    }
    files["SOURCE_STATE.json"] = (json.dumps(state, indent=2) + "\n").encode()
    files["verification_manifest.json"] = (
        json.dumps({"files": {name: sha(data) for name, data in sorted(files.items())}}, indent=2)
        + "\n"
    ).encode()
    out = ART / ("code-only-candidate" if code_only else "release-candidate")
    if code_only:
        assets = {
            name: path
            for name, path in assets.items()
            if not name.endswith((".tar", ".mp4", ".png"))
        }
        assets["RELEASE_NOTES.md"] = ROOT / "release/notes/CODE_ONLY_RELEASE_NOTES.md"
    out.mkdir(exist_ok=True)
    for name, path in assets.items():
        shutil.copyfile(path, out / name)
    if code_only:
        code_inventory = {
            "status": "source-only candidate; model/media attachments withheld",
            "excluded": ["runtime weights", "rendered robot footage", "new binary figures"],
            "assets": {
                name: {"bytes": path.stat().st_size, "sha256": sha(path.read_bytes())}
                for name, path in assets.items()
            },
        }
        (out / "release-assets.json").write_text(json.dumps(code_inventory, indent=2) + "\n")
    else:
        shutil.copyfile(ROOT / "release/release-assets.json", out / "release-assets.json")
    archive = out / (
        "portfolio-v1-code-only-source.tar.gz"
        if code_only
        else "portfolio-v1-independent-verification.tar.gz"
    )
    with (
        archive.open("wb") as handle,
        gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w|") as tar,
    ):
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            tar.addfile(info, io.BytesIO(data))
    sums = "".join(
        f"{sha(p.read_bytes())}  {p.name}\n"
        for p in sorted(out.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    )
    (out / "SHA256SUMS").write_text(sums)
    print(f"Prepared {len(files)} verified handoff files; no publication or simulation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--code-only", action="store_true", help="omit runtime/model/media binaries"
    )
    parser.add_argument("--source-ref", help="exact approved final commit for publication rebuild")
    args = parser.parse_args()
    prepare(args.source_ref, code_only=args.code_only)
