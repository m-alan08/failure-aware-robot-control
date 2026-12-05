"""Build measured Markdown and standalone HTML release-review reports from local outputs."""

# ruff: noqa: E501 -- report prose and inline CSS templates retain readable paragraphs
from __future__ import annotations

import base64
import html
import json
import platform
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


def load(path: str):
    return json.loads((ART / path).read_text())


def table(headers: list[str], rows: list[list[str]]) -> str:
    return (
        "| "
        + " | ".join(headers)
        + " |\n|"
        + "---|" * len(headers)
        + "\n"
        + "".join("| " + " | ".join(row) + " |\n" for row in rows)
        + "\n"
    )


def main() -> None:
    evaluation = load("evaluation/report.json")
    integrity = load("verification/frozen-integrity.json")
    selection = load("selection/selection.json")
    points = load("archived/point_estimates.json")
    pytest = (ART / "verification/pytest.log").read_text().strip()
    tests_line = pytest.splitlines()[-1]
    if "414 passed" not in tests_line:
        raise ValueError("the full 414-test verification must pass before report generation")
    text = """# Portfolio V1 simulation release — review report

Implemented on codex/portfolio-v1, based on d352a279fc295a482832b76b092a878714b4a68f. Date: 2026-12-05 (America/New_York). This is a completed local implementation for review, not a published release. All changes remain uncommitted. No merge, push, policy training, threshold tuning, new held-out simulation or hardware implementation occurred.

## Result and release readiness

The simulation application, clean controller facade, matched demos, reference-checked bounded evaluation, artifact bundle installer/verifier, MP4/plot generation, tests and documentation are implemented and exercised. Both successful recovery and the intermittent-delay regression have actual simulator footage. The HTML report embeds the MP4s and plots inline; it works without fetching media from the network.

The narrow V1 engineering scope is ready for local release review. Remaining publication blockers are authorized public runtime-artifact hosting/distribution clearance and independent-machine verification. The new manual artifact-backed CI workflow is implemented but has not been triggered. Linux graphics and physical SO-101/102 support are not validated.

## Controller architecture and information boundary

```text
25D observation + 3D goal → frozen SAC + saved normalizer → base command
          ↓
past issued commands → Phase E estimator → Candidate C monitor/suspend/reset/reacquire
                                              ↓
                      frozen F1 rollout over estimated command queue → same SAC → clip
                                              ↓
                        evaluator-only delay/noise → FetchPush-v4 → next observation
```

The facade is src/farc/portfolio/controller.py:Controller.reset/step. Step accepts only observation and goal and returns command plus diagnostics. It has no simulator handle, labels or future schedule. src/farc/portfolio/simulation.py owns those evaluator fields. Online estimation uses the noisy controller view and issued commands. Original estimator, F1 and C objects are imported, not reimplemented. C uses Gaussian h=12, sigma0=4 mm and the original gates/plant gain. C is supervisory delay compensation, not residual RL or a generic final-failure classifier.

## Check 1 — frozen scientific and artifact integrity

"""
    text += (
        f"Compared **{integrity['scientific_files_checked']} existing scientific source/config/result "
        "files** with the ancestor using git show: **zero changed files**. New application files "
        "are additive. Existing research raw data was read only; 42 original raw files and all six original base checkpoints were re-hashed after testing with no changes (artifacts/verification/preservation.json). Policy/model files are copied "
        "byte-for-byte; each checkpoint retains its normalizer. F1 retains its own scaling arrays. "
        "The facade never updates these; each final rollout compares an in-memory digest of "
        "actors, normalizers, model tensors and scalers before/after. "
        "Freshly installed files are checked against the pinned runtime manifest.\n\n"
    )
    text += f"Runtime bundle: artifacts/portfolio-v1-runtime-1.tar; {integrity['runtime_bundle_bytes']:,} bytes; SHA-256 {integrity['runtime_bundle_sha256']}.\n\n"
    text += table(
        ["Runtime file", "SHA-256", "Bytes"],
        [[k, v["sha256"], str(v["bytes"])] for k, v in integrity["frozen_disk_assets"].items()],
    )
    text += """Evidence: configs/portfolio/runtime_manifest.json; artifacts/verification/frozen-integrity.json; src/farc/portfolio/assets.py. The manifest pins 3 FetchPush checkpoints, F1, G4 config, F1 training/selection config, V1 fixture config and LICENSE. Training artifacts, Reach policies and raw experiments are excluded. The bundle includes more than actor weights because original checkpoint identity is preserved.

## Check 2 — fresh installation and dependency verification

A new worktree virtual environment was created and uv sync --frozen --group video --offline passed using the existing local package cache. Existing scientific package name/version pairs in uv.lock are unchanged; the only new package is imageio-ffmpeg 0.8.2. Pillow was already locked and is now an explicit video-group dependency. This is not an empty-cache network installation or independent-machine result.

The runtime bundle was built from the local frozen assets, installed into a previously nonexistent artifacts/clean-data, verified there, and used for demo/evaluation/video tests. No research data root is needed by these commands. Installer tests reject missing/corrupt assets, unexpected archive paths and repeated target installation. Installation stages validation before publishing a read-only directory.

The repo source license is MIT. Upstream learned-weight redistribution permission was not independently established, and the historic release is private. No public hosting was tested or claimed; no upload was performed. See docs/PORTFOLIO_ARTIFACTS.md. This is a local authorized review bundle. The preceding audit's GitHub DNS failure prevented live remote verification; this task used local cached dependencies and assets.

## Check 3 — measured bounded engineering evaluation

Predeclared configs/portfolio/v1.json: episode seeds 3,690,000–009, policy seeds 0/1/2; nominal, persistent3, noise01 and intermittent4; base/contact/C. Disturbance and bootstrap seed 20261800. Each rollout starts in a new environment/controller. A separate reference rollout uses mechanism.run_episode with the same condition, seeds and frozen objects. All issued and executed actions, initial-state hashes, final outcome/distance and switching states match exactly.

"""
    text += f"Measured **{evaluation['episodes']} application episodes plus {evaluation['reference_episodes']} reference episodes**, with exact parity for every one. No 155,700-episode sweep was rerun.\n\n"
    import csv

    with (ART / "evaluation/rates.csv").open() as handle:
        rates = list(csv.DictReader(handle))
    text += table(
        ["Condition", "Mode", "Success", "Mean final distance (cm)", "Episodes"],
        [
            [
                r["condition"],
                r["mode"],
                f"{float(r['success_rate']) * 100:.1f}%",
                f"{float(r['mean_final_distance_m']) * 100:.2f}",
                r["episodes"],
            ]
            for r in rates
        ],
    )
    text += table(
        [
            "Scope",
            "C minus baseline (points)",
            "95% cluster-bootstrap CI",
            "Rescued / harmed",
            "Pairs",
        ],
        [
            [
                r["scope"],
                f"{r['difference_points']:+.2f}",
                f"[{r['ci95_points'][0]:+.2f}, {r['ci95_points'][1]:+.2f}]",
                f"{r['rescued']} / {r['harmed']}",
                str(r["pairs"]),
            ]
            for r in evaluation["contrasts"]
            if r["contrast"] == "candidate_c - base"
        ],
    )
    text += """These are engineering smoke results on a small fixed development set; the 2,000-draw bootstrap clusters by episode seed and is conditional on the three policies. The pooled number depends on the four chosen conditions. Persistent delay helps substantially; this intermittent schedule regresses substantially. Nothing was tuned to improve these results. Contact-aware equals C on the persistent fixtures, so this smoke slice does not establish an incremental C benefit there.

All C-minus-contact and contact-minus-base contrasts are in artifacts/evaluation/report.json. Per-policy performance and distances are in artifacts/evaluation/per_policy.csv; all episode rows in episodes.csv; full separate controller/evaluator traces in traces.json. Latency is recorded for every application step and covers the facade rather than sensing/transport/OS jitter. Baseline inference also occurs in EpisodeSession.observe for compatibility, outside facade timing. Executed action logs use the reference clipped float64 values; env.step receives their float32 copy.

### Policy-specific success rates

"""
    with (ART / "evaluation/per_policy.csv").open() as handle:
        policy_rates = list(csv.DictReader(handle))
    text += table(
        ["Policy", "Condition", "Mode", "Success", "Mean final cm"],
        [
            [
                r["policy_seed"],
                r["condition"],
                r["mode"],
                f"{float(r['success_rate']) * 100:.1f}%",
                f"{float(r['mean_final_distance_m']) * 100:.2f}",
            ]
            for r in policy_rates
        ],
    )
    import numpy as np

    traces = load("evaluation/traces.json")
    latency_rows = []
    for mode in ("base", "contact", "candidate_c"):
        values = np.array(
            [
                step["controller"]["latency_ns"] / 1000
                for trace in traces
                if trace["mode"] == mode
                for step in trace["steps"]
            ]
        )
        latency_rows.append(
            [mode, str(len(values)), *[f"{v:.2f}" for v in np.quantile(values, [0.5, 0.95, 0.99])]]
        )
    text += "### Measured controller-facade latency\n\n"
    text += table(["Mode", "Steps", "Median us", "p95 us", "p99 us"], latency_rows)
    text += (
        "Local wall-clock measurements under shared development-machine load. "
        "These exclude duplicated compatibility inference outside the facade, rendering, "
        "sensors, middleware and hardware timing; they are not real-time guarantees.\n\n"
    )
    text += "## Check 4 — actual demonstrations and selection disclosure\n\n"
    text += (
        selection["rule"]
        + "\n\nNo held-out seed was used. All 20 candidate outcomes follow. No candidate was discarded or threshold changed after seeing outcomes. Selection is illustrative, not an unbiased performance estimate.\n\n"
    )
    text += table(
        ["Condition", "Development seed", "Nominal", "Disturbed base", "C", "Base / C final cm"],
        [
            [
                r["condition"],
                str(r["episode_seed"]),
                str(r["outcomes"]["nominal"]),
                str(r["outcomes"]["base"]),
                str(r["outcomes"]["candidate_c"]),
                f"{r['final_distances_m']['base'] * 100:.2f} / {r['final_distances_m']['candidate_c'] * 100:.2f}",
            ]
            for r in selection["candidates"]
        ],
    )
    for stem, folder, label in [
        ("persistent_recovery_final", "persistent-closeup", "Persistent-delay recovery"),
        ("intermittent_limitation_final", "intermittent-closeup", "Intermittent-delay limitation"),
    ]:
        text += f"### {label}\n\n[Play MP4](artifacts/{stem}.mp4)\n\n![{label} diagnostics](artifacts/{stem}.png)\n\n"
        summary = load(f"{folder}/summary.json")
        text += table(
            ["Mode", "Policy / episode seed", "Final success", "Final distance cm"],
            [
                [
                    r["label"],
                    f"{r['policy_seed']} / {r['episode_seed']}",
                    str(r["success"]),
                    f"{r['final_distance_m'] * 100:.3f}",
                ]
                for r in summary
            ],
        )
        video = load(f"{stem}.video.json")
        text += (
            f"Actual FetchPush RGB renders; {video['frames']} encoded frames, {video['fps']} fps, "
            f"{video['duration_s']} seconds including one-second final hold; "
            f"{video['dimensions'][0]} × {video['dimensions'][1]}; full-file decode verified. "
            "Overlays show step, seed, controller mode, lag used, distance and final outcome. "
            "The closer render-only camera is shared by all panels. All eight rendered action/outcome traces were additionally checked against the non-rendered evaluation, with exact equality (artifacts/verification/media-integrity.json). Diagnostic plots align "
            "true evaluator delay, estimated lag, activity and goal distance.\n\n"
        )
    text += "## Check 5 — archived held-out point estimates recovered read-only\n\n"
    text += table(
        ["Frozen study", "Test", "Difference points", "Pairs", "Rescued / harmed"],
        [
            [
                r["phase"],
                r["test"],
                f"{r['difference_points']:+.6f}",
                str(r["pairs"]),
                f"{r['rescued']} / {r['harmed']}",
            ]
            for r in points
        ],
    )
    text += """Input episode files were verified against results/<study>/analysis.json hashes, unique keys and complete contrast pairs; they were not modified. This command reads only episode tables, not step tables, and recomputes point estimates/counts, not historical CIs. Recorded research CIs remain in docs/HELDOUT_CONFIRMATION_RESULTS.md and docs/PHASE_G4_RESULTS.md. Development smoke statistics and archived held-out evidence remain separate. No scientific conclusion was retuned.

## Check 6 — test and static-check outputs

"""
    for name in ("pytest", "ruff", "format", "mypy", "uv-sync"):
        log = (ART / f"verification/{name}.log").read_text().strip()
        text += f"### {name}\n\n```text\n{log}\n```\n\n"
    text += """The full suite includes all 378 ancestor tests and 36 new portfolio tests. New coverage: all 8 supported conditions ×3 controller modes against exact reference actions/switches; resets and observation contract; label rejection/invariance; replay/drop queues; held-out seed rejection; initial-state/noise pairing; duplicate/missing pair errors; artifact install/corruption/missing/unexpected-member checks; archived read-only point recovery; real simulator render, MP4 decode and plot generation. No tests skipped in the measured full run.

Initial render attempts stalled in the macOS sandbox's graphics service. Only the identified portfolio processes were terminated, then rerun successfully with graphics access. Initial static errors were corrected; final outputs above pass. A source-checkout import bootstrap in scripts/portfolio.py avoids reliance on editable .pth handling. Preliminary render attempts were moved to task scratch storage; only the final media below are release demonstrations. Successful final media paths are listed above. No existing research process or worktree was stopped or altered.

## Check 7 — completed acceptance criteria and remaining blockers

"""
    text += table(
        ["Criterion", "Status", "Evidence / limit"],
        [
            [
                "Isolated verified lineage",
                "Passed",
                "codex/portfolio-v1 at d352a27; no newer research merge; all changes uncommitted",
            ],
            [
                "Frozen source/constants and weights",
                "Passed",
                "273 existing scientific files identical; pinned runtime hashes and per-rollout tensor/scaler/normalizer digests",
            ],
            [
                "Sensor-only facade",
                "Passed",
                "Explicit observation/goal signature; evaluator-only labels and simulator; contract and parity tests",
            ],
            [
                "Matched demo and bounded evaluation",
                "Passed",
                "360 +360 reference episodes; 20 disclosed visualization candidates; reset/queue/pair checks",
            ],
            [
                "Actual video and diagnostics",
                "Passed locally",
                "Two real rendered MP4s with decode verification; synchronized four-panel plots",
            ],
            [
                "Fresh data-directory install",
                "Passed locally",
                "New runtime bundle installed and exercised under artifacts/clean-data",
            ],
            ["Tests and static tools", "Passed locally", tests_line + "; Ruff/format/mypy pass"],
            [
                "Documentation and negative results",
                "Passed",
                "README, distribution note, audit preserved; negative later branches linked by exact refs",
            ],
            [
                "Independent-machine install/simulation",
                "Not done",
                "New local environment and data root only; another machine still required",
            ],
            [
                "Artifact-backed CI",
                "Implemented, not executed",
                ".github/workflows/portfolio-release.yml; manually supplied authorized HTTPS bundle needed",
            ],
            [
                "Public runtime distribution",
                "Blocked",
                "Hosting/access and upstream weight redistribution clearance unresolved; no publication authorized",
            ],
            [
                "Physical SO support",
                "Out of scope",
                "Roadmap only; sensing/kinematics/calibration/limits require future validation",
            ],
        ],
    )
    text += """The scientific/package core is version 0.1.0 as inherited; “V1” names the portfolio scope and runtime bundle revision, not an already published semantic-version tag. Final version/tag and release publication are review actions. No release tag or commit was created.

## Exact reproduction commands

From this source worktree, use new output paths for every generated run. The existing artifacts/clean-data is already installed; choose a different fresh target to repeat installation.

```bash
uv sync --frozen --group video
uv run --frozen python scripts/portfolio.py install --bundle artifacts/portfolio-v1-runtime-1.tar --target artifacts/another-clean-data
export FARC_DATA_DIR="$PWD/artifacts/another-clean-data"
uv run --frozen python scripts/portfolio.py verify
uv run --frozen --group video python scripts/portfolio.py demo --episode-seed 3690000 --condition persistent3 --include-contact --render --out artifacts/repro-persistent
uv run --frozen --group video python scripts/portfolio.py render --input artifacts/repro-persistent --out artifacts/repro-persistent.mp4
uv run --frozen --group video python scripts/portfolio.py demo --episode-seed 3690000 --condition intermittent4 --include-contact --render --out artifacts/repro-intermittent
uv run --frozen --group video python scripts/portfolio.py render --input artifacts/repro-intermittent --out artifacts/repro-intermittent.mp4
uv run --frozen python scripts/portfolio.py evaluate --out artifacts/repro-evaluation
uv run --frozen python scripts/portfolio.py select-demos --out artifacts/repro-selection
uv run --frozen python scripts/portfolio.py --data-dir /path/to/research-farc-data archived-points --out artifacts/repro-archived
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen mypy
uv run --frozen --group video pytest -q -rs
uv run --frozen python scripts/build_portfolio_report.py
```

Full integration tests use artifacts/clean-data; set up that canonical directory if reproducing from scratch. Archived-point integration additionally needs the original research data; otherwise that one test explicitly skips. The report builder reads the measured review artifact paths, not arbitrary repro-* paths. For a new review run, direct its commands to the documented canonical output names in a fresh checkout. On Linux select a working EGL/OSMesa backend and install corresponding system drivers. On macOS run rendering with graphics-service access. No new policies are trained by any command above.

## Changed files and preservation

"""
    tracked = subprocess.check_output(
        ["git", "diff", "--name-only"], cwd=ROOT, text=True
    ).splitlines()
    new = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, text=True
    ).splitlines()
    application = [p for p in new if not p.startswith("artifacts/")]
    text += "Tracked modifications: " + ", ".join(tracked) + ".\n\n"
    text += "New source/documentation/configuration files:\n\n" + "".join(
        f"- {p}\n" for p in application
    )
    text += """
Generated deliverables: artifacts/portfolio_v1_release_report.html; PORTFOLIO_V1_RELEASE_REPORT.md; two *_final.mp4, *_final.png and *.video.json; runtime tar and manifest; artifacts/evaluation/{report.json,episodes.csv,rates.csv,per_policy.csv,traces.json}; artifacts/selection/selection.json; artifacts/archived/point_estimates.json; demo controller/evaluator JSON and rendered frame archives; artifacts/verification/* logs and integrity record. Large raw media/runtime assets remain ignored local files, not silently included in a future Git commit. Review packaging must carry them explicitly.

The original audit reports were copied into this worktree. Existing branches, tags, worktrees, raw experiments and checkpoints were preserved. Later H/I/J/hardware/residual code remains on its historical branches. There is no policy retraining, threshold tuning, new held-out seed consumption or hardware support here.

## Honest limitations and future integration

Intermittent delays regress in both held-out evidence and this fixed smoke condition; C has no universal robustness guarantee. Observation inputs are simulator state with selected noise, not a physical perception pipeline. The integer command transport model replays older commands on increases and drops queued commands on decreases. F1 is simulator-trained and has documented free-space drift. No physical safety, sim-to-real or SO-101/102 performance is established.

Future SO work can reuse the observation/controller/executor boundary but needs object pose/velocity sensing, calibrated frames, Cartesian execution/IK, timing/age checks, reachable workspace and physical safety limits. The Fetch policy distribution, plant gain and contact model must be validated rather than assumed transferable. This release implements none of that hardware work.
"""
    text += f"\nMeasured host: {platform.system()} {platform.release()}, {platform.machine()}, Python {platform.python_version()}. This was the existing development machine.\n"
    (ROOT / "PORTFOLIO_V1_RELEASE_REPORT.md").write_text(text)
    render_html(text)
    print("Wrote measured Markdown and standalone HTML report")


def render_html(text: str) -> None:
    def inline(s):
        s = html.escape(s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        return s

    body = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            body.append("<pre>" + html.escape("\n".join(block)) + "</pre>")
        elif line.startswith("#"):
            n = len(line) - len(line.lstrip("#"))
            body.append(f"<h{n}>" + inline(line[n:].strip()) + f"</h{n}>")
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = lines[i].strip("|").split("|")
                if not all(re.fullmatch(r"\s*-+\s*", c) for c in cells):
                    rows.append(cells)
                i += 1
            body.append(
                '<div class="table"><table>'
                + "".join(
                    "<tr>"
                    + "".join(
                        ("<th>" if j == 0 else "<td>")
                        + inline(c.strip())
                        + ("</th>" if j == 0 else "</td>")
                        for c in row
                    )
                    + "</tr>"
                    for j, row in enumerate(rows)
                )
                + "</table></div>"
            )
            continue
        elif line.startswith("[Play MP4]"):
            match = re.search(r"\(([^)]+)\)", line)
            assert match is not None
            path = ROOT / match.group(1)
            data = base64.b64encode(path.read_bytes()).decode()
            body.append(
                '<video controls loop playsinline preload="metadata" src="data:video/mp4;base64,'
                + data
                + '"></video>'
            )
        elif line.startswith("!["):
            match = re.search(r"\(([^)]+)\)", line)
            assert match is not None
            path = ROOT / match.group(1)
            data = base64.b64encode(path.read_bytes()).decode()
            body.append(
                '<img alt="Synchronized measured episode diagnostics" src="data:image/png;base64,'
                + data
                + '">'
            )
        elif line.startswith("- "):
            body.append('<p class="file">' + inline(line[2:]) + "</p>")
        elif line:
            body.append("<p>" + inline(line) + "</p>")
        i += 1
    page = (
        """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Portfolio V1 — measured release review</title><style>
:root{color-scheme:light;--ink:#152a30;--muted:#53666b;--line:#ccd7d5;--accent:#076f6a}*{box-sizing:border-box}body{margin:0;background:#f5f5f0;color:var(--ink);font:16px/1.65 system-ui,sans-serif}header{background:#152a30;color:#dcf4ee;padding:24px 6vw;font-size:13px;letter-spacing:.12em;text-transform:uppercase}main{max-width:1320px;margin:auto;padding:28px 5vw 100px}h1{font-size:38px;line-height:1.18;max-width:900px}h2{font-size:27px;margin:64px 0 20px;border-top:1px solid var(--line);padding-top:24px}h3{font-size:20px;margin-top:32px}p{max-width:108ch}strong{color:var(--accent)}pre{background:#e7ede8;padding:20px;overflow:auto;font:12px/1.6 ui-monospace,monospace}video,img{width:100%;height:auto;display:block;margin:24px 0;border:1px solid var(--line)}video{background:#101b20}.table{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px;line-height:1.5;margin:20px 0}th,td{text-align:left;padding:12px;vertical-align:top;border-bottom:1px solid var(--line);overflow-wrap:anywhere;min-width:100px}th{background:#e7ede8;color:var(--accent)}.file{font:13px/1.5 ui-monospace,monospace;margin:6px 0;overflow-wrap:anywhere}@media(max-width:700px){h1{font-size:29px}main{padding:18px}}@media print{video{display:none}h2{break-before:auto}pre{white-space:pre-wrap}}</style></head><body><header>Frozen policy · measured recovery · visible limitations · release review</header><main>"""
        + "".join(body)
        + "</main></body></html>"
    )
    (ART / "portfolio_v1_release_report.html").write_text(page)


if __name__ == "__main__":
    main()
