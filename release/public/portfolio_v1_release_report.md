Public derivative prepared during final release review. Developer paths were replaced; original local evidence is preserved. Earlier access-status statements are historical; the repository is now public. Consult FINAL_RELEASE_CHECKLIST.md for current blockers. Original report-builder commands describe local evidence generation; the independent verification instructions are authoritative for a fresh machine.

Model/numerical-figure redistribution is now owner-authorized; see release/notes/MODEL_WEIGHTS_LICENSE.md. Robot footage remains withheld.

Standalone asset URLs below are planned and become live only after approved publication. The code-only HTML companion omits robot footage.

# Portfolio V1 simulation release — review report

Implemented on codex/portfolio-v1, based on d352a279fc295a482832b76b092a878714b4a68f. Date: 2026-12-05 (America/New_York). This is a completed local implementation for review, not a published release. All changes remain uncommitted. No merge, push, policy training, threshold tuning, new held-out simulation or hardware implementation occurred.

## Result and release readiness

The simulation application, clean controller facade, matched demos, reference-checked bounded evaluation, artifact bundle installer/verifier, MP4/plot generation, tests and documentation are implemented and exercised. Both successful recovery and the intermittent-delay regression have actual simulator footage. The original local report embedded recordings and plots. This code-only derivative omits binary media; numerical evidence is retained.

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

Compared **273 existing scientific source/config/result files** with the ancestor using git show: **zero changed files**. New application files are additive. Existing research raw data was read only; 42 original raw files and all six original base checkpoints were re-hashed after testing with no changes (artifacts/verification/preservation.json). Policy/model files are copied byte-for-byte; each checkpoint retains its normalizer. F1 retains its own scaling arrays. The facade never updates these; each final rollout compares an in-memory digest of actors, normalizers, model tensors and scalers before/after. Freshly installed files are checked against the pinned runtime manifest.

Runtime bundle: artifacts/portfolio-v1-runtime-1.tar; 18,984,960 bytes; SHA-256 615493c1107a65427f6dc833aef1d1638d31a711fb1d7c658c37e448cabda66b.

| Runtime file | SHA-256 | Bytes |
|---|---|---|
| checkpoints/fetch_push_fp32_seed0/checkpoint.pt | 07f6244471f87c75b374da3aacd67a31ded3330c737074d1ad38d7081aeb8ef9 | 6221125 |
| checkpoints/fetch_push_fp32_seed1/checkpoint.pt | 1f569ab405ed710b17a931fa1c9af44e3cf33f7d5dc7794db1f6a5ea4761aa4f | 6221125 |
| checkpoints/fetch_push_fp32_seed2/checkpoint.pt | 901ab0c01a2a3a4edda10c51090d532c1d006d95cb3ed71497592e47fd8e09e9 | 6221189 |
| models/contact_predictor/model.pt | 8a960329371c7b31d81ae2e2dc16998fde75d4b4feeeb59b624900127befe363 | 305173 |
| configs/delaychange/g4_heldout.json | b64a4b4178009fcfb584cdbb7f5d978089004e8db99503bc5af869c053acfc08 | 1561 |
| configs/contact/phase_f1_dynamics.json | e413fd9381d1f9bced5e7ccf152cf114579a3b5b7d47c3bcb1d94afe630aef29 | 1582 |
| configs/portfolio/v1.json | 3b09f33338f18f8511526ead55c12a5f3df2b7dee0ac6ed22098c48930b9363a | 811 |
| LICENSE | b110fe70271778abe193cd28e1f63da35340788168fff08407f43b53f5ece717 | 1065 |

Evidence: configs/portfolio/runtime_manifest.json; artifacts/verification/frozen-integrity.json; src/farc/portfolio/assets.py. The manifest pins 3 FetchPush checkpoints, F1, G4 config, F1 training/selection config, V1 fixture config and LICENSE. Training artifacts, Reach policies and raw experiments are excluded. The bundle includes more than actor weights because original checkpoint identity is preserved.

## Check 2 — fresh installation and dependency verification

A new worktree virtual environment was created and uv sync --frozen --group video --offline passed using the existing local package cache. Existing scientific package name/version pairs in uv.lock are unchanged; the only new package is imageio-ffmpeg 0.8.2. Pillow was already locked and is now an explicit video-group dependency. This is not an empty-cache network installation or independent-machine result.

The runtime bundle was built from the local frozen assets, installed into a previously nonexistent artifacts/clean-data, verified there, and used for demo/evaluation/video tests. No research data root is needed by these commands. Installer tests reject missing/corrupt assets, unexpected archive paths and repeated target installation. Installation stages validation before publishing a read-only directory.

The repo source license is MIT. Upstream learned-weight redistribution permission was not independently established, and the historic release is private. No public hosting was tested or claimed; no upload was performed. See docs/PORTFOLIO_ARTIFACTS.md. This is a local authorized review bundle. The preceding audit's GitHub DNS failure prevented live remote verification; this task used local cached dependencies and assets.

## Check 3 — measured bounded engineering evaluation

Predeclared configs/portfolio/v1.json: episode seeds 3,690,000–009, policy seeds 0/1/2; nominal, persistent3, noise01 and intermittent4; base/contact/C. Disturbance and bootstrap seed 20261800. Each rollout starts in a new environment/controller. A separate reference rollout uses mechanism.run_episode with the same condition, seeds and frozen objects. All issued and executed actions, initial-state hashes, final outcome/distance and switching states match exactly.

Measured **360 application episodes plus 360 reference episodes**, with exact parity for every one. No 155,700-episode sweep was rerun.

| Condition | Mode | Success | Mean final distance (cm) | Episodes |
|---|---|---|---|---|
| intermittent4 | base | 93.3% | 2.53 | 30 |
| intermittent4 | candidate_c | 60.0% | 8.88 | 30 |
| intermittent4 | contact | 70.0% | 7.78 | 30 |
| noise01 | base | 96.7% | 1.82 | 30 |
| noise01 | candidate_c | 96.7% | 1.82 | 30 |
| noise01 | contact | 96.7% | 1.82 | 30 |
| nominal | base | 96.7% | 2.35 | 30 |
| nominal | candidate_c | 96.7% | 2.35 | 30 |
| nominal | contact | 96.7% | 2.35 | 30 |
| persistent3 | base | 13.3% | 17.05 | 30 |
| persistent3 | candidate_c | 93.3% | 2.55 | 30 |
| persistent3 | contact | 93.3% | 2.55 | 30 |

| Scope | C minus baseline (points) | 95% cluster-bootstrap CI | Rescued / harmed | Pairs |
|---|---|---|---|---|
| all | +11.67 | [+5.83, +17.50] | 24 / 10 | 120 |
| intermittent4 | -33.33 | [-56.67, -13.33] | 0 / 10 | 30 |
| noise01 | +0.00 | [+0.00, +0.00] | 0 / 0 | 30 |
| nominal | +0.00 | [+0.00, +0.00] | 0 / 0 | 30 |
| persistent3 | +80.00 | [+56.67, +100.00] | 24 / 0 | 30 |

These are engineering smoke results on a small fixed development set; the 2,000-draw bootstrap clusters by episode seed and is conditional on the three policies. The pooled number depends on the four chosen conditions. Persistent delay helps substantially; this intermittent schedule regresses substantially. Nothing was tuned to improve these results. Contact-aware equals C on the persistent fixtures, so this smoke slice does not establish an incremental C benefit there.

All C-minus-contact and contact-minus-base contrasts are in artifacts/evaluation/report.json. Per-policy performance and distances are in artifacts/evaluation/per_policy.csv; all episode rows in episodes.csv; full separate controller/evaluator traces in traces.json. Latency is recorded for every application step and covers the facade rather than sensing/transport/OS jitter. Baseline inference also occurs in EpisodeSession.observe for compatibility, outside facade timing. Executed action logs use the reference clipped float64 values; env.step receives their float32 copy.

### Policy-specific success rates

| Policy | Condition | Mode | Success | Mean final cm |
|---|---|---|---|---|
| 0 | intermittent4 | base | 90.0% | 2.90 |
| 0 | intermittent4 | candidate_c | 70.0% | 4.85 |
| 0 | intermittent4 | contact | 80.0% | 7.19 |
| 0 | noise01 | base | 100.0% | 1.81 |
| 0 | noise01 | candidate_c | 100.0% | 1.81 |
| 0 | noise01 | contact | 100.0% | 1.81 |
| 0 | nominal | base | 100.0% | 2.38 |
| 0 | nominal | candidate_c | 100.0% | 2.38 |
| 0 | nominal | contact | 100.0% | 2.38 |
| 0 | persistent3 | base | 10.0% | 13.95 |
| 0 | persistent3 | candidate_c | 90.0% | 2.85 |
| 0 | persistent3 | contact | 90.0% | 2.85 |
| 1 | intermittent4 | base | 90.0% | 2.38 |
| 1 | intermittent4 | candidate_c | 60.0% | 4.41 |
| 1 | intermittent4 | contact | 60.0% | 8.74 |
| 1 | noise01 | base | 90.0% | 2.05 |
| 1 | noise01 | candidate_c | 90.0% | 2.05 |
| 1 | noise01 | contact | 90.0% | 2.05 |
| 1 | nominal | base | 90.0% | 2.16 |
| 1 | nominal | candidate_c | 90.0% | 2.16 |
| 1 | nominal | contact | 90.0% | 2.16 |
| 1 | persistent3 | base | 10.0% | 22.78 |
| 1 | persistent3 | candidate_c | 90.0% | 2.69 |
| 1 | persistent3 | contact | 90.0% | 2.69 |
| 2 | intermittent4 | base | 100.0% | 2.32 |
| 2 | intermittent4 | candidate_c | 50.0% | 17.36 |
| 2 | intermittent4 | contact | 70.0% | 7.40 |
| 2 | noise01 | base | 100.0% | 1.62 |
| 2 | noise01 | candidate_c | 100.0% | 1.62 |
| 2 | noise01 | contact | 100.0% | 1.62 |
| 2 | nominal | base | 100.0% | 2.50 |
| 2 | nominal | candidate_c | 100.0% | 2.50 |
| 2 | nominal | contact | 100.0% | 2.50 |
| 2 | persistent3 | base | 20.0% | 14.40 |
| 2 | persistent3 | candidate_c | 100.0% | 2.12 |
| 2 | persistent3 | contact | 100.0% | 2.12 |

### Measured controller-facade latency

| Mode | Steps | Median us | p95 us | p99 us |
|---|---|---|---|---|
| base | 6000 | 104.08 | 113.75 | 126.79 |
| contact | 6000 | 108.19 | 365.42 | 391.17 |
| candidate_c | 6000 | 129.69 | 391.79 | 425.50 |

Local wall-clock measurements under shared development-machine load. These exclude duplicated compatibility inference outside the facade, rendering, sensors, middleware and hardware timing; they are not real-time guarantees.

## Check 4 — actual demonstrations and selection disclosure

Evaluate all 10 development seeds with policy 0 for persistent3 and intermittent4. Persistent: smallest seed with nominal success, disturbed base failure and C success; fallback first seed. Intermittent: smallest seed with nominal/base success and C failure; fallback first seed. Report every candidate; no tuning.

No held-out seed was used. All 20 candidate outcomes follow. No candidate was discarded or threshold changed after seeing outcomes. Selection is illustrative, not an unbiased performance estimate.

| Condition | Development seed | Nominal | Disturbed base | C | Base / C final cm |
|---|---|---|---|---|---|
| persistent3 | 3690000 | True | False | True | 15.77 / 3.50 |
| persistent3 | 3690001 | True | False | False | 10.17 / 6.05 |
| persistent3 | 3690002 | True | False | True | 21.58 / 3.29 |
| persistent3 | 3690003 | True | False | True | 13.51 / 0.92 |
| persistent3 | 3690004 | True | False | True | 20.25 / 2.37 |
| persistent3 | 3690005 | True | True | True | 3.19 / 3.19 |
| persistent3 | 3690006 | True | False | True | 7.34 / 2.48 |
| persistent3 | 3690007 | True | False | True | 11.21 / 2.20 |
| persistent3 | 3690008 | True | False | True | 20.56 / 1.65 |
| persistent3 | 3690009 | True | False | True | 15.95 / 2.83 |
| intermittent4 | 3690000 | True | True | False | 2.89 / 6.13 |
| intermittent4 | 3690001 | True | True | True | 1.80 / 1.80 |
| intermittent4 | 3690002 | True | True | False | 2.45 / 7.42 |
| intermittent4 | 3690003 | True | True | True | 1.44 / 1.44 |
| intermittent4 | 3690004 | True | True | True | 2.96 / 2.96 |
| intermittent4 | 3690005 | True | True | True | 3.19 / 3.19 |
| intermittent4 | 3690006 | True | True | True | 2.57 / 3.09 |
| intermittent4 | 3690007 | True | True | True | 3.31 / 2.00 |
| intermittent4 | 3690008 | True | False | False | 5.97 / 19.19 |
| intermittent4 | 3690009 | True | True | True | 2.38 / 1.31 |

### Persistent-delay recovery

Robot footage withheld pending asset clearance.

Binary figure omitted from code-only candidate.

| Mode | Policy / episode seed | Final success | Final distance cm |
|---|---|---|---|
| nominal_baseline | 0 / 3690000 | True | 2.451 |
| disturbed_baseline | 0 / 3690000 | False | 15.770 |
| candidate_c | 0 / 3690000 | True | 3.496 |
| contact_reference | 0 / 3690000 | True | 3.496 |

Actual FetchPush RGB renders; 75 encoded frames, 25 fps, 3 seconds including one-second final hold; 1920 × 472; full-file decode verified. Overlays show step, seed, controller mode, lag used, distance and final outcome. The closer render-only camera is shared by all panels. All eight rendered action/outcome traces were additionally checked against the non-rendered evaluation, with exact equality (artifacts/verification/media-integrity.json). Diagnostic plots align true evaluator delay, estimated lag, activity and goal distance.

### Intermittent-delay limitation

Robot footage withheld pending asset clearance.

Binary figure omitted from code-only candidate.

| Mode | Policy / episode seed | Final success | Final distance cm |
|---|---|---|---|
| nominal_baseline | 0 / 3690000 | True | 2.451 |
| disturbed_baseline | 0 / 3690000 | True | 2.890 |
| candidate_c | 0 / 3690000 | False | 6.130 |
| contact_reference | 0 / 3690000 | True | 2.273 |

Actual FetchPush RGB renders; 75 encoded frames, 25 fps, 3 seconds including one-second final hold; 1920 × 472; full-file decode verified. Overlays show step, seed, controller mode, lag used, distance and final outcome. The closer render-only camera is shared by all panels. All eight rendered action/outcome traces were additionally checked against the non-rendered evaluation, with exact equality (artifacts/verification/media-integrity.json). Diagnostic plots align true evaluator delay, estimated lag, activity and goal distance.

## Check 5 — archived held-out point estimates recovered read-only

| Frozen study | Test | Difference points | Pairs | Rescued / harmed |
|---|---|---|---|---|
| heldout_confirmation_e_f1 | H1 | +44.920635 | 6300 | 3007 / 177 |
| heldout_confirmation_e_f1 | H2 | +9.333333 | 6300 | 810 / 222 |
| heldout_confirmation_e_f1 | H3 | +8.682540 | 6300 | 763 / 216 |
| phase_g4_heldout | P1 | +3.472222 | 3600 | 270 / 145 |
| phase_g4_heldout | P2 | +0.513889 | 7200 | 113 / 76 |
| phase_g4_heldout | P3 | +3.166667 | 3600 | 258 / 144 |
| phase_g4_heldout | S1 | -2.222222 | 3600 | 101 / 181 |
| phase_g4_heldout | S3 | +45.041667 | 7200 | 3283 / 40 |

Input episode files were verified against results/<study>/analysis.json hashes, unique keys and complete contrast pairs; they were not modified. This command reads only episode tables, not step tables, and recomputes point estimates/counts, not historical CIs. Recorded research CIs remain in docs/HELDOUT_CONFIRMATION_RESULTS.md and docs/PHASE_G4_RESULTS.md. Development smoke statistics and archived held-out evidence remain separate. No scientific conclusion was retuned.

## Check 6 — test and static-check outputs

### pytest

```text
........................................................................ [ 17%]
........................................................................ [ 34%]
........................................................................ [ 52%]
........................................................................ [ 69%]
........................................................................ [ 86%]
......................................................                   [100%]
414 passed in 46.68s
```

### ruff

```text
All checks passed!
```

### format

```text
173 files already formatted
```

### mypy

```text
Success: no issues found in 131 source files
```

### uv-sync

```text
Building farc @ file://<REPO>
      Built farc @ file://<REPO>
Prepared 1 package in 18ms
Uninstalled 1 package in 1ms
Installed 1 package in 1ms
 ~ farc==0.1.0 (from file://<REPO>)
```

The full suite includes all 378 ancestor tests and 36 new portfolio tests. New coverage: all 8 supported conditions ×3 controller modes against exact reference actions/switches; resets and observation contract; label rejection/invariance; replay/drop queues; held-out seed rejection; initial-state/noise pairing; duplicate/missing pair errors; artifact install/corruption/missing/unexpected-member checks; archived read-only point recovery; real simulator render, MP4 decode and plot generation. No tests skipped in the measured full run.

Initial render attempts stalled in the macOS sandbox's graphics service. Only the identified portfolio processes were terminated, then rerun successfully with graphics access. Initial static errors were corrected; final outputs above pass. A source-checkout import bootstrap in scripts/portfolio.py avoids reliance on editable .pth handling. Preliminary render attempts were moved to task scratch storage; only the final media below are release demonstrations. Successful final media paths are listed above. No existing research process or worktree was stopped or altered.

## Check 7 — completed acceptance criteria and remaining blockers

| Criterion | Status | Evidence / limit |
|---|---|---|
| Isolated verified lineage | Passed | codex/portfolio-v1 at d352a27; no newer research merge; all changes uncommitted |
| Frozen source/constants and weights | Passed | 273 existing scientific files identical; pinned runtime hashes and per-rollout tensor/scaler/normalizer digests |
| Sensor-only facade | Passed | Explicit observation/goal signature; evaluator-only labels and simulator; contract and parity tests |
| Matched demo and bounded evaluation | Passed | 360 +360 reference episodes; 20 disclosed visualization candidates; reset/queue/pair checks |
| Actual video and diagnostics | Passed locally | Two real rendered MP4s with decode verification; synchronized four-panel plots |
| Fresh data-directory install | Passed locally | New runtime bundle installed and exercised under artifacts/clean-data |
| Tests and static tools | Passed locally | 414 passed in 46.68s; Ruff/format/mypy pass |
| Documentation and negative results | Passed | README, distribution note, audit preserved; negative later branches linked by exact refs |
| Independent-machine install/simulation | Not done | New local environment and data root only; another machine still required |
| Artifact-backed CI | Implemented, not executed | .github/workflows/portfolio-release.yml; manually supplied authorized HTTPS bundle needed |
| Public runtime distribution | Blocked | Hosting/access and upstream weight redistribution clearance unresolved; no publication authorized |
| Physical SO support | Out of scope | Roadmap only; sensing/kinematics/calibration/limits require future validation |

The scientific/package core is version 0.1.0 as inherited; “V1” names the portfolio scope and runtime bundle revision, not an already published semantic-version tag. Final version/tag and release publication are review actions. No release tag or commit was created.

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

Tracked modifications: .gitignore, README.md, pyproject.toml, uv.lock.

New source/documentation/configuration files:

- .github/workflows/portfolio-release.yml
- PORTFOLIO_V1_AUDIT.md
- PORTFOLIO_V1_RELEASE_REPORT.md
- configs/portfolio/runtime_manifest.json
- configs/portfolio/v1.json
- docs/PORTFOLIO_ARTIFACTS.md
- scripts/build_portfolio_report.py
- scripts/portfolio.py
- src/farc/portfolio/__init__.py
- src/farc/portfolio/assets.py
- src/farc/portfolio/cli.py
- src/farc/portfolio/controller.py
- src/farc/portfolio/evaluation.py
- src/farc/portfolio/media.py
- src/farc/portfolio/simulation.py
- tests/test_portfolio.py

Generated deliverables: artifacts/portfolio_v1_release_report.html; PORTFOLIO_V1_RELEASE_REPORT.md; two *_final.mp4, *_final.png and *.video.json; runtime tar and manifest; artifacts/evaluation/{report.json,episodes.csv,rates.csv,per_policy.csv,traces.json}; artifacts/selection/selection.json; artifacts/archived/point_estimates.json; demo controller/evaluator JSON and rendered frame archives; artifacts/verification/* logs and integrity record. Large raw media/runtime assets remain ignored local files, not silently included in a future Git commit. Review packaging must carry them explicitly.

The original audit reports were copied into this worktree. Existing branches, tags, worktrees, raw experiments and checkpoints were preserved. Later H/I/J/hardware/residual code remains on its historical branches. There is no policy retraining, threshold tuning, new held-out seed consumption or hardware support here.

## Honest limitations and future integration

Intermittent delays regress in both held-out evidence and this fixed smoke condition; C has no universal robustness guarantee. Observation inputs are simulator state with selected noise, not a physical perception pipeline. The integer command transport model replays older commands on increases and drops queued commands on decreases. F1 is simulator-trained and has documented free-space drift. No physical safety, sim-to-real or SO-101/102 performance is established.

Future SO work can reuse the observation/controller/executor boundary but needs object pose/velocity sensing, calibrated frames, Cartesian execution/IK, timing/age checks, reachable workspace and physical safety limits. The Fetch policy distribution, plant gain and contact model must be validated rather than assumed transferable. This release implements none of that hardware work.

Measured host: Darwin 25.5.0, arm64, Python 3.12.14. This was the existing development machine.
