# Failure-aware FetchPush control

**Recover from actuator delay without retraining the robot policy.** A reproducible FetchPush-v4 simulation project that wraps a frozen SAC+HER policy with online actuator identification, a frozen contact dynamics predictor, and Candidate C supervisory switching.

V1 is implemented for release review. Its source-only commit and PR are approved; CI and merge review are pending, and no V1 release has been published. It is a simulation engineering demonstration, with a documented failure case—not physical validation or a claim of universal robustness.

## Demonstrations and artifact access

The approved initial PR is **source-only**. Model/numerical-figure redistribution is owner-authorized in [the hash-specific grant](release/notes/MODEL_WEIGHTS_LICENSE.md); Fetch-rendered footage remains withheld pending separate clearance. It omits runtime weights, standalone or embedded robot footage and new binary figures. Original local review artifacts are preserved. The [textual measured report](release/public/portfolio_v1_release_report.md) and [rights investigation](release/PROVENANCE_AND_RIGHTS.md) distinguish verified behavior from public artifact access.

Both recorded examples use policy 0 and development episode **3,690,000**, with matched initial states and goals and fresh environments/controllers. Persistent three-step delay: disturbed baseline fails at **15.77 cm**; Candidate C succeeds at **3.50 cm**; nominal baseline finishes at **2.45 cm**. On the fixed intermittent schedule, disturbed baseline succeeds at **2.89 cm**, while C fails at **6.13 cm**. Success means final object distance below 5 cm after 50 decisions.

These are actual measured local demonstrations, not public download links. [All 20 selection candidates](release/verification/evidence/selection.json) are disclosed. Running the commands below requires separately authorized hash-pinned runtime inputs. No personal website or social profile is part of this release.

## Architecture

```mermaid
flowchart LR
  O[Observation and goal] --> B[Frozen SAC plus saved normalizer]
  O --> E[Phase E causal actuator estimator]
  H[Past issued commands] --> E
  E --> C[Candidate C change detector]
  C -->|Reliable delayed state| F[Frozen F1 contact prediction]
  H --> F
  O --> F
  F --> B
  C -->|Suspended or unreliable| B
  B --> A[Bounded command]
  A --> H
  A --> D[Evaluator-only disturbance pipeline]
  D --> S[FetchPush-v4 simulator]
  S --> O
```

`Controller.reset()` clears episode history. `Controller.step(observation, goal)` accepts only a 25-element Fetch observation and a 3-element goal, returning a bounded 4-element action and diagnostics. It cannot receive a simulator, condition label, true delay, future schedule, or recovery oracle. The evaluator records privileged fields separately.

The execution path preserves the reference composition in `farc.delaychange.mechanism.run_episode`. The base policy and its normalizer never update. Phase E fits horizontal gripper displacements against issued commands at lags 0–4, using excitation, fit-quality and ambiguity gates. F1 predicts gripper and object state through the estimated action queue. Candidate C monitors competing lag residuals with a Gaussian CUSUM; on change it suspends stale compensation and resets identification, then re-engages only after a reliable fit. Constants remain **h=12, sigma0=4 mm**, nominal plant gain **0.62**.

Candidate C detects changes in the actuator model. It is neither residual RL nor a general final-failure classifier.

## Installation and runtime artifacts

Use a source checkout, Python 3.12 and [uv](https://docs.astral.sh/uv/). The lockfile pins the environment. CPU operation is sufficient.

```bash
uv sync --frozen --group video
```

The runtime bundle is **local review material**, not publicly hosted. The local review workspace has `artifacts/portfolio-v1-runtime-1.tar`; a clean Git clone does not contain that ignored binary. Obtain the authorized review bundle separately, or download the runtime attachment after the proposed V1 release is approved and published. No V1 public download is live yet. See [the packaging plan](release/PACKAGING_PLAN.md). It contains the three unmodified Push checkpoints (including saved normalizers), frozen F1 weights and scaling arrays, exact configurations, and MIT license. [The pinned manifest](configs/portfolio/runtime_manifest.json) lists every file's full SHA-256 and size.

```bash
uv run --frozen python scripts/portfolio.py install \
  --bundle artifacts/portfolio-v1-runtime-1.tar --target artifacts/clean-data
export FARC_DATA_DIR="$PWD/artifacts/clean-data"
uv run --frozen python scripts/portfolio.py verify
```

Installation refuses an existing target, rejects unexpected members and corruption, validates all files, and publishes the new directory only after validation. Choose a new target on a repeat install. The generated review checkout already has `artifacts/clean-data`; verification can be run immediately.

If you already have the research assets, build a bundle locally without training or network access:

```bash
uv run --frozen python scripts/portfolio.py --data-dir /path/to/farc-data \
  bundle --out /path/to/new-runtime.tar
```

The build never uploads anything. The owner has explicitly authorized MIT redistribution of the four pinned model files; see [MODEL_WEIGHTS_LICENSE.md](release/notes/MODEL_WEIGHTS_LICENSE.md). A final read-only GitHub review confirms the repository and listed historical `artifacts-v1` release are now public; earlier private-access notes are historical, and public visibility alone does not grant a new weight license. See [artifact distribution notes](docs/PORTFOLIO_ARTIFACTS.md). No public one-click asset download is claimed.

## Run a matched demonstration

```bash
uv run --frozen --group video python scripts/portfolio.py demo \
  --policy-seed 0 --episode-seed 3690000 --condition persistent3 \
  --include-contact --render --out artifacts/my-persistent-demo
uv run --frozen --group video python scripts/portfolio.py render \
  --input artifacts/my-persistent-demo --out artifacts/my-persistent-demo.mp4
```

Persistent three-step delay is the default. Conditions: `nominal`, `persistent3`, `changing` (delay 1 then 4 at step 20), `intermittent4` (4-step pulses at steps 6–13, 20–27 and 34–41), `noise005`, `noise01`, `delay3_noise005`, `action_noise01`. Position noise uses the existing physically grouped mask. Each command creates a new output; existing outputs are never overwritten.

Omit `--render` for headless trace generation. Each demo produces nominal baseline, disturbed baseline, and Candidate C; `--include-contact` adds the F1 compensation reference. Trace JSON separates controller observation/goal/command/estimates/reliability/alarms/activity/latency from evaluator true delay/executed action/distance/success. Executed actions follow the reference log: clipped float64 commands before the simulator receives a float32 copy. Estimated lag is in 40 ms control steps. Recorded latency covers the controller facade, not OS, sensor or robot transport timing. Frames show post-action state at each completed decision; all panels use the same camera. Videos run at 25 fps with a one-second final hold; diagnostic PNGs share the same 50-step time axis.

Linux rendering requires a working MuJoCo GL backend; for a headless supported GPU setup, configure `MUJOCO_GL=egl`. macOS rendering needs graphics-service access; in the Codex sandbox the render command required an escalation. Run the command from a normal terminal if graphics initialization stalls. Video encoding uses the locked `imageio-ffmpeg` dependency. Graphics support was measured on this macOS machine; Linux rendering is not certified by this release review.

## Bounded evaluation and verification

The predeclared [fixture configuration](configs/portfolio/v1.json) uses 10 development episode seeds × 3 frozen policies × 4 conditions × 3 modes = **360 episodes**, plus **360 independent reference-loop episodes**. This is an engineering smoke test, not a new research sweep. The CLI rejects reserved held-out simulation seeds.

```bash
uv run --frozen python scripts/portfolio.py evaluate --out artifacts/my-evaluation
uv run --frozen python scripts/portfolio.py select-demos --out artifacts/my-selection
```

Evaluation checks exact issued/executed action, outcome and switching parity, complete paired keys and identical initial states. It writes episode/rate/per-policy CSVs, full traces, rescued/harmed counts, paired differences, and 95% episode-seed cluster-bootstrap intervals (2,000 draws). Small-sample smoke intervals describe these fixtures only.

Measured smoke results: persistent delay base **13.3%**, contact-aware **93.3%**, C **93.3%**; intermittent base **93.3%**, contact-aware **70.0%**, C **60.0%**; nominal and position-noise-only **96.7%** for all three. All 360 facade rollouts matched their reference counterparts exactly. See [measured release report](release/public/portfolio_v1_release_report.md).

```bash
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen mypy
uv run --frozen --group video pytest -q -rs
```

Install the bundle into `artifacts/clean-data` before release integration tests. Without it, explicitly marked integration tests skip; unit-only CI is not full release certification. Real-video testing needs graphics access. Frozen scientific source/configuration identity and disk/in-memory weights are checked in the release verification record.

## Archived held-out research evidence

Two frozen confirmations predate V1 packaging. Across held-out **4,000,000–299**, Phase E beats frozen SAC by **+44.92 points [43.1,46.7]**, contact prediction adds **+9.33 [8.3,10.4]**, and its corrected gripper-only ablation contrast is **+8.68 [7.7,9.7]**. Each contrast has 6,300 pairs.

Across held-out **4,000,300–599**, Candidate C improves random transient/on-off delays over the contact-aware reference by **+3.47 points [2.39,4.58]**, persistent delay by **+0.51 [0.17,0.88]**, and a cross-episode timing sham by **+3.17 [2.17,4.19]**. C beats frozen SAC by **+45.04 [43.4,46.6]** on persistent delays, but loses **−2.22 [−3.2,−1.3]** on random transient/on-off delays; its 2-point non-inferiority test there fails. These recorded intervals are conditional on three fixed policies.

To recompute the point estimates from hash-pinned archived episodes without writing the frozen results:

```bash
uv run --frozen python scripts/portfolio.py --data-dir /path/to/research-farc-data \
  archived-points --out artifacts/my-archived-point-check
```

The minimal runtime bundle intentionally excludes archived episode tables. The [historical reproduction report](docs/REPRODUCIBILITY_REPORT.md) documents restoration of the private `artifacts-v1` release and exact reproduction of 72 analysis tables. V1's point checker does not rerun simulation or recompute those confidence intervals. Fresh-directory installation here is not independent-machine reproduction.

## Limits and research history

- **Intermittent delay can make recovery worse.** The limitation video and smoke metrics show this clearly. No thresholds were tuned to remove it.
- Observations are simulator-state poses, rotations and velocities with selected noise injections. This is not a camera/perception validation.
- Delay is integer pure transport delay: increasing lag replays older commands; decreasing lag drops queued commands. Real asynchronous servos, packet loss and jitter differ.
- F1 was trained in this simulator and has documented free-space object drift. Neither model nor base policy has demonstrated physical transfer.
- Final success at 50 steps does not imply safe contact, low force or collision avoidance. No hardware safety claim is made.
- Smoke results use 10 development seeds; historical confidence intervals condition on three policy seeds. Independent-machine installation and video portability remain open.

[Consolidation audit](release/public/portfolio_v1_audit.md) · [E/F1 held-out confirmation](docs/HELDOUT_CONFIRMATION_RESULTS.md) · [G4 results](docs/PHASE_G4_RESULTS.md) · [Phase C negative recovery result](docs/PHASE_C_RECOVERY.md) · [Phase D negative residual study](docs/PHASE_D_COUNTERFACTUAL.md).

Later retraining, hardware-interface and residual-RL branches are preserved, not merged. Negative development results remain at `claude/phase-h-retrained-baseline:docs/PHASE_H_RESULTS.md`, `claude/phase-i-implementation:docs/PHASE_I_RESULTS.md`, `claude/phase-j2-implementation:docs/PHASE_J2_RESULTS.md`, and `claude/residual-rl-amendment-v1:docs/RESIDUAL_RL_RESULTS.md`. Read them with `git show REF:path`. The residual campaign's efficacy gate failed; it is not part of this controller.

## Future SO-101/102 integration

The observation/controller/executor split can support later platform work. An SO adapter would need calibrated frames, object pose/velocity sensing, a reachable workspace, Cartesian-to-joint execution, timestamp/age checks, and physical safety limits. It must validate plant dynamics and delay semantics rather than assume Fetch's gain or F1 model transfers. Existing H0 offline adapters on `claude/hardware-h0` are interface references, not SO drivers or physical validation. No hardware support is implemented in V1.

## Provenance and license

The release branch starts at `d352a279fc295a482832b76b092a878714b4a68f`. Frozen SAC policies originated in [quantrl-fetch](https://github.com/m-alan08/quantrl-fetch); see [PROVENANCE.md](PROVENANCE.md), [DATA.md](docs/DATA.md), and the runtime manifest. Source code is MIT licensed; see [LICENSE](LICENSE). Model artifacts have an owner-recorded MIT grant; their release attachment publication awaits CI/merge review. Rendered robot footage remains withheld.

Final publication review: [checklist](FINAL_RELEASE_CHECKLIST.md), [rights evidence](release/PROVENANCE_AND_RIGHTS.md), [independent verification](release/verification/INDEPENDENT_VERIFICATION.md), and [approval-only commands](release/PUBLISH_COMMANDS.md). No independent-machine result is claimed.
