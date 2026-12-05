Public derivative prepared during final release review. Developer paths were replaced; original local evidence is preserved. Earlier access-status statements are historical; the repository is now public. Consult FINAL_RELEASE_CHECKLIST.md for current blockers. Original report-builder commands describe local evidence generation; the independent verification instructions are authoritative for a fresh machine.

Model/numerical-figure redistribution is now owner-authorized; see release/notes/MODEL_WEIGHTS_LICENSE.md. Robot footage remains withheld.

Standalone asset URLs below are planned and become live only after approved publication. The code-only HTML companion omits robot footage.

# Portfolio V1 consolidation audit

Audit date: 2026-12-05 (America/New_York). Scope: simulation engineering release, not publication novelty. Repository: <WORKSPACE>.

## Decision: ship the frozen compensator and Candidate C

**What works:** a hash-verified frozen SAC+HER FetchPush-v4 policy, causal actuator delay/gain estimation, a frozen contact dynamics predictor, and sequential delay-change supervision already form a working closed-loop simulation controller. The strongest evidence is two frozen held-out confirmations, not the README's original detector/residual hypothesis.

**What to ship:** one small simulation application with matched-seed nominal baseline, disturbed baseline, contact-aware compensation reference, and Candidate C recovery. Call the recovery mechanism “delay compensation with supervisory switching.” Candidate C detects actuator-model changes, suspends stale compensation, resets identification, then resumes when reliable. It is not a learned final-failure classifier, residual RL policy, generic recovery skill library, or hardware-ready controller.

**What is missing:** a short demo CLI, synchronized videos, self-contained artifact installation, a small paired evaluation command, explicit controller contracts, and tested end-user instructions. No new training is needed. Keep negative results as an engineering decision record.

**Shortest reliable path:** start a future `codex/portfolio-v1` branch at `d352a279fc295a482832b76b092a878714b4a68f` (claude/reproducibility-audit), preserve its G4 implementation and frozen constants, add a thin simulation application around the existing loop, then verify and package. Do not merge the latest residual or hardware branch wholesale. No branch was created by this audit.

## Scope, evidence strength and limitations of this audit

Inspected all 37 local branch refs and 32 cached remote branch refs, commit ancestry/history, all branch-tip tracked file inventories, later cumulative documentation/configuration/results, selected runtime source and tests, local checkpoints/models, raw analysis hash records, and the six worktrees. No AGENTS.md was found in the repository scan. Cached remote HEAD is origin/main at e537d9a; local main is a67b396, 31 commits behind. Live `git ls-remote --heads origin` failed: could not resolve github.com. Remote branches created, removed or updated since the last fetch cannot be ruled out. No fetch or remote mutation occurred.

Evidence levels used here:

- **Checked now:** Git topology; checkpoint/model hashes; local raw hashes; held-out paired point estimates and rescued/harmed counts; isolated reproducibility-branch test suite.
- **Recorded evidence:** frozen confidence intervals, statistical decisions, historical simulation equivalence, historical artifact-release verification, training outcomes. These are supported by committed records but were not all rerun today.
- **Proposed:** release scope, new demo commands, interfaces, work estimates and acceptance criteria. These do not describe completed implementation.

No new policy training, experiment sweep, held-out simulation, threshold tuning, hardware implementation, commit, push, merge or branch deletion was performed. Existing raw artifacts were only read. An isolated git archive under /tmp supplied test code. Later residual checkpoints were counted, not individually authenticated; not every line of every historical commit was inspected. This is a comprehensive consolidation inventory and targeted implementation audit, not an independent replication of every experiment.

Evidence notation `REF:path` means the file at that exact Git ref, readable with `git show REF:path`. Unless otherwise specified, E–G4 paths are at d352a279fc295a482832b76b092a878714b4a68f; H/J/hardware/residual paths are at 8e8d4edc8df6096f6546b492d3c0462e7c289606. Many do not exist in the current old main working tree.

## Check 1 — branch inventory and verified lineage

“Integrated” below means the branch tip is an ancestor of cached origin/main, not that a live PR is merged. Behind/ahead counts are relative to cached origin/main. Local/remote twin refs at the same SHA are listed together; all 69 refs are accounted for. The remote symbolic HEAD is excluded from the 32 branch refs.

| Local branch | Tip | Cached remote twin | Behind/ahead | Integrated | Functionality, dependencies and evidence |
|---|---|---|---|---|---|
| claude/codex-followups | dd98c76 | same SHA | 24/0 | yes | B/C/D integrity fixes. prediction/evaluation.py; counterfactual/artifacts.py. Phase B model hash and read-only raw provenance fixes; integrated. |
| claude/failure-aware-robot-status-69cf0e | e537d9a | none | 0/0 | yes | Alias of cached remote main. README.md; src/farc/contact/. No independent implementation beyond E/F1 main. |
| claude/fetchpush-dataset-infrastructure | e3a0def | same SHA | 39/0 | yes | Causal failure dataset. src/farc/prediction/; docs/FAILURE_DATASET.md. Dependency of learned prediction; no recovery efficacy claim. |
| claude/fetchpush-dataset-infrastructure-1ff2ee | 6bfbeb4 | none | 40/0 | yes | Historical README/Phase 1 snapshot. README.md; PROVENANCE.md. Stale status; superseded by B–G4. |
| claude/hardware-h0 | d3c0ca4 | same SHA | 0/50 | no | Offline observation/FIFO/controller/replay. src/farc/hardware/; tests/test_hardware_h0.py. Offline equivalence only; H/J lineage inherited. |
| claude/hardware-h1-prereg | c7313c5 | same SHA | 0/52 | no | H1 free-space identification protocol. docs/HARDWARE_H1_PREREGISTRATION.md. Proposal, execution not approved. |
| claude/hardware-h1-software | 238f255 | same SHA | 0/55 | no | H1 shadow controller and analysis software. docs/HARDWARE_H1_SOFTWARE_READINESS.md. Software readiness; no physical validation. |
| claude/hardware-validation-proposal | db75304 | same SHA | 0/46 | no | Staged hardware plan. docs/HARDWARE_VALIDATION_PROPOSAL.md. Proposal only; no SO-101/102 implementation. |
| claude/phase-b-evaluation | 7c31a04 | same SHA | 31/0 | yes | Learned vs reactive failure predictors. docs/PHASE_B_EVALUATION.md; results/phase_b_evaluation/. Development; model selection used evaluation validation seeds. |
| claude/phase-c-recovery | de1917a | same SHA | 26/0 | yes | Warning-triggered deterministic push recovery. src/farc/recovery/; docs/PHASE_C_RECOVERY.md. Negative development result; do not select. |
| claude/phase-d-counterfactual | afe38c9 | same SHA | 20/0 | yes | Exact simulator branching and residual feasibility. src/farc/counterfactual/; docs/PHASE_D_COUNTERFACTUAL.md. Negative development result; simulator diagnostics. |
| claude/phase-e-actuator-id | 0ceb6ce | same SHA | 12/0 | yes | Causal actuator ID and conservative compensation. src/farc/adaptation/; configs/adaptation/. E pilot/E2 positive persistent delay; integrated dependency of F1. |
| claude/phase-f1-contact-prediction | a94deb2 | same SHA | 2/0 | yes | Frozen contact dynamics and E/F1 confirmation. src/farc/contact/; results/heldout_confirmation_e_f1/. Strong held-out evidence; corrected ablation confirmed. |
| claude/phase-g1-supervisory-switching | ccfcaf9 | same SHA | 0/5 | no | Initial release supervisors and shams. src/farc/supervision/; docs/PHASE_G1_RESULTS.md. Development: A +1.4 transient points; B/C unsupported; historical G1 C is not G2 Candidate C. |
| claude/phase-g2-delay-change-detection | 724f15e | same SHA | 0/15 | no | Sequential CUSUM, reset/suspend candidates. src/farc/delaychange/candidates.py; docs/PHASE_G2_RESULTS.md. Development: C small fixed-grid gain; sham follow-up exploratory. |
| claude/phase-g3-mechanism-isolation | 613673f | same SHA | 0/19 | no | Pause/reset and specificity mechanisms. src/farc/delaychange/mechanism.py; docs/PHASE_G3_RESULTS.md. Development: own-episode timing matters; decomposition sensitive to divergence. |
| claude/phase-g4-heldout-confirmation | 43b550c | same SHA | 0/22 | no | Held-out Candidate C runner/analysis. configs/delaychange/g4_heldout.json; results/phase_g4_heldout/. Held-out efficacy/specificity, plus transient limitation. |
| claude/phase-h-retrained-baseline | 9fdc68a | same SHA | 0/31 | no | Delay-randomized SAC+HER baseline. src/farc/retrain/; docs/PHASE_H_RESULTS.md. Nominal gates failed; held-out deferred; exclude trained arms. |
| claude/phase-i-implementation | d13e1e5 | same SHA | 0/36 | no | Warm-start I-A/I-C training/evaluation. configs/retrain/phase_i.json; docs/PHASE_I_RESULTS.md. Development: both noise gates fail; persistent below C. |
| claude/phase-i-strong-baseline-proposal | cf2b66b | same SHA | 0/32 | no | Warm-start information-matched baseline plan. docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md. Proposal only at this tip. |
| claude/phase-j-diagnostic | 9aa3cc5 | same SHA | 0/37 | no | Analysis of noise-gate failures. docs/PHASE_J_DIAGNOSTIC_REPORT.md. Diagnostic only; no new successful controller. |
| claude/phase-j1-ablation | d5948b9 | same SHA | 0/39 | no | Privileged clean-feature ablations. docs/PHASE_J1_RESULTS.md; results/phase_j1_ablation/. J1/J2 unsupported; I-A failure did not replicate; duplicate-cell erratum. |
| claude/phase-j2-implementation | b2394d0 | same SHA | 0/44 | no | Noise augmented I-A/I-C fine-tuning. docs/PHASE_J2_RESULTS.md; results/phase_j2_evaluation/. Negative: nominal/noise gates fail; delay degrades. |
| claude/phase-j2-proposal | 4921d82 | same SHA | 0/40 | no | Noise augmentation protocol. docs/PHASE_J2_PROPOSAL.md. Proposal only at tip. |
| claude/phase-j3-audit | c51d592 | same SHA | 0/45 | no | Learning dynamics/failure audit. docs/PHASE_J3_LEARNING_DYNAMICS_AUDIT.md. Analysis only; retains unsuccessful retraining history. |
| claude/related-work-novelty | fa8c677 | same SHA | 0/26 | no | Related work and novelty positioning. docs/RELATED_WORK.md; docs/NOVELTY_AUDIT.md. Docs only; not a runtime dependency. |
| claude/reproducibility-audit | d352a27 | same SHA | 0/25 | no | Non-destructive artifact/analysis verifier. scripts/verify_reproduction.py; docs/REPRODUCIBILITY_REPORT.md. Recommended release ancestor; 378 tests pass in audit. |
| claude/research-consolidation | 09a4cd9 | same SHA | 0/24 | no | Technical audit and archive accounting. docs/RESEARCH_AUDIT.md; docs/DATA.md. Corrected held-out accounting; artifacts-v1 recorded. |
| claude/residual-rl-amendment-v1 | 8e8d4ed | same SHA | 0/71 | no | Registered residual campaign on frozen C. src/farc/residual/; docs/RESIDUAL_RL_RESULTS.md. Negative efficacy; NO-GO; latest does not mean strongest. |
| claude/residual-rl-candidate-c | d415179 | same SHA | 0/60 | no | Residual propose/commit core, observation/env. docs/RESIDUAL_RL_INFRASTRUCTURE.md. Draft protocol plus zero-residual equivalence, no efficacy at tip. |
| claude/residual-rl-candidate-c-d01566 | e537d9a | none | 0/0 | yes | Worktree-start alias. README.md. Same e537d9a; no distinct work. |
| claude/residual-rl-eval-harness | abe98f7 | same SHA | 0/62 | no | T-M/T-O, SAC runner/selection/analysis. docs/RESIDUAL_RL_TM_TO_IMPLEMENTATION.md. Infrastructure; no training approved at this historical tip. |
| claude/residual-rl-protocol-corrections | 1813f74 | same SHA | 0/63 | no | Bootstrap/reset and B2 protocol fixes. docs/RESIDUAL_RL_PROTOCOL_REVIEW.md. Pre-training corrections; superseded by registered campaign. |
| claude/residual-rl-robot-control-f80b7e | e537d9a | none | 0/0 | yes | Worktree-start alias. README.md. Same e537d9a; no distinct work. |
| claude/robotics-thread-visuals-885740 | e537d9a | none | 0/0 | yes | Worktree-start alias. README.md. Same e537d9a; no distinct work. |
| m-alan08-patch-1 | 6848c8e | same SHA | 32/0 | yes | Ruff fixes for predictor training. scripts/train_failure_predictor.py. Integrated maintenance. |
| main | a67b396 | DIFFERENT e537d9a | 31/0 | yes | Phase 1/B on local main; E/F1 on cached remote main. README.md; results/. Local main stale by 31 commits; remote main stops before G1. |

Cached origin/main is e537d9a13696cdaca8a83ea2e189ed02dce6f9bc, unlike local main. Every other existing local/remote twin has the same SHA. All post-main research tips descend from cached origin/main; the later cumulative chain is G1 → G2 → G3 → G4 → consolidation → reproducibility → related-work → H → I → J → hardware H0/H1 → residual infrastructure → residual campaign. These are cumulative branch snapshots, not independent plug-ins to merge in parallel.

The useful simulation spine is e537d9a → ccfcaf9 → 724f15e → 613673f → 43b550c → e7aeddd (artifacts-v1) → 09a4cd9 → d352a27. Exact full tip SHAs and branch-specific changed-path inventories are in Appendix A. `git merge-base --is-ancestor` establishes integration; PR state was not queried live.

Preserve all branches. Classify C/D, H/I/J2 and residual efficacy as unsuccessful approaches; G1 alternatives and G2 A/B as superseded candidates; protocol-only branches as historical plans; e537d9a aliases and old README branches as redundant/stale. No evidence proves that their owners have abandoned active work, so “archive candidate” is a release-scope decision, not a claim about intent.

## Check 2 — strongest validated components and results

All differences below are success-rate percentage points. Confidence intervals are recorded 95% episode-seed cluster bootstrap intervals; today's lightweight calculation independently recomputed point estimates and paired counts, not bootstrap intervals. Inference is conditional on three fixed SAC policy seeds; it is not population inference over newly trained policies.

| Component / result | Split and evidence | Verified conclusion / release treatment |
|---|---|---|
| Frozen SAC+HER | Three FetchPush checkpoints, seeds 0/1/2, six total Push/Reach checkpoint hashes checked today | Keep Push policy and its saved normalizer frozen; no new base-policy training |
| Phase B unweighted failure predictor | Development validation: 10 calibration and 10 evaluation episode seeds; all 20 also used in epoch selection | At 5% target FPR: realized 5.8%, lead >10 detection 79.7% vs phase-aware 68.4%. Useful warning research; not untouched held-out evidence and not a successful recovery controller |
| Phase C warning-triggered scripted recovery | Development 3,610,000–099; docs/PHASE_C_RECOVERY.md | Both triggered variants about −1 point, always-on −11; oracle selection +5.5 is unavailable online. Exclude |
| Phase D interpretable residuals | Development 3,621,000–059 split 30/30; 36 candidates; placebo control | No selected correction beats continuation; placebo similarly rescues/harms. Exclude runtime; preserve snapshot tools for diagnostics |
| Phase E actuator ID + compensation | E pilot/E2 development; E/F1 held-out 4,000,000–299 | Held-out Phase E vs SAC +44.9206 [43.1,46.7] on C1–C7, 6,300 pairs, 3,007 rescued/177 harmed. Strong persistent-delay foundation |
| F1 contact-aware dynamics | Training 3,650,000–199; model selection 3,651,000–049; dev eval 3,653,000–099; then frozen held-out | Held-out contact-aware vs Phase E +9.3333 [8.3,10.4], 810 rescued/222 harmed; vs consistent gripper-only +8.6825 [7.7,9.7], 763/216. Ship the frozen model |
| F1 flawed original ablation | Development preregistered ablation | +53.3 contrast is not interpretable: inconsistent relative velocities. Exploratory corrected ablation then held-out +8.7 establishes the usable claim |
| G1 / G2 | Development and calibration; G2 timing sham exploratory | G1 A +1.4 transients; G1 B/C unsupported. G2 sequential C +1.7 fixed transient/on-off vs contact-aware, below +2 practical threshold. Superseded by G4 evidence |
| G3 | Development 3,681,000–999 | C +3.0 on random short/on-off; own-episode specificity +2.4. Replay mechanism interaction sensitive to divergence; do not claim a proved decomposition |
| G4 Candidate C | Held-out 4,000,300–599, 155,700 episodes | P1 C vs contact-aware +3.4722 [2.39,4.58], 3,600 pairs, 270 rescued/145 harmed; P2 persistent +0.5139 [0.17,0.88], 7,200 pairs, 113/76; P3 vs cross-episode sham +3.1667 [2.17,4.19], 258/144. Safety gates passed |
| G4 limitation | Same held-out run | C vs SAC random transient/on-off −2.2222 [−3.2,−1.3], 101 rescued/181 harmed; non-inferiority within 2 points FAILED. Persistent advantage +45.0417 [43.4,46.6], 3,283/40. Never claim universal improvement |
| H/I/J | Development only, later cumulative branches | H nominal gates fail; I both noise gates fail; J1 diagnostics do not support hypotheses and I-A failure does not replicate; J2 noise augmentation worsens nominal/noise/delay. Exclude retrained policies |
| Residual RL registered campaign | Development only; 3,722,000–299 plus 3,740,100–399 (600 evaluation seeds), 53 cells, 17 configurations; docs/RESIDUAL_RL_RESULTS.md | Nominal/delay protection pass, efficacy M +0.30 [−0.09,+0.70] fails +2 threshold and per-network consistency; X generalization not tested under gatekeeping. NO-GO; no held-out residual claim |

### Representative frozen success rates

E/F1 held-out persistent d=3: frozen base 13.4%, Phase E 81.1%, contact-aware 95.0%. Persistent d=4: 10.1%, 77.6%, 93.6%. These are E/F1 conditions, not G4 Candidate C results.

G4 family rates: fixed persistent frozen 49.7%, contact-aware 96.2%, C 96.6%; random-onset persistent 54.7%, 93.2%, 94.2%; random changing value 30.1%, 90.3%, 94.3%; random on-off 90.2%, 80.7%, 86.0%. Pools differ across experiments; do not combine these into a single cross-phase leaderboard or subtract different seed sets.

Evidence: docs/HELDOUT_CONFIRMATION_RESULTS.md; docs/PHASE_F1_RESULTS.md; docs/PHASE_G4_RESULTS.md; results/heldout_confirmation_e_f1/{analysis.json,gatekeeping.csv}; results/phase_g4_heldout/{analysis.json,primary.csv,secondary.csv,success.csv}; docs/PHASE_H_RESULTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_RESULTS.md; docs/RESIDUAL_RL_RESULTS.md. Canonical analysis.json and raw tables are authoritative.

## Check 3 — coherent end-to-end architecture and component selection

```text
reset(seed) → FetchPush-v4 observation + goal → controller observation boundary
                         ↓                         ↓
                 baseline frozen SAC        Phase E estimator
                 with saved normalizer    (past positions + issued actions)
                                                   ↓
                                        Candidate C sequential detector
                                        monitor → compensate → suspend/reset
                                                   ↓
                         issued-command history → frozen F1 prediction
                                                   ↓
                                       same frozen SAC + normalizer
                                                   ↓
                                          clip action to [-1,1]
                                                   ↓
                           experiment-only disturbance wrapper → simulator
                                                   ↓
                    evaluator logs true state/success, separate from controller
```

| Component | Source path | Select? | Integration reason / dependency |
|---|---|---|---|
| Policy and normalizer | src/farc/base_policy/{checkpoint.py,networks.py,normalizer.py}; disturbances/rollout.py FrozenNormalizer | Yes | Hash checks, deterministic inference, saved normalization; no updates |
| Observation layout/environment | src/farc/envs/{factory.py,observation_layout.py} | Yes | FetchPush-v4 25 observation + 3 goal, 4 action, 50 decisions; render_mode already supported |
| Actuator ID | src/farc/adaptation/estimator.py | Yes | Causal 2D displacement fit against issued command history, lags 0–4, reliability gates |
| Contact predictor | src/farc/contact/{dynamics.py,episodes.py} | Yes | Frozen model; predictor callable receives observation, queued issued commands and estimated gain; move_object=True |
| Sequential Candidate C | src/farc/delaychange/candidates.py Sequential; mechanism.py sequential | Yes | Gaussian h=12, sigma0=0.004 m; suspend/reset stale estimate, reliable reacquisition |
| Existing simulation episode loop | src/farc/delaychange/mechanism.py run_episode; schedule.py ScheduledDelaySession | Yes | Reuse normal/base mode, not oracle or replay dependencies; preserve order of observe/estimate/act/issued |
| Contact-aware latch baseline | src/farc/delaychange/stage3.py Latched | Yes, evaluation reference | Separates F1 benefit from C supervision |
| Phase B warning MLP/reactive detectors | src/farc/prediction/; detection/ | Research appendix | Best warning metrics do not imply best closed-loop recovery; not needed by C |
| Scripted recovery / residual nudges | src/farc/recovery/; counterfactual/residuals.py | No | Negative outcomes; counterfactual simulator snapshot is analysis-only |
| H/I/J retrainers / residual SAC | src/farc/retrain/; residual/ | No | Extra training/dependencies and no demonstrated release benefit |
| H0 reusable controller boundary | d3c0ca4:src/farc/hardware/controller.py | Optional selective extraction later | Thin F/K/CA/C composition, imports original scientific code. Do not import entire hardware branch |
| Privileged oracle, true schedule and event replay | contact/episodes.py oracle_prediction; delaychange/mechanism.py EventReplay, oracle_events | Diagnostics only | Must never select actions in the release's recovery mode |

The model is learned dynamics, not a newly trained recovery policy. The Phase E gain division path and delay predictor must not be accidentally combined differently: reproduce the existing selected C path, including gain supplied to F1, rather than inventing a new inverse-gain controller composition. The supervisor and estimator must reset each episode; the policy/normalizer stay unchanged.

## Check 4 — canonical artifacts, seeds and exact reproduction

Canonical archive identity: `artifacts-v1` points to e7aedddf0666b766f6fe13e9d0726298d1bce693. Recorded private release: 29 tar archives plus MANIFEST.json, 764 extracted files, about 1.1 GB. Historical reproduction at this tag checked 29/29 archives, 764/764 files, 6/6 base checkpoints, 72/72 derived tables and 10/10 analysis summaries; 170 checks, zero failures. This was the original machine, not independent reproduction, and reran analysis only. Current live release asset availability and completeness were not verified because network access failed. Later H/I/J/hardware/residual artifacts are not part of that E–G4 archive claim.

Today all six local checkpoint hashes and F1 matched. Local raw files matched all 42 hashes referenced by 15 inspected analysis records (including later H/I/J); the G2 sham record's results directory is `phase_g2_sham_check` but its actual raw directory is `phase_g2_stage3_sham_check`. The naive same-name lookup initially appeared missing; all three files match in the correct directory. No data was missing there. Residual worktree has 529 local .pt files and three .csv.gz files, not a verified archived campaign manifest. Its untracked run directories and trajectories.jsonl are pre-existing and must be preserved.

### Frozen model identities

| Checkpoint | SHA-256 | Size bytes |
|---|---|---|
| fetch_push_fp32_seed0/checkpoint.pt | 07f6244471f87c75b374da3aacd67a31ded3330c737074d1ad38d7081aeb8ef9 | 6221125 |
| fetch_push_fp32_seed1/checkpoint.pt | 1f569ab405ed710b17a931fa1c9af44e3cf33f7d5dc7794db1f6a5ea4761aa4f | 6221125 |
| fetch_push_fp32_seed2/checkpoint.pt | 901ab0c01a2a3a4edda10c51090d532c1d006d95cb3ed71497592e47fd8e09e9 | 6221189 |
| fetch_reach_fp32_seed0/checkpoint.pt | aba3ddaeb84fc50b31fdddefd7d9ede837cc352319ed2833162ae54306b90af5 | 3148533 |
| fetch_reach_fp32_seed1/checkpoint.pt | c96098003621d06a3d518e2e94746860499f56d9b2a99a0cbb0b7c7487061c70 | 3148533 |
| fetch_reach_fp32_seed2/checkpoint.pt | 79c2d8b3c1ac59017ea59f3239049e0ac7ad6600ae29ba3d803285a9f7aa3e87 | 3148533 |

Checkpoint paths are `$FARC_DATA_DIR/checkpoints/<id>/checkpoint.pt`, default <HOME>/farc-data/checkpoints/<id>/checkpoint.pt. F1 is `$FARC_DATA_DIR/models/contact_predictor/model.pt`, SHA-256 `8a960329371c7b31d81ae2e2dc16998fde75d4b4feeeb59b624900127befe363`; model.json records width 256, weight_decay=0, two tanh hidden layers, 352,800 training transitions. Phase B's models exist at models/failure_predictor/{unweighted,weighted}.pt but are not V1 runtime requirements.

Training provenance caveat: checkpoints.json says FetchPush training commit fdb6266 with configs/fetch_push.json, but that file first appears at upstream 95e9611. docs/DATA.md corrects this. Later H records a nominal seed-0 retrain bitwise identical to the frozen seed-0 tensors on this machine; do not generalize that to every checkpoint/platform. Reach came from a dirty tree and is unnecessary for Push V1.

### Seed and configuration register

| Config path | Exact seed fields and RNG fields |
|---|---|
| configs/adaptation/phase_e2_delay.json | {"bootstrap_seed": 20261401, "debug_episodes": 10, "debug_seed_offset": 3640000, "evaluation_episodes": 100, "evaluation_seed_offset": 3641000, "perturbation_seed": 20261401, "shuffle_seed": 20261402} |
| configs/adaptation/phase_e_pilot.json | {"bootstrap_seed": 20261301, "evaluation_episodes": 30, "evaluation_seed_offset": 3632000, "perturbation_seed": 20261301, "selection_episodes": 20, "selection_seed_offset": 3631000} |
| configs/contact/heldout_confirmation.json | {"bootstrap_seed": 20261601, "debug_episodes": 10, "debug_seed_offset": 3655000, "evaluation_episodes": 300, "evaluation_seed_offset": 4000000, "perturbation_seed": 20261601} |
| configs/contact/phase_f1_dynamics.json | {"perturbation_seed": 20261501, "selection_episodes": 50, "selection_seed_offset": 3651000, "train_seed": 0, "training_episodes": 200, "training_seed_offset": 3650000} |
| configs/contact/phase_f1_eval.json | {"bootstrap_seed": 20261502, "debug_episodes": 10, "debug_seed_offset": 3652000, "evaluation_episodes": 100, "evaluation_seed_offset": 3653000, "perturbation_seed": 20261502} |
| configs/counterfactual/phase_d_full.json | {"bootstrap_seed": 20261215, "episode_seed_offset": 3621000, "episodes": 60, "excluded_seed_ranges": [[3620000, 3620005]], "perturbation_seed": 20261215, "split_seed": 0} |
| configs/counterfactual/phase_d_pilot.json | {"bootstrap_seed": 20261215, "episode_seed_offset": 3620000, "episodes": 5, "excluded_seed_ranges": [], "perturbation_seed": 20261215, "split_seed": 0} |
| configs/counterfactual/phase_d_placebo.json | {"bootstrap_seed": 20261215, "episode_seed_offset": 3621000, "episodes": 60, "excluded_seed_ranges": [[3620000, 3620005]], "perturbation_seed": 20261215, "split_seed": 0} |
| configs/delaychange/g2_stage1.json | {"bootstrap_seed": 20261603, "debug_episodes": 10, "debug_seed_offset": 3670000, "mechanism_episodes": 50, "mechanism_seed_offset": 3671000, "perturbation_seed": 20261603} |
| configs/delaychange/g2_stage3.json | {"bootstrap_seed": 20261604, "calibration_episodes": 100, "calibration_seed_offset": 3672000, "debug_episodes": 10, "debug_seed_offset": 3670000, "evaluation_episodes": 100, "evaluation_seed_offset": 3673000, "perturbation_seed": 20261604} |
| configs/delaychange/g3_mechanism.json | {"bootstrap_seed": 20261700, "debug_episodes": 10, "debug_seed_offset": 3680000, "evaluation_episodes": 1000, "evaluation_seed_offset": 3681000, "perturbation_seed": 20261700} |
| configs/delaychange/g4_heldout.json | {"bootstrap_seed": 20261800, "confirmation_episodes": 300, "confirmation_seed_offset": 4000300, "debug_episodes": 10, "debug_seed_offset": 3690000, "perturbation_seed": 20261800} |
| configs/detectors/phase_aware_push.json | {"bootstrap_seed": 20261117} |
| configs/detectors/progress_deficit_grid.json | {"bootstrap_seed": 20261116} |
| configs/detectors/threshold_sweep_push.json | {"bootstrap_seed": 20261119} |
| configs/disturbances/phase1_extended.json | {"episode_seed_offset": 3500000, "episodes": 100, "perturbation_seed": 20261115} |
| configs/disturbances/pilot.json | {"episode_seed_offset": 3000000, "episodes": 20, "perturbation_seed": 20261114} |
| configs/prediction/phase_b_evaluation.json | {"bootstrap_seed": 20261115, "calibration_seed": 0, "split_seed": 0} |
| configs/recovery/phase_c_development.json | {"bootstrap_seed": 20261201, "episode_seed_offset": 3610000, "episodes": 100, "perturbation_seed": 20261201} |
| configs/residual/residual_rl.json | {"bootstrap_seed": 20261900, "evaluation_seeds": 600, "generator_seed": 20261900, "network_seeds": [0, 1, 2], "seed_blocks": {"debugging": [3720000, 3720010], "evaluation": [3722000, 3722300], "evaluation_extension": [3740100, 3740400], "selection": [3721000, 3721100], "training": [3710000, 3720000], "training_2": [3730000, 3740000], "training_monitor": [3740000, 3740100]}} |
| configs/retrain/phase_h.json | {"debug_episodes": 10, "debug_seed_offset": 3700000, "evaluation_episodes": 300, "evaluation_seed_offset": 3701000, "training_generator_seed": 20261900, "training_seeds": [0, 1, 2]} |
| configs/retrain/phase_i.json | {"bootstrap_seed": 20262000, "debug_episodes": 10, "debug_seed_offset": 3700100, "evaluation_episodes": 300, "evaluation_seed_offset": 3702000, "perturbation_seed": 20262050, "training_generator_seed": 20262000, "training_seeds": [0, 1, 2]} |
| configs/retrain/phase_j1.json | {"bootstrap_seed": 20262100, "debug_episodes": 10, "debug_seed_offset": 3700200, "evaluation_episodes": 300, "evaluation_seed_offset": 3703000, "perturbation_seed": 20262100} |
| configs/retrain/phase_j2.json | {"bootstrap_seed": 20262200, "debug_episodes": 10, "debug_seed_offset": 3700300, "evaluation_episodes": 300, "evaluation_seed_offset": 3704000, "perturbation_seed": 20262250, "training_generator_seed": 20262200, "training_noise_seed": 20262300, "training_seeds": [0, 1, 2]} |
| configs/supervision/phase_g1.json | {"bootstrap_seed": 20261602, "calibration_episodes": 50, "calibration_seed_offset": 3661000, "debug_episodes": 10, "debug_seed_offset": 3660000, "evaluation_episodes": 100, "evaluation_seed_offset": 3662000, "perturbation_seed": 20261602} |

Held-out blocks 4,000,000–299 (E/F1) and 4,000,300–599 (G4) are already used. Earlier documents that say “never used” or reserve 4,000,300+ are time-local and superseded by G4 and DATA.md. Latest residual record says 4,000,600–899 unused; that was not independently proved by exhaustively scanning every local file. Do not tune or run new release development on reserved held-out seeds. Reuse archived data for reporting and existing debugging/development seeds for engineering parity.

Exact selected estimator: nominal_gain=0.62, window=10, max_lag=4, min_transitions=4, min_excitation=0.000225, min_r2=0.8, min_margin=2. Candidate C: Gaussian C_threshold=12, C_sigma0_mm=4; Sequential defaults kappa=0.5 and window=10. G4 perturbation/bootstrap seed=20261800, 10,000 resamples. E/F1 perturbation/bootstrap seed=20261601, 10,000 resamples. Complete canonical JSON configs and SHA-256s are embedded in Appendix B; schedule generation is code-defined in delaychange/random_schedules.py and stage3.py and must be version-pinned too.

### Existing reproduction commands (reference only; not executed by this audit)

Run in a separate clean checkout, with your own restored FARC_DATA_DIR. Do not use an existing write-once research directory for new output. Network credentials are required for the currently recorded private archive.

```bash
git clone https://github.com/m-alan08/failure-aware-robot-control.git farc-reproduction
cd farc-reproduction
git checkout --detach artifacts-v1
uv sync --frozen
gh release download artifacts-v1 --dir ../farc-release
# Verifier is newer than the artifact tag; preserve the pristine tag checkout.
git show d352a279fc295a482832b76b092a878714b4a68f:scripts/verify_reproduction.py > ../verify_reproduction.py
uv run --frozen python ../verify_reproduction.py --repo . --release-dir ../farc-release --data-dir ../farc-restored --extract --report ../farc-reproduction.json
```

The verifier checks HEAD/tag and clean-tree requirements; it is not a generic release-branch verifier yet. It refuses nonempty extraction targets. It covers E pilot, E2, F1 eval, E/F1 confirmation, G1, G2 stages 1/3, G2 exploratory sham, G3 and G4. It does not reproduce Phase B/C/D analyses, training, calibration selection, or raw simulation generation.

Historical analysis entry points at the recommended lineage:

```bash
uv run python scripts/run_contact_evaluation.py --config configs/contact/phase_f1_eval.json --analyze-only
uv run python scripts/run_heldout_confirmation.py --config configs/contact/heldout_confirmation.json --analyze-only
uv run python scripts/run_g4_heldout.py --analyze-only
```

These commands rewrite derived results, so they were not run against existing artifacts today. Prefer the in-memory archive verifier above for preservation. For future isolated debugging simulation, existing commands are `uv run python scripts/run_contact_evaluation.py --debug` and `uv run python scripts/run_g4_heldout.py --debug --processes 1`; they require separate data roots and refuse existing debug outputs. Default G4/confirmation commands run used held-out blocks and are deliberately not the portfolio quickstart. Phase 1's `scripts/reproduce_phase1.sh` runs 12,600 episodes and detector evaluations; it is not a minimal demo. Never use `train_contact_predictor.py` or a residual campaign driver as the install path.

## Check 5 — privileged-information and deployment-boundary audit

| Path / result | Information privilege | Consequence |
|---|---|---|
| Phase B offline dataset/reactive comparisons | Ground-truth gripper/object state features; observation noise affects motion but not those offline features | Detection metrics are not evidence for a noisy physical perception pipeline. Validation epoch selection also reaches the evaluation subset |
| Phase C online recovery | Controller view after observation noise, goal and past base actions | Causal online implementation, but efficacy negative. Oracle picks base failures using future outcomes and is not deployable |
| Phase D snapshot branches | Full MuJoCo state, RNG and environment restoration to compare alternative futures | Valid simulation counterfactual tool; not a deployable prediction/recovery interface |
| E estimator and selected F1/C actions | Noisy observation and issued-command history; estimated delay/gain | No disturbance labels or true transition times needed to choose normal-mode actions. This is causal under the simulation observation contract |
| F1 dynamics training/evaluation | Simulator state targets and executed actions; offline prediction error at true delay horizon/queue; contact classification from true states | Training supervision and diagnostic scoring are privileged. “Contact-aware” is a dynamics model, not an online true-contact sensor. Do not present oracle error metrics as sensor-only deployment proof |
| ORACLE / PRIV_* / true mode | True gain/delay, future schedule, simulator lookahead, or exact transition times | Exclude all from shipped action selection. G3 supporting oracle mechanism check is privileged; residual P is privileged true-delay headroom |
| G3 EventReplay / shams | Stored alarms, sometimes from a different episode or true schedule | Experimental controls, not standalone online controllers. Full C runs its own causal detector |
| G4 evaluation labels/logging | True delay, success, family and condition recorded by simulator | Permissible for scoring; evaluator must be isolated so these fields cannot flow into controller.step |
| H0 observation adapter | 25 Fetch-compatible entries reconstructed from full raw pose/velocity/finger state | A clean software boundary exists, but real sensing, calibration, workspace and timing availability are unvalidated |

Source evidence: prediction/features.py and evaluation.py; recovery/rollout.py; counterfactual/session.py; adaptation/estimator.py; contact/episodes.py Predictor, oracle_prediction and queued_commands; contact/data.py horizon_pairs/contact_flags; delaychange/candidates.py Sequential; mechanism.py run_episode normal/base/true and oracle_events; stage3.py PRIVILEGED. The normal G3/G4 loop computes true delay for logging even when C does not use it. That shared scope is a maintainability hazard; the release boundary should make privileged data structurally unavailable, with a label-invariance test.

The selected stack is label-free online, not free of simulator assumptions. Fetch observations supply exact poses, rotations and velocities except the injected noise mask, including quantities not yet available on SO hardware. Known queued commands assume the model's pure integer transport-delay semantics (replay older commands on delay increases; drop queued commands on decreases). Real packet loss, asynchronous sensing, actuator servo dynamics and contact shifts are outside validation.

## Check 6 — minimal implementation work and prioritized plan

No proposed command in this section exists yet. Estimated effort assumes the existing environment and artifacts remain available; estimates are engineering judgments, not measured delivery promises.

| Priority | Task and concrete deliverable | Dependency / completion evidence | Indicative effort |
|---|---|---|---|
| P0 | Establish codex/portfolio-v1 at d352a27 in a future isolated branch; retain research history and pin policy/model/config manifests | Verify baseline tests and unchanged core-file hashes; no blanket merge | 0.5 day |
| P0 | Add simulation-only Controller.reset/step facade around existing C loop, baseline and CA; explicit observation/action/diagnostic records | Compare commands and switches against mechanism.run_episode on development/debug fixtures; no scientific-rule changes | 0.5–1 day |
| P0 | Add demo CLI with baseline nominal, baseline disturbed and C disturbed; optional CA; default persistent delay 3 | Same policy seed, reset seed, goal and shared noise draws across disturbed modes; new output directory only | 0.5–1 day |
| P0 | Small artifact bundle + installer/verifier containing Push checkpoints, F1 and manifests; no training dependency | Fresh data root install; missing/corrupt assets fail before rollout; licensing/access check | 0.5–1 day |
| P1 | Paired evaluation/report CLI, explicit fixed config + seed list, completeness/duplicate checks and CI reporting | Reproduce frozen archived point estimates and run a bounded development smoke evaluation | 0.5–1 day |
| P1 | RGB render and MP4 encoder, synchronized three-panel video with common frame/goal scale and overlays | 50 decision frames per episode plus documented reset/final hold; 25 Hz simulated control; headless support checked | 0.5–1 day |
| P1 | Rewrite README as install → verify → demo → evaluate → video; architecture and limitations; version metadata | Fresh-machine instructions followed, no local paths silently required | 0.5 day |
| P1 | CI with unit/static checks plus artifact-backed small integration/render job | Report skips explicitly; core demo cannot pass by skipping artifacts | 0.5 day |
| P2 | Optional extraction of H0's generic controller composition/logging after parity review; future SO interface note | Only selected files and dependency closure; no robot drivers, no H1 execution | Deferred unless it reduces P0 complexity |

Expected shortest reliable scope is roughly 4–7 focused engineering days plus independent-machine verification and access resolution. Rendering and artifact distribution are the largest external uncertainties. Do not expand into retraining, new recovery skills, delay detector tuning or SO support to finish V1.

Proposed user experience (design specification): `uv run python scripts/demo.py --policy-seed 0 --episode-seed 3690000 --disturbance delay3 --out artifacts/demo`; `uv run python scripts/evaluate_portfolio.py --config configs/portfolio/v1.json --out artifacts/eval`; `uv run python scripts/render_demo.py --input artifacts/demo --out artifacts/demo.mp4`. These paths are deliberately marked proposed, not reproduction commands. A fixed default seed must not promise success until measured; choose showcased episodes by a documented rule on development seeds, report all tested outcomes, and include a known limitation clip.

Pairing is by (policy seed, condition, episode seed). Each arm gets its own fresh environment/controller, identical reset seed, identical perturbation RNG construction and condition. Nominal comparison shares initial state/goal but intentionally lacks disturbance. Never run the three arms sequentially in one environment without reset. Disturbance acts after the controller in baseline and C alike. Measure final-step distance/success under the existing 5 cm / 50-step criterion, not ever-hit success. Record issued and executed actions separately, latency, estimated delay, compensation activity and C alarms. Log true delay solely under evaluator diagnostics.

## Check 7 — proposed release branch and preservation strategy

Use d352a27 rather than local main, cached remote main, or the newest 8e8d4ed. It already contains G4, research consolidation and the non-destructive verifier, while preceding retraining/hardware/residual scope. This is verified ancestor selection, not a blind merge.

Keep existing scientific modules byte-identical initially. Add `src/farc/demo/` (proposed) or a small application facade; preserve import compatibility for archival analysis. Do not prune core counterfactual modules merely because counterfactual research is out of scope: EpisodeSession and schedule/predictor code import them. A dependency audit is required before later cleanup. Keep historical results and docs intact; add a release-facing landing page that labels research records by split/outcome.

If H0 code is useful, inspect dcf6b65 (adapter/controller/FIFO/logging), 5249d05 (offline tests), 186a0b5 (offline benchmark/docs) and d3c0ca4 (typing fixes), then port only the simulation-relevant facade with tests. Whole-commit cherry-picks can drag hardware docs and retraining imports; a reviewed file-level patch is safer. There is no need to take H1 or residual code. No cherry-pick is performed here.

Preservation: leave all branch refs, tags and raw outputs untouched. Inventory local untracked residual campaign files before any future worktree cleanup; the Git history alone does not preserve ignored .pt/.csv.gz or untracked logs. Make a separate manifest/archive of later negative campaigns only if authorized in a subsequent implementation task. The current audit creates only its two requested reports.

## Check 8 — future SO-101/102 interface feasibility

Feasible software boundaries, not demonstrated physical transfer. H0 already supplies RawState → Fetch observation validation, a controller step record, command FIFO, timestamp checks, write-once logs and replay equivalence. It was designed around Fetch/Franka-style Cartesian state, not a verified SO-101/102 driver. Recorded H0 evidence: 8,100 reset matches; 405,000 adapter-path command matches for F/K/CA; C open-loop original-loop parity on 2,700 base trajectories with 7,614 alarms; local pipeline p99 about 0.27 ms. Those are offline simulation replay/latency results, not physical recovery success. Hardware branch records 436 tests historically; today's 378-test result applies only to the earlier recommended simulation ancestor.

Proposed portable contracts:

- ObservationPacket: monotonic timestamp, gripper pose/velocity, object pose/linear/angular velocity, finger state, goal, frame ID and validity/age. Adapter produces the existing 25 values plus separate 3D goal, in meters/radians and per-step velocity scaling at dt=0.04 s. Missing data must not be silently filled with ground truth or zeros.
- Controller: reset then step(observation, goal) → normalized bounded 4D Cartesian displacement command and diagnostics; receives no env, MuJoCo object, condition label or true delay. Diagnostics include mode, estimated delay/gain, reliability, alarm and reset point.
- Action executor: map xyz ×0.05 m to platform Cartesian motion, then platform IK/joint limits/workspace checks and timing; finger handling explicit. This mapping requires SO-specific kinematics, calibration, reachability and safety validation. Raw servo position commands are not Fetch actions.
- Recovery interface: supervisory monitoring/compensating/suspended/pending state, reliable reacquisition and reset; no unimplemented regrasp skill implied. External stop/timeout belongs to the application and future platform executor.

SO blockers: full object rotation/velocity sensing, camera/base/world calibration, Fetch workspace and policy distribution mismatch, object/table dynamics mismatch in F1, Cartesian execution accuracy, real delay/jitter/drop semantics, actuator limits and control period. H0 fixes 25 Hz and has placeholder calibration refusal; none proves matching the SO plant's gain of 0.62 or predictive contact model. Future physical work may need a different base policy/model despite clean interfaces; no policy transfer claim is justified. No hardware code was added.

## Check 9 — release acceptance criteria

| Area | Concrete pass condition |
|---|---|
| Installation | Clean clone on a documented supported OS/Python 3.12 CPU environment; `uv sync --frozen`; assets installed from a documented accessible location without training; checkpoint/model/config hashes verified; no developer home paths required |
| Artifact distribution | Versioned minimal runtime bundle with full hashes, provenance, access/licensing review, safe extraction and corruption/missing-file tests; public portfolio reader can obtain required assets or private access limitation is explicit |
| Unit/static tests | Ruff, format and mypy pass; estimator lag/reliability, C suspend/reset/reacquire, episode reset, queue semantics, normalization and clipping covered; existing 378-test ancestor suite retained |
| Core integration | Frozen baseline parity and CA/C parity against reference loop on fixed development fixtures; policy and normalizer tensors unchanged before/after; repeated runs reproduce actions/outcomes on supported platform; tests fail on missing runtime assets |
| Information boundary | Swapping/removing condition labels and true-delay diagnostics cannot change controller outputs for fixed observation/command histories; no simulator handle enters controller; oracle modes unavailable in demo recovery |
| Pairing and metrics | Exactly one row per policy/condition/episode/mode; complete paired keys, no duplicates/NaNs; same seeds and disturbance draws; final success/distance, rescued/harmed counts and policy-specific rates reported |
| Quantitative release check | Archived point estimates recover E/F1 H1 +44.9206, H2 +9.3333, H3 +8.6825 and G4 P1 +3.4722, P2 +0.5139, P3 +3.1667 points within rounding tolerance; frozen table CIs reproduced by archived verifier or numerical agreement documented |
| Small runnable evaluation | Predeclare a bounded development fixture set (e.g. 10 seeds ×3 policies × nominal, persistent d3, noise-only, intermittent delay ×3 controller modes =360 episodes); preserve outcomes rather than tune to pass; paired persistent benefit and nominal parity checked against reference, not an invented new accuracy target |
| Demo | One command creates nominal baseline, disturbed baseline and C recovery traces for matched reset seeds; CLI exits nonzero for invalid assets/configs; help/defaults work; no training or full study launched |
| Video | One documented command emits playable MP4 plus per-episode metadata; synchronized modes, policy/episode seeds, timestep, success/distance, estimated delay/mode visible; renderer/encoder dependency declared; no hand-selected held-out success montage |
| Reproducibility | Fresh independent machine runs install, smoke demo, artifact hashes and archived analysis verification; record OS/CPU/dependencies. Bitwise claims restricted to supported same-version context; numerical deviations disclosed |
| Documentation | README updated to V1 status, architecture, commands, expected outputs, artifact size/runtime, known failures and research archive map; frozen config and artifact manifest bundled |
| Limitations | Explicit simulation-only claim; persistent vs transient tradeoff, noisy exact-state observation assumption, pure transport-delay semantics, F1 free-space drift and three-policy conditional inference stated; no hardware or universal-robustness claim |

Do not make “beats SAC on all disturbances” a release gate: current held-out evidence refutes it. Do not change frozen thresholds to pass a portfolio evaluation. Rendering needs an encoder dependency and platform GL setup; factory render support exists but no tracked end-user video path was found.

## Check 10 — blockers, missing data and current verification record

**Blocking polished release:** no unified demo/evaluation/video commands; runtime assets external and private release access not verified live; no independent install/analysis/simulation verification; current main/README misrepresent completed work; generic no-privilege interface not yet packaged.

**Not blockers to simulation V1:** residual efficacy is negative; H/I/J gates fail; hardware execution is not approved/validated; no SO-101/102 adapter exists. Keep these outside the runtime acceptance scope.

**Uncertainty to retain:** cached refs may be stale; historical archive availability is recorded, not checked live; historical 72-table and CI reproduction not rerun today; no new raw simulator regeneration today outside test fixtures; residual campaign full data integrity/archive coverage not checked; platform rendering untested; no full dependency installation from empty cache; no new fresh-machine CI run or full static-check run today. A release candidate must resolve these within its stated scope.

Tests run now: first invoking snapshot tests from the old main cwd caused collection to look for main/scripts/verify_reproduction.py and fail. Corrected by running from <TASK_TEMP> with PYTHONPATH pointing to its own src. Final result: **378 passed in 59.16 seconds**, no skips reported, using existing local checkpoints and data; pytest cache disabled and Python bytecode writes disabled for the successful run. This is a code snapshot test, not a fresh locked install or release certification. Existing environment: torch 2.14.1, numpy 2.5.4, pandas 3.0.6, mujoco 3.11.0, gymnasium 1.4.0, gymnasium-robotics 1.4.2, pytest 9.1.1. CI currently runs uv sync --locked, Ruff, format, mypy and pytest on ubuntu-latest but artifact-dependent tests may skip without data.

Today checked held-out raw row counts: E/F1 40,500, G4 155,700; key uniqueness and no missing success values; all requested contrast pair sets complete. Exact paired counts are in Appendix C. No bootstrap was tuned or rerun. Existing results/reproduction/verification_report.json provides the separate historical 170-check evidence.

Final answer to the engineering question: the science needed for a credible narrow simulation portfolio already exists. Ship frozen online delay compensation and Candidate C with honest transient limitations. Finish the application and reproducibility envelope; do not reopen policy research to finish V1.

## Appendix A — immutable branch evidence and changed-path inventory

Each entry lists exact SHA and changes since its merge-base with cached origin/main. Integrated historical branches can have zero changed paths because they are already in main; their purpose is recorded in Check 1. This inventory records source/config/result/test paths without creating copies of research artifacts.

### claude/codex-followups

Tip: dd98c760b6558e575376498cb7ea812d7c7b1920. Subject: Check the predictor hash against Phase B, keep rollout provenance on --analyze-only, narrow the oracle comment.

No branch-only changes relative to merge-base with cached origin/main.

### claude/failure-aware-robot-status-69cf0e

Tip: e537d9a13696cdaca8a83ea2e189ed02dce6f9bc. Subject: Merge pull request #7 from m-alan08/claude/phase-f1-contact-prediction.

No branch-only changes relative to merge-base with cached origin/main.

### claude/fetchpush-dataset-infrastructure

Tip: e3a0def124b2657d56c0a8993da0d913dedc76da. Subject: Add causal FetchPush failure-prediction dataset infrastructure.

No branch-only changes relative to merge-base with cached origin/main.

### claude/fetchpush-dataset-infrastructure-1ff2ee

Tip: 6bfbeb44b8d9c0526f2ee7ad7599888a6922d430. Subject: Add the README: research hypothesis, findings, architecture, setup, reproduction and roadmap.

No branch-only changes relative to merge-base with cached origin/main.

### claude/hardware-h0

Tip: d3c0ca45d5c5a8a8837d9aa087179df8d6e73daf. Subject: Fix mypy errors in H0 replay, scripts, tests and J-3 audit (no behaviour change).

configs (10 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/hardware/h0_template.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/retrain/phase_j2.json; configs/supervision/phase_g1.json.

docs (43 changed paths): docs/DATA.md; docs/HARDWARE_H0_IMPLEMENTATION.md; docs/HARDWARE_H0_RESULTS.md; docs/HARDWARE_H1_READINESS.md; docs/HARDWARE_VALIDATION_PROPOSAL.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_AMENDMENTS.md; docs/PHASE_J2_PROPOSAL.md; docs/PHASE_J2_RESULTS.md; docs/PHASE_J3_LEARNING_DYNAMICS_AUDIT.md; docs/PHASE_J3_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (173 changed paths): results/hardware_h0; results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j2_evaluation; results/phase_j2_training; results/phase_j3_audit; results/phase_j_diagnostics; results/reproduction.

scripts (19 changed paths): scripts/check_phase_h_port.py; scripts/hardware_h0_benchmark.py; scripts/hardware_h0_replay.py; scripts/phase_j3_audit.py; scripts/phase_j_diagnostics.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/run_phase_j2_evaluation.py; scripts/run_phase_j2_training.py; scripts/verify_reproduction.py.

src (55 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/hardware/__init__.py; src/farc/hardware/config.py; src/farc/hardware/controller.py; src/farc/hardware/fifo.py; src/farc/hardware/logging.py; src/farc/hardware/observation.py; src/farc/hardware/pipeline.py; src/farc/hardware/replay.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/checkpoints_phase_j2.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/evaluation_j2.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/phase_j2.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (15 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_hardware_h0.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_phase_j2.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/hardware-h1-prereg

Tip: c7313c51745eb903b16cb36affcf248c339d5210. Subject: Revise H1 pre-registration: approved design decisions (execution not approved).

configs (10 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/hardware/h0_template.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/retrain/phase_j2.json; configs/supervision/phase_g1.json.

docs (44 changed paths): docs/DATA.md; docs/HARDWARE_H0_IMPLEMENTATION.md; docs/HARDWARE_H0_RESULTS.md; docs/HARDWARE_H1_PREREGISTRATION.md; docs/HARDWARE_H1_READINESS.md; docs/HARDWARE_VALIDATION_PROPOSAL.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_AMENDMENTS.md; docs/PHASE_J2_PROPOSAL.md; docs/PHASE_J2_RESULTS.md; docs/PHASE_J3_LEARNING_DYNAMICS_AUDIT.md; docs/PHASE_J3_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (173 changed paths): results/hardware_h0; results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j2_evaluation; results/phase_j2_training; results/phase_j3_audit; results/phase_j_diagnostics; results/reproduction.

scripts (19 changed paths): scripts/check_phase_h_port.py; scripts/hardware_h0_benchmark.py; scripts/hardware_h0_replay.py; scripts/phase_j3_audit.py; scripts/phase_j_diagnostics.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/run_phase_j2_evaluation.py; scripts/run_phase_j2_training.py; scripts/verify_reproduction.py.

src (55 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/hardware/__init__.py; src/farc/hardware/config.py; src/farc/hardware/controller.py; src/farc/hardware/fifo.py; src/farc/hardware/logging.py; src/farc/hardware/observation.py; src/farc/hardware/pipeline.py; src/farc/hardware/replay.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/checkpoints_phase_j2.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/evaluation_j2.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/phase_j2.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (15 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_hardware_h0.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_phase_j2.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/hardware-h1-software

Tip: 238f255000312d9bd1610c80df491ca45f5a10f7. Subject: Adopt H1 amendments A1-A4 and implement them (H1 still not approved).

configs (10 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/hardware/h0_template.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/retrain/phase_j2.json; configs/supervision/phase_g1.json.

docs (46 changed paths): docs/DATA.md; docs/HARDWARE_H0_IMPLEMENTATION.md; docs/HARDWARE_H0_RESULTS.md; docs/HARDWARE_H1_AMENDMENT_OPTIONS.md; docs/HARDWARE_H1_PREREGISTRATION.md; docs/HARDWARE_H1_READINESS.md; docs/HARDWARE_H1_SOFTWARE_READINESS.md; docs/HARDWARE_VALIDATION_PROPOSAL.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_AMENDMENTS.md; docs/PHASE_J2_PROPOSAL.md; docs/PHASE_J2_RESULTS.md; docs/PHASE_J3_LEARNING_DYNAMICS_AUDIT.md; docs/PHASE_J3_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (174 changed paths): results/hardware_h0; results/hardware_h1_amendments; results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j2_evaluation; results/phase_j2_training; results/phase_j3_audit; results/phase_j_diagnostics; results/reproduction.

scripts (20 changed paths): scripts/check_phase_h_port.py; scripts/h1_p1_amendment_check.py; scripts/hardware_h0_benchmark.py; scripts/hardware_h0_replay.py; scripts/phase_j3_audit.py; scripts/phase_j_diagnostics.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/run_phase_j2_evaluation.py; scripts/run_phase_j2_training.py; scripts/verify_reproduction.py.

src (57 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/hardware/__init__.py; src/farc/hardware/config.py; src/farc/hardware/controller.py; src/farc/hardware/fifo.py; src/farc/hardware/h1_analysis.py; src/farc/hardware/logging.py; src/farc/hardware/observation.py; src/farc/hardware/pipeline.py; src/farc/hardware/replay.py; src/farc/hardware/shadow.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/checkpoints_phase_j2.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/evaluation_j2.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/phase_j2.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (16 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_hardware_h0.py; tests/test_hardware_h1_software.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_phase_j2.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/hardware-validation-proposal

Tip: db753043ca140e06bc692f94e0e358451e8e12ef. Subject: Propose staged hardware validation (proposal only; no hardware, deployment or experiments).

configs (9 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/retrain/phase_j2.json; configs/supervision/phase_g1.json.

docs (40 changed paths): docs/DATA.md; docs/HARDWARE_VALIDATION_PROPOSAL.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_AMENDMENTS.md; docs/PHASE_J2_PROPOSAL.md; docs/PHASE_J2_RESULTS.md; docs/PHASE_J3_LEARNING_DYNAMICS_AUDIT.md; docs/PHASE_J3_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (171 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j2_evaluation; results/phase_j2_training; results/phase_j3_audit; results/phase_j_diagnostics; results/reproduction.

scripts (17 changed paths): scripts/check_phase_h_port.py; scripts/phase_j3_audit.py; scripts/phase_j_diagnostics.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/run_phase_j2_evaluation.py; scripts/run_phase_j2_training.py; scripts/verify_reproduction.py.

src (47 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/checkpoints_phase_j2.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/evaluation_j2.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/phase_j2.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (14 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_phase_j2.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/phase-b-evaluation

Tip: 7c31a0499030fe24678fcc1f5009ed97b0acffb0. Subject: Add Phase B evaluation of learned failure predictors vs reactive detectors.

No branch-only changes relative to merge-base with cached origin/main.

### claude/phase-c-recovery

Tip: de1917ad63d9e9ef67043c1a1da400fdf3753366. Subject: Revalidate recovery seed ranges after an --episodes override.

No branch-only changes relative to merge-base with cached origin/main.

### claude/phase-d-counterfactual

Tip: afe38c9ca8820638eb96e66fbb46b6f46775d1bb. Subject: Make Phase D --analyze-only read-only for raw rollout data.

No branch-only changes relative to merge-base with cached origin/main.

### claude/phase-e-actuator-id

Tip: 0ceb6cefa5957d7256a0160567ba03d01df5eaa4. Subject: Narrow perturbation type in the delay-schedule test for mypy.

No branch-only changes relative to merge-base with cached origin/main.

### claude/phase-f1-contact-prediction

Tip: a94deb25e390786b8013c4c33fcde6f956aca8c7. Subject: Record the one-shot held-out confirmation: H1-H3 supported, safety gates passed.

No branch-only changes relative to merge-base with cached origin/main.

### claude/phase-g1-supervisory-switching

Tip: ccfcaf9b91412cee7e3a93e5194ef0900f6956ca. Subject: Record the Phase G1 results: A supported (+1.4 on transients), B and C not supported.

configs (1 changed paths): configs/supervision/phase_g1.json.

docs (2 changed paths): docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md.

results (15 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration.

scripts (1 changed paths): scripts/run_g1_evaluation.py.

src (6 changed paths): src/farc/adaptation/estimator.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (2 changed paths): tests/test_supervision.py; tests/test_supervision_audit.py.

### claude/phase-g2-delay-change-detection

Tip: 724f15e948949ff35046f1b24a32f36a893de5ff. Subject: Record the G2 exploratory sham check: C's suspension timing matters (+1.6 over random timing).

configs (3 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/supervision/phase_g1.json.

docs (10 changed paths): docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md.

results (42 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration.

scripts (4 changed paths): scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py.

src (14 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (6 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_supervision.py; tests/test_supervision_audit.py.

### claude/phase-g3-mechanism-isolation

Tip: 613673f6dca0043d70f363c0845d77cdeaa114aa. Subject: Narrow optional pulse durations in G3 schedule tests for mypy.

configs (4 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/supervision/phase_g1.json.

docs (13 changed paths): docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md.

results (55 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism.

scripts (5 changed paths): scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py.

src (17 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (7 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_supervision.py; tests/test_supervision_audit.py.

### claude/phase-g4-heldout-confirmation

Tip: 43b550c0c8bd29a466c6685a5339486a5963239c. Subject: Record G4 held-out results: Candidate C confirmed, episode-specific detection confirmed.

configs (5 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/supervision/phase_g1.json.

docs (16 changed paths): docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md.

results (65 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout.

scripts (6 changed paths): scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py.

src (19 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (8 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_supervision.py; tests/test_supervision_audit.py.

### claude/phase-h-retrained-baseline

Tip: 9fdc68a3ddcf5fd0ffcb9ad49d39cd09e17177c2. Subject: Record that Phase H Stage 3 (held-out) is deferred.

configs (6 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/retrain/phase_h.json; configs/supervision/phase_g1.json.

docs (27 changed paths): docs/DATA.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (99 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/reproduction.

scripts (10 changed paths): scripts/check_phase_h_port.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/verify_reproduction.py.

src (40 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/retrain/__init__.py; src/farc/retrain/checkpoints.json; src/farc/retrain/evaluation.py; src/farc/retrain/phase_h.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (10 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_phase_h.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/phase-i-implementation

Tip: d13e1e535c729c684090b0b8c46a04b054b34f79. Subject: Record Phase I Stage 2: both arms fail the noise gate; descriptive: +12 over R2 but -18 vs C under persistent delay.

configs (7 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/supervision/phase_g1.json.

docs (30 changed paths): docs/DATA.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (127 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/reproduction.

scripts (12 changed paths): scripts/check_phase_h_port.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/verify_reproduction.py.

src (43 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/retrain/__init__.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (11 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/phase-i-strong-baseline-proposal

Tip: cf2b66bee250f3d31c8f42a10b3f06378c62cbcf. Subject: Propose Phase I: a warm-started, information-matched delay-aware SAC baseline (proposal only).

configs (6 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/retrain/phase_h.json; configs/supervision/phase_g1.json.

docs (28 changed paths): docs/DATA.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (99 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/reproduction.

scripts (10 changed paths): scripts/check_phase_h_port.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/verify_reproduction.py.

src (40 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/retrain/__init__.py; src/farc/retrain/checkpoints.json; src/farc/retrain/evaluation.py; src/farc/retrain/phase_h.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (10 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_phase_h.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/phase-j-diagnostic

Tip: 9aa3cc53d1f4f5ef2296aaa7c19572215ccb3fc9. Subject: Phase J diagnostic audit of the Phase I noise-gate failures (analysis only).

configs (7 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/supervision/phase_g1.json.

docs (32 changed paths): docs/DATA.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (134 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j_diagnostics; results/reproduction.

scripts (13 changed paths): scripts/check_phase_h_port.py; scripts/phase_j_diagnostics.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/verify_reproduction.py.

src (43 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/retrain/__init__.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (12 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/phase-j1-ablation

Tip: d5948b9dfd75d401c9d5b14da2bdb30ed4ae9853. Subject: Record Phase J-1 results: J1/J2 not supported; I-A noise failure did not replicate; erratum on duplicate cells.

configs (8 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/supervision/phase_g1.json.

docs (34 changed paths): docs/DATA.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (140 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j_diagnostics; results/reproduction.

scripts (14 changed paths): scripts/check_phase_h_port.py; scripts/phase_j_diagnostics.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/verify_reproduction.py.

src (44 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (13 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/phase-j2-implementation

Tip: b2394d0e0737942682e3f2db6ee3f3a7352573c0. Subject: Record Phase J-2 Stage 2: noise augmentation fails both gates and degrades noise and delay performance.

configs (9 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/retrain/phase_j2.json; configs/supervision/phase_g1.json.

docs (37 changed paths): docs/DATA.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_AMENDMENTS.md; docs/PHASE_J2_PROPOSAL.md; docs/PHASE_J2_RESULTS.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (165 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j2_evaluation; results/phase_j2_training; results/phase_j_diagnostics; results/reproduction.

scripts (16 changed paths): scripts/check_phase_h_port.py; scripts/phase_j_diagnostics.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/run_phase_j2_evaluation.py; scripts/run_phase_j2_training.py; scripts/verify_reproduction.py.

src (47 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/checkpoints_phase_j2.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/evaluation_j2.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/phase_j2.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (14 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_phase_j2.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/phase-j2-proposal

Tip: 4921d8208329d9be7e3908bb4eee3fa2ea7c3baa. Subject: Propose Phase J-2: noise-augmented fine-tuning of I-A and I-C (proposal only).

configs (8 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/supervision/phase_g1.json.

docs (35 changed paths): docs/DATA.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_PROPOSAL.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (140 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j_diagnostics; results/reproduction.

scripts (14 changed paths): scripts/check_phase_h_port.py; scripts/phase_j_diagnostics.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/verify_reproduction.py.

src (44 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (13 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/phase-j3-audit

Tip: c51d592df4559826200e0b6ab327b69d29d2fe65. Subject: Phase J-3: learning-dynamics and failure-mechanism audit (diagnostic only, no training or simulation).

configs (9 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/retrain/phase_j2.json; configs/supervision/phase_g1.json.

docs (39 changed paths): docs/DATA.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_AMENDMENTS.md; docs/PHASE_J2_PROPOSAL.md; docs/PHASE_J2_RESULTS.md; docs/PHASE_J3_LEARNING_DYNAMICS_AUDIT.md; docs/PHASE_J3_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (171 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j2_evaluation; results/phase_j2_training; results/phase_j3_audit; results/phase_j_diagnostics; results/reproduction.

scripts (17 changed paths): scripts/check_phase_h_port.py; scripts/phase_j3_audit.py; scripts/phase_j_diagnostics.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/run_phase_j2_evaluation.py; scripts/run_phase_j2_training.py; scripts/verify_reproduction.py.

src (47 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/checkpoints_phase_j2.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/evaluation_j2.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/phase_j2.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (14 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_phase_j2.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/related-work-novelty

Tip: fa8c677fa8c1486e1e5e603331a1e4be555d3e50. Subject: Add related-work review, novelty audit and research positioning (docs only).

configs (5 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/supervision/phase_g1.json.

docs (24 changed paths): docs/DATA.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md.

results (66 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/reproduction.

scripts (7 changed paths): scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/verify_reproduction.py.

src (19 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (9 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/reproducibility-audit

Tip: d352a279fc295a482832b76b092a878714b4a68f. Subject: Add a non-destructive reproduction verifier and the reproducibility report.

configs (5 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/supervision/phase_g1.json.

docs (21 changed paths): docs/DATA.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_TECHNICAL_REPORT.md.

results (66 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/reproduction.

scripts (7 changed paths): scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/verify_reproduction.py.

src (19 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (9 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/research-consolidation

Tip: 09a4cd979fa880482772849f4210c33a855bb9ba. Subject: Record the artifacts-v1 release in DATA.md and the audit; correct the held-out seed record.

configs (5 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/supervision/phase_g1.json.

docs (20 changed paths): docs/DATA.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_TECHNICAL_REPORT.md.

results (65 changed paths): results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout.

scripts (6 changed paths): scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py.

src (19 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (8 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_supervision.py; tests/test_supervision_audit.py.

### claude/residual-rl-amendment-v1

Tip: 8e8d4edc8df6096f6546b492d3c0462e7c289606. Subject: Residual RL registered campaign results: null for Q1 (N, D pass; M fails; X untested); descriptive report, trajectories, NO-GO recommendation.

configs (11 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/hardware/h0_template.json; configs/residual/residual_rl.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/retrain/phase_j2.json; configs/supervision/phase_g1.json.

docs (54 changed paths): docs/DATA.md; docs/HARDWARE_H0_IMPLEMENTATION.md; docs/HARDWARE_H0_RESULTS.md; docs/HARDWARE_H1_AMENDMENT_OPTIONS.md; docs/HARDWARE_H1_PREREGISTRATION.md; docs/HARDWARE_H1_READINESS.md; docs/HARDWARE_H1_SOFTWARE_READINESS.md; docs/HARDWARE_VALIDATION_PROPOSAL.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_AMENDMENTS.md; docs/PHASE_J2_PROPOSAL.md; docs/PHASE_J2_RESULTS.md; docs/PHASE_J3_LEARNING_DYNAMICS_AUDIT.md; docs/PHASE_J3_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md; docs/RESIDUAL_RL_AMENDMENTS.md; docs/RESIDUAL_RL_CAMPAIGN_LOG.md; docs/RESIDUAL_RL_INFRASTRUCTURE.md; docs/RESIDUAL_RL_PREREGISTRATION.md; docs/RESIDUAL_RL_PROPOSAL.md; docs/RESIDUAL_RL_PROTOCOL_REVIEW.md; docs/RESIDUAL_RL_RESULTS.md; docs/RESIDUAL_RL_TM_TO_IMPLEMENTATION.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (211 changed paths): results/hardware_h0; results/hardware_h1_amendments; results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j2_evaluation; results/phase_j2_training; results/phase_j3_audit; results/phase_j_diagnostics; results/reproduction; results/residual_amendment_r_a2; results/residual_amendment_r_a2.log; results/residual_dev_check; results/residual_protocol_review; results/residual_resume_check; results/residual_rl; results/residual_stage_a; results/residual_zero_equivalence; results/residual_zero_equivalence_r_debugging.

scripts (34 changed paths): scripts/check_phase_h_port.py; scripts/check_residual_zero_equivalence.py; scripts/h1_p1_amendment_check.py; scripts/hardware_h0_benchmark.py; scripts/hardware_h0_replay.py; scripts/phase_j3_audit.py; scripts/phase_j_diagnostics.py; scripts/residual_analysis.py; scripts/residual_benchmark.py; scripts/residual_campaign.sh; scripts/residual_dev_check.py; scripts/residual_dev_report.py; scripts/residual_power_audit.py; scripts/residual_report.py; scripts/residual_resume_check.py; scripts/residual_rollouts.py; scripts/residual_select.py; scripts/residual_tm_effect_check.py; scripts/residual_train.py; scripts/residual_trajectories.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/run_phase_j2_evaluation.py; scripts/run_phase_j2_training.py; scripts/verify_reproduction.py.

src (70 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/hardware/__init__.py; src/farc/hardware/config.py; src/farc/hardware/controller.py; src/farc/hardware/fifo.py; src/farc/hardware/h1_analysis.py; src/farc/hardware/logging.py; src/farc/hardware/observation.py; src/farc/hardware/pipeline.py; src/farc/hardware/replay.py; src/farc/hardware/shadow.py; src/farc/residual/__init__.py; src/farc/residual/analysis.py; src/farc/residual/base_core.py; src/farc/residual/controller.py; src/farc/residual/core.py; src/farc/residual/disturbances.py; src/farc/residual/episodes.py; src/farc/residual/observation.py; src/farc/residual/policy.py; src/farc/residual/proposals.py; src/farc/residual/reward.py; src/farc/residual/training.py; src/farc/residual/training_env.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/checkpoints_phase_j2.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/evaluation_j2.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/phase_j2.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (21 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_hardware_h0.py; tests/test_hardware_h1_software.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_phase_j2.py; tests/test_residual.py; tests/test_residual_disturbances.py; tests/test_residual_protocol.py; tests/test_residual_rollouts.py; tests/test_residual_training.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/residual-rl-candidate-c

Tip: d41517951dcc0347da72474b4615c2214a9975f6. Subject: Draft residual-RL pre-registration (not approved); register unused seed blocks; fix mypy in equivalence script.

configs (11 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/hardware/h0_template.json; configs/residual/residual_rl.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/retrain/phase_j2.json; configs/supervision/phase_g1.json.

docs (48 changed paths): docs/DATA.md; docs/HARDWARE_H0_IMPLEMENTATION.md; docs/HARDWARE_H0_RESULTS.md; docs/HARDWARE_H1_AMENDMENT_OPTIONS.md; docs/HARDWARE_H1_PREREGISTRATION.md; docs/HARDWARE_H1_READINESS.md; docs/HARDWARE_H1_SOFTWARE_READINESS.md; docs/HARDWARE_VALIDATION_PROPOSAL.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_AMENDMENTS.md; docs/PHASE_J2_PROPOSAL.md; docs/PHASE_J2_RESULTS.md; docs/PHASE_J3_LEARNING_DYNAMICS_AUDIT.md; docs/PHASE_J3_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md; docs/RESIDUAL_RL_PREREGISTRATION.md; docs/RESIDUAL_RL_PROPOSAL.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (176 changed paths): results/hardware_h0; results/hardware_h1_amendments; results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j2_evaluation; results/phase_j2_training; results/phase_j3_audit; results/phase_j_diagnostics; results/reproduction; results/residual_zero_equivalence.

scripts (21 changed paths): scripts/check_phase_h_port.py; scripts/check_residual_zero_equivalence.py; scripts/h1_p1_amendment_check.py; scripts/hardware_h0_benchmark.py; scripts/hardware_h0_replay.py; scripts/phase_j3_audit.py; scripts/phase_j_diagnostics.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/run_phase_j2_evaluation.py; scripts/run_phase_j2_training.py; scripts/verify_reproduction.py.

src (63 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/hardware/__init__.py; src/farc/hardware/config.py; src/farc/hardware/controller.py; src/farc/hardware/fifo.py; src/farc/hardware/h1_analysis.py; src/farc/hardware/logging.py; src/farc/hardware/observation.py; src/farc/hardware/pipeline.py; src/farc/hardware/replay.py; src/farc/hardware/shadow.py; src/farc/residual/__init__.py; src/farc/residual/controller.py; src/farc/residual/core.py; src/farc/residual/observation.py; src/farc/residual/policy.py; src/farc/residual/reward.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/checkpoints_phase_j2.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/evaluation_j2.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/phase_j2.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (17 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_hardware_h0.py; tests/test_hardware_h1_software.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_phase_j2.py; tests/test_residual.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/residual-rl-candidate-c-d01566

Tip: e537d9a13696cdaca8a83ea2e189ed02dce6f9bc. Subject: Merge pull request #7 from m-alan08/claude/phase-f1-contact-prediction.

No branch-only changes relative to merge-base with cached origin/main.

### claude/residual-rl-eval-harness

Tip: abe98f707d882ba64749e79787c4fe3651907cf0. Subject: Wire T-M/T-O into ResidualEnv; add SAC runner, selection and pre-written analysis (no training, plan unapproved).

configs (11 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/hardware/h0_template.json; configs/residual/residual_rl.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/retrain/phase_j2.json; configs/supervision/phase_g1.json.

docs (50 changed paths): docs/DATA.md; docs/HARDWARE_H0_IMPLEMENTATION.md; docs/HARDWARE_H0_RESULTS.md; docs/HARDWARE_H1_AMENDMENT_OPTIONS.md; docs/HARDWARE_H1_PREREGISTRATION.md; docs/HARDWARE_H1_READINESS.md; docs/HARDWARE_H1_SOFTWARE_READINESS.md; docs/HARDWARE_VALIDATION_PROPOSAL.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_AMENDMENTS.md; docs/PHASE_J2_PROPOSAL.md; docs/PHASE_J2_RESULTS.md; docs/PHASE_J3_LEARNING_DYNAMICS_AUDIT.md; docs/PHASE_J3_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md; docs/RESIDUAL_RL_INFRASTRUCTURE.md; docs/RESIDUAL_RL_PREREGISTRATION.md; docs/RESIDUAL_RL_PROPOSAL.md; docs/RESIDUAL_RL_TM_TO_IMPLEMENTATION.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (176 changed paths): results/hardware_h0; results/hardware_h1_amendments; results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j2_evaluation; results/phase_j2_training; results/phase_j3_audit; results/phase_j_diagnostics; results/reproduction; results/residual_zero_equivalence.

scripts (24 changed paths): scripts/check_phase_h_port.py; scripts/check_residual_zero_equivalence.py; scripts/h1_p1_amendment_check.py; scripts/hardware_h0_benchmark.py; scripts/hardware_h0_replay.py; scripts/phase_j3_audit.py; scripts/phase_j_diagnostics.py; scripts/residual_analysis.py; scripts/residual_select.py; scripts/residual_train.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/run_phase_j2_evaluation.py; scripts/run_phase_j2_training.py; scripts/verify_reproduction.py.

src (67 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/hardware/__init__.py; src/farc/hardware/config.py; src/farc/hardware/controller.py; src/farc/hardware/fifo.py; src/farc/hardware/h1_analysis.py; src/farc/hardware/logging.py; src/farc/hardware/observation.py; src/farc/hardware/pipeline.py; src/farc/hardware/replay.py; src/farc/hardware/shadow.py; src/farc/residual/__init__.py; src/farc/residual/analysis.py; src/farc/residual/controller.py; src/farc/residual/core.py; src/farc/residual/disturbances.py; src/farc/residual/observation.py; src/farc/residual/policy.py; src/farc/residual/reward.py; src/farc/residual/training.py; src/farc/residual/training_env.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/checkpoints_phase_j2.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/evaluation_j2.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/phase_j2.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (19 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_hardware_h0.py; tests/test_hardware_h1_software.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_phase_j2.py; tests/test_residual.py; tests/test_residual_disturbances.py; tests/test_residual_training.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/residual-rl-protocol-corrections

Tip: 1813f74de5cd7c94081cea6d0b11e763b79e41f8. Subject: Pre-training protocol review: fix SAC time-limit bootstrap and final-step reset, add B2 core, episode generation, seed-block proposals and statistical audit (no training, plan unapproved).

configs (11 changed paths): configs/delaychange/g2_stage1.json; configs/delaychange/g2_stage3.json; configs/delaychange/g3_mechanism.json; configs/delaychange/g4_heldout.json; configs/hardware/h0_template.json; configs/residual/residual_rl.json; configs/retrain/phase_h.json; configs/retrain/phase_i.json; configs/retrain/phase_j1.json; configs/retrain/phase_j2.json; configs/supervision/phase_g1.json.

docs (51 changed paths): docs/DATA.md; docs/HARDWARE_H0_IMPLEMENTATION.md; docs/HARDWARE_H0_RESULTS.md; docs/HARDWARE_H1_AMENDMENT_OPTIONS.md; docs/HARDWARE_H1_PREREGISTRATION.md; docs/HARDWARE_H1_READINESS.md; docs/HARDWARE_H1_SOFTWARE_READINESS.md; docs/HARDWARE_VALIDATION_PROPOSAL.md; docs/NOVELTY_AUDIT.md; docs/PAPER_READINESS.md; docs/PHASE_G1_PROPOSAL.md; docs/PHASE_G1_RESULTS.md; docs/PHASE_G2_CALIBRATION.md; docs/PHASE_G2_PROPOSAL.md; docs/PHASE_G2_RESULTS.md; docs/PHASE_G2_SHAM_CHECK.md; docs/PHASE_G2_SHAM_CHECK_RESULTS.md; docs/PHASE_G2_STAGE1_AMENDMENTS.md; docs/PHASE_G2_STAGE1_RESULTS.md; docs/PHASE_G2_STAGE3_DEFINITIONS.md; docs/PHASE_G3_AMENDMENTS.md; docs/PHASE_G3_PROPOSAL.md; docs/PHASE_G3_RESULTS.md; docs/PHASE_G4_AMENDMENTS.md; docs/PHASE_G4_HELDOUT_PROPOSAL.md; docs/PHASE_G4_RESULTS.md; docs/PHASE_H_AMENDMENTS.md; docs/PHASE_H_RESULTS.md; docs/PHASE_H_RETRAINED_BASELINE_PROPOSAL.md; docs/PHASE_I_AMENDMENTS.md; docs/PHASE_I_RESULTS.md; docs/PHASE_I_STRONG_BASELINE_PROPOSAL.md; docs/PHASE_J1_PROTOCOL.md; docs/PHASE_J1_RESULTS.md; docs/PHASE_J2_AMENDMENTS.md; docs/PHASE_J2_PROPOSAL.md; docs/PHASE_J2_RESULTS.md; docs/PHASE_J3_LEARNING_DYNAMICS_AUDIT.md; docs/PHASE_J3_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/PHASE_J_DIAGNOSTIC_REPORT.md; docs/PHASE_J_NEXT_EXPERIMENT_RECOMMENDATION.md; docs/RELATED_WORK.md; docs/REPRODUCIBILITY_REPORT.md; docs/RESEARCH_AUDIT.md; docs/RESEARCH_POSITIONING.md; docs/RESEARCH_TECHNICAL_REPORT.md; docs/RESIDUAL_RL_INFRASTRUCTURE.md; docs/RESIDUAL_RL_PREREGISTRATION.md; docs/RESIDUAL_RL_PROPOSAL.md; docs/RESIDUAL_RL_PROTOCOL_REVIEW.md; docs/RESIDUAL_RL_TM_TO_IMPLEMENTATION.md.

pyproject.toml (1 changed paths): pyproject.toml.

results (179 changed paths): results/hardware_h0; results/hardware_h1_amendments; results/phase_g1_supervision; results/phase_g1_supervision_calibration; results/phase_g2_sham_check; results/phase_g2_stage1; results/phase_g2_stage3; results/phase_g2_stage3_calibration; results/phase_g3_mechanism; results/phase_g4_heldout; results/phase_h_evaluation; results/phase_h_stage0; results/phase_h_training; results/phase_i_evaluation; results/phase_i_stage0; results/phase_i_training; results/phase_j1_ablation; results/phase_j2_evaluation; results/phase_j2_training; results/phase_j3_audit; results/phase_j_diagnostics; results/reproduction; results/residual_protocol_review; results/residual_zero_equivalence.

scripts (26 changed paths): scripts/check_phase_h_port.py; scripts/check_residual_zero_equivalence.py; scripts/h1_p1_amendment_check.py; scripts/hardware_h0_benchmark.py; scripts/hardware_h0_replay.py; scripts/phase_j3_audit.py; scripts/phase_j_diagnostics.py; scripts/residual_analysis.py; scripts/residual_power_audit.py; scripts/residual_select.py; scripts/residual_tm_effect_check.py; scripts/residual_train.py; scripts/run_g1_evaluation.py; scripts/run_g2_sham_check.py; scripts/run_g2_stage1.py; scripts/run_g2_stage3.py; scripts/run_g3_mechanism.py; scripts/run_g4_heldout.py; scripts/run_phase_h_evaluation.py; scripts/run_phase_h_training.py; scripts/run_phase_i_evaluation.py; scripts/run_phase_i_training.py; scripts/run_phase_j1_ablation.py; scripts/run_phase_j2_evaluation.py; scripts/run_phase_j2_training.py; scripts/verify_reproduction.py.

src (70 changed paths): src/farc/adaptation/estimator.py; src/farc/delaychange/__init__.py; src/farc/delaychange/candidates.py; src/farc/delaychange/episodes.py; src/farc/delaychange/heldout.py; src/farc/delaychange/heldout_analysis.py; src/farc/delaychange/mechanism.py; src/farc/delaychange/mechanism_analysis.py; src/farc/delaychange/random_schedules.py; src/farc/delaychange/schedule.py; src/farc/delaychange/sham_check.py; src/farc/delaychange/stage1.py; src/farc/delaychange/stage3.py; src/farc/delaychange/stage3_analysis.py; src/farc/hardware/__init__.py; src/farc/hardware/config.py; src/farc/hardware/controller.py; src/farc/hardware/fifo.py; src/farc/hardware/h1_analysis.py; src/farc/hardware/logging.py; src/farc/hardware/observation.py; src/farc/hardware/pipeline.py; src/farc/hardware/replay.py; src/farc/hardware/shadow.py; src/farc/residual/__init__.py; src/farc/residual/analysis.py; src/farc/residual/base_core.py; src/farc/residual/controller.py; src/farc/residual/core.py; src/farc/residual/disturbances.py; src/farc/residual/episodes.py; src/farc/residual/observation.py; src/farc/residual/policy.py; src/farc/residual/proposals.py; src/farc/residual/reward.py; src/farc/residual/training.py; src/farc/residual/training_env.py; src/farc/retrain/__init__.py; src/farc/retrain/ablation_j1.py; src/farc/retrain/checkpoints.json; src/farc/retrain/checkpoints_phase_i.json; src/farc/retrain/checkpoints_phase_j2.json; src/farc/retrain/evaluation.py; src/farc/retrain/evaluation_i.py; src/farc/retrain/evaluation_j2.py; src/farc/retrain/phase_h.py; src/farc/retrain/phase_i.py; src/farc/retrain/phase_j2.py; src/farc/retrain/qrl/__init__.py; src/farc/retrain/qrl/algos/__init__.py; src/farc/retrain/qrl/algos/networks.py; src/farc/retrain/qrl/algos/replay.py; src/farc/retrain/qrl/algos/sac.py; src/farc/retrain/qrl/checkpoint.py; src/farc/retrain/qrl/config.py; src/farc/retrain/qrl/envs/__init__.py; src/farc/retrain/qrl/envs/factory.py; src/farc/retrain/qrl/envs/normalizer.py; src/farc/retrain/qrl/eval/__init__.py; src/farc/retrain/qrl/eval/evaluate.py; src/farc/retrain/qrl/eval/stats.py; src/farc/retrain/qrl/training.py; src/farc/retrain/qrl/utils/__init__.py; src/farc/retrain/qrl/utils/run_info.py; src/farc/retrain/qrl/utils/seeding.py; src/farc/supervision/__init__.py; src/farc/supervision/episodes.py; src/farc/supervision/evaluation.py; src/farc/supervision/seeds.py; src/farc/supervision/supervisors.py.

tests (20 changed paths): tests/test_g2_seeds.py; tests/test_g2_sham_check.py; tests/test_g2_stage1.py; tests/test_g2_stage3.py; tests/test_g3_mechanism.py; tests/test_g4_heldout.py; tests/test_hardware_h0.py; tests/test_hardware_h1_software.py; tests/test_phase_h.py; tests/test_phase_i.py; tests/test_phase_j.py; tests/test_phase_j1.py; tests/test_phase_j2.py; tests/test_residual.py; tests/test_residual_disturbances.py; tests/test_residual_protocol.py; tests/test_residual_training.py; tests/test_supervision.py; tests/test_supervision_audit.py; tests/test_verify_reproduction.py.

### claude/residual-rl-robot-control-f80b7e

Tip: e537d9a13696cdaca8a83ea2e189ed02dce6f9bc. Subject: Merge pull request #7 from m-alan08/claude/phase-f1-contact-prediction.

No branch-only changes relative to merge-base with cached origin/main.

### claude/robotics-thread-visuals-885740

Tip: e537d9a13696cdaca8a83ea2e189ed02dce6f9bc. Subject: Merge pull request #7 from m-alan08/claude/phase-f1-contact-prediction.

No branch-only changes relative to merge-base with cached origin/main.

### m-alan08-patch-1

Tip: 6848c8ecea786e11667a62e5ea53ca6cbb896952. Subject: Fix Ruff import sorting and formatting in train_failure_predictor.py.

No branch-only changes relative to merge-base with cached origin/main.

### main

Tip: a67b396cc121a4b5fb21e99408cf4d9402879620. Subject: Merge pull request #1 from m-alan08/m-alan08-patch-1.

No branch-only changes relative to merge-base with cached origin/main.

### Cached remote branch refs

- origin/claude/codex-followups: dd98c760b6558e575376498cb7ea812d7c7b1920
- origin/claude/fetchpush-dataset-infrastructure: e3a0def124b2657d56c0a8993da0d913dedc76da
- origin/claude/hardware-h0: d3c0ca45d5c5a8a8837d9aa087179df8d6e73daf
- origin/claude/hardware-h1-prereg: c7313c51745eb903b16cb36affcf248c339d5210
- origin/claude/hardware-h1-software: 238f255000312d9bd1610c80df491ca45f5a10f7
- origin/claude/hardware-validation-proposal: db753043ca140e06bc692f94e0e358451e8e12ef
- origin/claude/phase-b-evaluation: 7c31a0499030fe24678fcc1f5009ed97b0acffb0
- origin/claude/phase-c-recovery: de1917ad63d9e9ef67043c1a1da400fdf3753366
- origin/claude/phase-d-counterfactual: afe38c9ca8820638eb96e66fbb46b6f46775d1bb
- origin/claude/phase-e-actuator-id: 0ceb6cefa5957d7256a0160567ba03d01df5eaa4
- origin/claude/phase-f1-contact-prediction: a94deb25e390786b8013c4c33fcde6f956aca8c7
- origin/claude/phase-g1-supervisory-switching: ccfcaf9b91412cee7e3a93e5194ef0900f6956ca
- origin/claude/phase-g2-delay-change-detection: 724f15e948949ff35046f1b24a32f36a893de5ff
- origin/claude/phase-g3-mechanism-isolation: 613673f6dca0043d70f363c0845d77cdeaa114aa
- origin/claude/phase-g4-heldout-confirmation: 43b550c0c8bd29a466c6685a5339486a5963239c
- origin/claude/phase-h-retrained-baseline: 9fdc68a3ddcf5fd0ffcb9ad49d39cd09e17177c2
- origin/claude/phase-i-implementation: d13e1e535c729c684090b0b8c46a04b054b34f79
- origin/claude/phase-i-strong-baseline-proposal: cf2b66bee250f3d31c8f42a10b3f06378c62cbcf
- origin/claude/phase-j-diagnostic: 9aa3cc53d1f4f5ef2296aaa7c19572215ccb3fc9
- origin/claude/phase-j1-ablation: d5948b9dfd75d401c9d5b14da2bdb30ed4ae9853
- origin/claude/phase-j2-implementation: b2394d0e0737942682e3f2db6ee3f3a7352573c0
- origin/claude/phase-j2-proposal: 4921d8208329d9be7e3908bb4eee3fa2ea7c3baa
- origin/claude/phase-j3-audit: c51d592df4559826200e0b6ab327b69d29d2fe65
- origin/claude/related-work-novelty: fa8c677fa8c1486e1e5e603331a1e4be555d3e50
- origin/claude/reproducibility-audit: d352a279fc295a482832b76b092a878714b4a68f
- origin/claude/research-consolidation: 09a4cd979fa880482772849f4210c33a855bb9ba
- origin/claude/residual-rl-amendment-v1: 8e8d4edc8df6096f6546b492d3c0462e7c289606
- origin/claude/residual-rl-candidate-c: d41517951dcc0347da72474b4615c2214a9975f6
- origin/claude/residual-rl-eval-harness: abe98f707d882ba64749e79787c4fe3651907cf0
- origin/claude/residual-rl-protocol-corrections: 1813f74de5cd7c94081cea6d0b11e763b79e41f8
- origin/m-alan08-patch-1: 6848c8ecea786e11667a62e5ea53ca6cbb896952
- origin/main: e537d9a13696cdaca8a83ea2e189ed02dce6f9bc

## Appendix B — selected canonical configuration contents

### configs/contact/heldout_confirmation.json

SHA-256: 424e9f2478bbb5e1771169bab4f53fb59601c7f40c702ff9cb6c6a6d6329ff70

```json
{
  "description": "One-shot held-out confirmation of Phases E and F1 (docs/HELDOUT_CONFIRMATION_PLAN.md, approved 2026-11-16). Development estimates: H1 from the F1 evaluation (phase_e - base, pooled C1-C7), H2 from the F1 evaluation, H3 from the F1 exploratory follow-up.",
  "name": "heldout_confirmation_e_f1",
  "plan": "docs/HELDOUT_CONFIRMATION_PLAN.md",
  "plan_sha256": "44f38eba651fd17707ef483eb8d84d1a6364c38dda5cc6f6ee8f921c5d089de7",
  "heldout_approved": "2026-11-16 by the user in the Claude Code session (approved plan commit f35ad5e)",
  "h1_min_effect": 0.05,
  "development_estimates": {
    "H1": 0.4371,
    "H2": 0.1043,
    "H3": 0.08
  },
  "model": "$FARC_DATA_DIR/models/contact_predictor/model.pt",
  "model_sha256": "8a960329371c7b31d81ae2e2dc16998fde75d4b4feeeb59b624900127befe363",
  "conditions_from": "configs/disturbances/phase1_extended.json",
  "conditions": [
    {
      "name": "C0_undisturbed",
      "from": "undisturbed"
    },
    {
      "name": "C1_delay1",
      "from": "action_delay_sev1_on0_durinf"
    },
    {
      "name": "C2_delay2",
      "disturbances": [
        {
          "type": "action_delay",
          "severity": 2
        }
      ]
    },
    {
      "name": "C3_delay3",
      "from": "action_delay_sev3_on0_durinf"
    },
    {
      "name": "C4_delay4",
      "disturbances": [
        {
          "type": "action_delay",
          "severity": 4
        }
      ]
    },
    {
      "name": "C5_delay3_onset15",
      "disturbances": [
        {
          "type": "action_delay",
          "severity": 3,
          "onset": 15
        }
      ]
    },
    {
      "name": "C6_delay3_posnoise0.005",
      "disturbances": [
        {
          "type": "action_delay",
          "severity": 3
        },
        {
          "type": "observation_noise",
          "severity": 0.005,
          "mask": "positions"
        }
      ]
    },
    {
      "name": "C7_delay3_scale0.5",
      "disturbances": [
        {
          "type": "action_delay",
          "severity": 3
        },
        {
          "type": "action_scale",
          "severity": 0.5
        }
      ]
    },
    {
      "name": "C8_posnoise0.01",
      "from": "observation_noise_positions_sev0.01_on0_durinf"
    }
  ],
  "delay_conditions": [
    "C1_delay1",
    "C2_delay2",
    "C3_delay3",
    "C4_delay4",
    "C5_delay3_onset15",
    "C6_delay3_posnoise0.005",
    "C7_delay3_scale0.5"
  ],
  "harm_conditions": [
    "C0_undisturbed",
    "C8_posnoise0.01"
  ],
  "checkpoints": [
    "$FARC_DATA_DIR/checkpoints/fetch_push_fp32_seed0/checkpoint.pt",
    "$FARC_DATA_DIR/checkpoints/fetch_push_fp32_seed1/checkpoint.pt",
    "$FARC_DATA_DIR/checkpoints/fetch_push_fp32_seed2/checkpoint.pt"
  ],
  "debug_seed_offset": 3655000,
  "debug_episodes": 10,
  "evaluation_seed_offset": 4000000,
  "evaluation_episodes": 300,
  "perturbation_seed": 20261601,
  "estimator": {
    "nominal_gain": 0.62,
    "window": 10,
    "max_lag": 4,
    "min_transitions": 4,
    "min_excitation": 0.000225,
    "min_r2": 0.8,
    "min_margin": 2.0
  },
  "noninferiority_margin": 0.03,
  "harm_ci_floor": -0.02,
  "harm_max_fraction": 0.02,
  "bootstrap_resamples": 10000,
  "bootstrap_seed": 20261601,
  "output": "$FARC_DATA_DIR/experiments/heldout_confirmation_e_f1"
}
```

### configs/delaychange/g4_heldout.json

SHA-256: b64a4b4178009fcfb584cdbb7f5d978089004e8db99503bc5af869c053acfc08

```json
{
  "description": "Phase G4 held-out confirmation of Candidate C (docs/PHASE_G4_HELDOUT_PROPOSAL.md, approved as written 2026-11-16). C's constants are the G2 calibration's.",
  "name": "phase_g4_heldout",
  "plan": "docs/PHASE_G4_HELDOUT_PROPOSAL.md",
  "plan_sha256": "2382ea3802f30ac00135c1708f8bb977cd721a2892672d75964aecbecfc85a68",
  "model": "$FARC_DATA_DIR/models/contact_predictor/model.pt",
  "model_sha256": "8a960329371c7b31d81ae2e2dc16998fde75d4b4feeeb59b624900127befe363",
  "checkpoints": [
    "$FARC_DATA_DIR/checkpoints/fetch_push_fp32_seed0/checkpoint.pt",
    "$FARC_DATA_DIR/checkpoints/fetch_push_fp32_seed1/checkpoint.pt",
    "$FARC_DATA_DIR/checkpoints/fetch_push_fp32_seed2/checkpoint.pt"
  ],
  "debug_seed_offset": 3690000,
  "debug_episodes": 10,
  "confirmation_seed_offset": 4000300,
  "confirmation_episodes": 300,
  "perturbation_seed": 20261800,
  "estimator": {
    "nominal_gain": 0.62,
    "window": 10,
    "max_lag": 4,
    "min_transitions": 4,
    "min_excitation": 0.000225,
    "min_r2": 0.8,
    "min_margin": 2.0
  },
  "constants": {
    "C_threshold": 12.0,
    "C_sigma0_mm": 4.0,
    "C_variant": "gauss"
  },
  "alpha_one_sided": 0.025,
  "practical_threshold": 0.02,
  "specificity_minimum": 0.01,
  "persistent_noninferiority": 0.01,
  "sac_noninferiority": 0.02,
  "robustness_noninferiority": 0.02,
  "family_harm_floor": -0.02,
  "harm_ci_floor": -0.02,
  "harm_max_fraction": 0.02,
  "bootstrap_resamples": 10000,
  "bootstrap_seed": 20261800,
  "output": "$FARC_DATA_DIR/experiments/phase_g4_heldout"
}
```

### configs/contact/phase_f1_dynamics.json

SHA-256: e413fd9381d1f9bced5e7ccf152cf114579a3b5b7d47c3bcb1d94afe630aef29

```json
{
  "description": "Phase F1 dynamics-model data and model selection (docs/PHASE_F1_PREREGISTRATION.md). Training seeds 3,650,000-199; model-selection seeds 3,651,000-049. Selection uses prediction error only.",
  "name": "phase_f1_dynamics",
  "conditions_from": "configs/disturbances/phase1_extended.json",
  "conditions": [
    {"name": "undisturbed", "from": "undisturbed"},
    {"name": "delay1", "from": "action_delay_sev1_on0_durinf"},
    {"name": "delay2", "disturbances": [{"type": "action_delay", "severity": 2}]},
    {"name": "delay3", "from": "action_delay_sev3_on0_durinf"},
    {"name": "delay4", "disturbances": [{"type": "action_delay", "severity": 4}]},
    {"name": "scale0.5", "from": "action_scale_sev0.5_on0_durinf"}
  ],
  "checkpoints": [
    "$FARC_DATA_DIR/checkpoints/fetch_push_fp32_seed0/checkpoint.pt",
    "$FARC_DATA_DIR/checkpoints/fetch_push_fp32_seed1/checkpoint.pt",
    "$FARC_DATA_DIR/checkpoints/fetch_push_fp32_seed2/checkpoint.pt"
  ],
  "training_seed_offset": 3650000,
  "training_episodes": 200,
  "selection_seed_offset": 3651000,
  "selection_episodes": 50,
  "perturbation_seed": 20261501,
  "estimator": {"nominal_gain": 0.62, "window": 10, "max_lag": 4, "min_transitions": 4,
                "min_excitation": 0.000225, "min_r2": 0.8, "min_margin": 2.0},
  "widths": [64, 256],
  "weight_decays": [0.0, 0.0001],
  "epochs": 60,
  "train_seed": 0,
  "horizons": [1, 2, 3, 4],
  "contact_weight": 2.0,
  "data_output": "$FARC_DATA_DIR/experiments/phase_f1_dynamics_data",
  "model_output": "$FARC_DATA_DIR/models/contact_predictor"
}
```

## Appendix C — point-estimate checks and raw integrity checks

Direct calculations from local raw episodes; no training, simulation sweep or bootstrap.

```json
{
  "heldout_confirmation_e_f1": [
    {
      "test": "H1",
      "pairs": 6300,
      "effect_points": 44.920634920634924,
      "rescued": 3007,
      "harmed": 177
    },
    {
      "test": "H2",
      "pairs": 6300,
      "effect_points": 9.333333333333334,
      "rescued": 810,
      "harmed": 222
    },
    {
      "test": "H3",
      "pairs": 6300,
      "effect_points": 8.682539682539682,
      "rescued": 763,
      "harmed": 216
    }
  ],
  "phase_g4_heldout": [
    {
      "test": "P1",
      "pairs": 3600,
      "effect_points": 3.4722222222222223,
      "rescued": 270,
      "harmed": 145
    },
    {
      "test": "P2",
      "pairs": 7200,
      "effect_points": 0.513888888888889,
      "rescued": 113,
      "harmed": 76
    },
    {
      "test": "P3",
      "pairs": 3600,
      "effect_points": 3.166666666666667,
      "rescued": 258,
      "harmed": 144
    },
    {
      "test": "S1",
      "pairs": 3600,
      "effect_points": -2.2222222222222223,
      "rescued": 101,
      "harmed": 181
    },
    {
      "test": "S3",
      "pairs": 7200,
      "effect_points": 45.04166666666667,
      "rescued": 3283,
      "harmed": 40
    }
  ]
}
```

```json
[
  {
    "phase": "heldout_confirmation_e_f1",
    "matched": 3,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "steps.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_e2_delay",
    "matched": 3,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "steps.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_e_pilot",
    "matched": 3,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "steps.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_f1_eval",
    "matched": 3,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "steps.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_f1_exploratory_ablations",
    "matched": 2,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_g1_supervision",
    "matched": 3,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "steps.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_g2_sham_check",
    "matched": 3,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "steps.csv.gz",
      "metadata.json"
    ],
    "note": "Raw path is experiments/phase_g2_stage3_sham_check, not results directory basename"
  },
  {
    "phase": "phase_g2_stage1",
    "matched": 4,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "steps.csv.gz",
      "branches.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_g2_stage3",
    "matched": 3,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "steps.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_g3_mechanism",
    "matched": 3,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "steps.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_g4_heldout",
    "matched": 3,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "steps.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_h_evaluation",
    "matched": 3,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "steps.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_i_evaluation",
    "matched": 2,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_j1_ablation",
    "matched": 2,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "metadata.json"
    ]
  },
  {
    "phase": "phase_j2_evaluation",
    "matched": 2,
    "issues": [],
    "raw_keys": [
      "episodes.csv.gz",
      "metadata.json"
    ]
  }
]
```
