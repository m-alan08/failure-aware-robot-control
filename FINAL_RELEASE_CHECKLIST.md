# Final release-readiness checklist

Review date: 2026-12-05. Branch: codex/portfolio-v1. Base: d352a279fc295a482832b76b092a878714b4a68f. **Ready for owner review and authorized independent verification; public publication remains blocked.** No commit, push, PR, merge, tag, workflow dispatch, upload or release publication was performed. No features, models, thresholds or scientific experiments were added/changed during this review.

## Final publication task update

- Clean local verification completed from the existing handoff's exact source snapshot with a new virtual environment, initially empty dependency cache and fresh runtime data directory. The first sandboxed network attempt failed DNS; the authorized network retry installed all locked dependencies. No original virtual environment or research data directory was used by the test run. The Python interpreter and physical Mac are shared, so this is **not independent-machine verification**.
- Actual new results: **35 essential tests passed, zero skips** (29.67 s), both matched demos rendered and decoded, **360 evaluated episodes plus 360 reference episodes** completed with exact parity. Exact host, dependencies and commands are recorded in artifacts/final-verification/clean-summary.json and run_clean.sh.
- Existing upstream SAC training at the exact recorded fdb6266 commit and F1's trainer indicate from-scratch model training on project simulator-generated state/action data; no third-party pretrained weights were identified. Owner redistribution authorization remains ungranted; proposed exact wording is in release/OWNER_AUTHORIZATION_REQUEST.md.
- Actual asset-specific notice found: Fetch's upstream description package declares CC BY-NC-ND 4.0. It is not enough to apply the repository MIT label to robot footage. Public footage clearance is unresolved, separately from owner model rights. Preserve local footage but omit it from the initial source-only publication candidate.
- The preferred proposed tag is now **v1.0.0**, which was absent in live GitHub refs. main remains e537d9a and the remote portfolio branch does not yet exist.
- The PR workflow now triggers artifact-backed tests directly, using hash-pinned historical checkpoint/model archives if no runtime URL is provided. It does not require a new public weight upload or a workflow_dispatch bootstrap. It uploads only numerical/JUnit evidence, not weights/footage. Git/PR/CI execution is now approved; actual remote execution is the next step.
- Use **release/COMMIT_ALLOWLIST_CODE_ONLY.txt** for the proposed initial commit, not the older full-review list. It omits new model/media binaries, embedded video, new binary figures and the earlier portfolio/resume-copy document. See release/CODE_ONLY_PUBLICATION.md for the current approval-only commands.
- No new Git staging, commit, push, PR, merge, tag or release action has occurred. The user explicitly requires approval before staging/commit/push and a later approval before merging.

## 1. Provenance and redistribution

- [x] All nine runtime tar members inventoried, sizes/full SHA-256 checked; exactly three upstream SAC+HER checkpoints, F1 predictor, three configs, LICENSE and manifest.
- [x] Upstream MIT source license checked locally and live at the recorded fdb6266 commit. Source LICENSE and trained-weight redistribution authority explicitly distinguished.
- [x] Push training seed/provenance and the fdb6266/95e9611 config discrepancy retained. F1 training/selection lineage and hash recorded.
- [x] Checkpoint serialization strings inspected without executing pickle; no developer-home paths or token/secret-like strings found by the bounded scan.
- [x] Earlier optimizer exclusion claim corrected: checkpoint bytes include critic/target/temperature/optimizer state, saved normalizers and metadata. No weights were stripped or rewritten.
- [x] Owner confirmed authority and approved MIT redistribution of all four exact model files, including saved state, and original numerical figures. The attributable grant is recorded in release/notes/MODEL_WEIGHTS_LICENSE.md; no third-party footage rights are inferred.
- [ ] **MANUAL:** confirm simulator-rendered media/Fetch-asset attribution chain before publishing footage. Runtime tar contains no simulator meshes/XML; Farama MIT notice is identified, but this review did not certify every mesh's independent origin.

Evidence: release/PROVENANCE_AND_RIGHTS.md; release/verification/evidence/bundle-content-review.json; configs/portfolio/runtime_manifest.json. Live GitHub now reports a public repo and a non-draft 30-asset artifacts-v1 release; the prior private-access description is historical. No anonymous binary-download test or new weight license was inferred from visibility.

## 2. Packaging

- [x] Local deterministic packaging procedure and exact asset inventory prepared: release/PACKAGING_PLAN.md, release/prepare_review.py and release/release-assets.json.
- [x] Runtime tar and original media/plots preserved byte-for-byte; new attachment checksums and independent-verification archive prepared under artifacts/release-candidate.
- [x] Sanitized public audit/release-report derivatives and curated compact verification evidence prepared under release/public and release/verification/evidence. Original local reports/logs are preserved and excluded from the commit allowlist.
- [x] Runtime models, installed data, frame arrays, raw traces and research campaign outputs excluded from source staging. Models/MP4s go in explicitly approved release attachments; HTML includes media for offline viewing, so its media publication also needs permission.
- [ ] **MANUAL:** approve final tag name portfolio-v1.0.0, asset list and owner weight-license sidecar. Do not overwrite artifacts-v1.
- [ ] **BLOCKER:** rebuild the snapshot package from the actual approved commit, recheck checksums, and review any rights sidecar before tag/draft upload. Current package honestly records an uncommitted source snapshot; no future commit SHA is fabricated.

## 3. Independent-machine handoff

- [x] Self-contained project/model-input package prepared: portfolio-v1-independent-verification.tar.gz, internal per-file manifest, exact verify.sh and INDEPENDENT_VERIFICATION.md. Locked Python dependencies still require network/cache and system GL support.
- [x] Commands cover fresh install, runtime hash checks, actual demo/render, bounded evaluation, all essential tests and a separately reported full suite. No full G4 sweep or new held-out simulation is invoked.
- [ ] **BLOCKER:** a human on a different machine runs it and returns OS/CPU/source revision, dependencies/backend, JUnit, pairing/parity outputs, media and failures/skips. Local archive/hash validation is not independent reproduction.
- [ ] **MANUAL:** review cross-platform episode differences rather than tuning, silently discarding them or claiming bitwise portability. Optional raw research-data tests may skip; the 35 essential portfolio tests may not.

## 4. CI and test gates

- [x] Existing ordinary CI reviewed: it can skip unavailable historical data and is not release certification.
- [x] Artifact-backed manual workflow hardened: frozen install commands; exact outer-tar hash check before install; EGL library setup; essential JUnit gate requires exactly 35 tests, all 24 parity cases, video coverage, and zero skipped/failed/error; evidence uploaded even after failure.
- [x] JUnit gate unit tests cover success, skipped/error/failure and a missing testcase. This is packaging verification, not new controller behavior.
- [ ] **BLOCKER:** run the workflow remotely with an authorized bundle URL and review evidence. It was not dispatched by this review; Linux driver availability remains unverified.
- [ ] **MANUAL:** the new workflow_dispatch file may need an owner-approved default-branch bootstrap before --ref dispatch; do not promise otherwise. Live main currently has no branch protection; owner decides how to enforce release checks. No repository setting was changed.

Verification evidence from implementation: 414 passed in 46.68 s, zero skips; Ruff/format/mypy passed; 360 engineering rollouts exactly matched 360 reference rollouts; two real MP4s decoded and all eight rendered traces matched evaluation. Final review additionally passed the 35 essential tests with zero skips (26.32 s), the five result-gate tests, Ruff, formatting and mypy. Final-review test/static outputs are separately recorded in release/verification/evidence; they do not replace independent-machine evidence or rerun research evaluation.

## 5. Diff, privacy and preservation

- [x] Reviewed additive tracked and untracked source against d352a27, plus the full inherited PR spine against live main e537d9a. Existing science source/config/results remain unchanged.
- [x] The PR will include **25 inherited commits / 127 inherited changed paths** before the new portfolio changes. These implement G1–G4/consolidation/reproduction; no later H/I/J/hardware/residual merge is proposed. Owner must review this scope, not assume a tiny application-only diff.
- [x] Local-only home paths found in previous reports/logs; sanitized public derivatives prepared, including redaction of the local JUnit hostname. No developer path is required by the application. Original logs and reports remain local; source staged via release/COMMIT_ALLOWLIST.txt only.
- [x] Missing-asset issue documented: a clean Git clone has no ignored runtime tar/MP4s. Public report embeds footage; standalone MP4/runtime assets must be downloaded from the separately approved release. No not-yet-created V1 URL is presented as currently available.
- [x] Static/binary token-string scan is bounded, not a guarantee of perfect secret detection. No suspected credentials were found in the selected new release inputs. Existing inherited scientific metadata may contain historical local paths; it is not silently rewritten or mirrored as new raw datasets.
- [ ] **MANUAL:** inspect the staged allowlist/diff and all public attachments one last time; do not run git add . or force-add ignored data. Preserve every historical branch, tag and old worktree.

## 6. Approval commands

- [x] Exact staged commit, push, PR, CI, approved-revision rebuild, annotated tag, draft-release and final publication commands prepared in release/PUBLISH_COMMANDS.md. Commands are separated by approval gates; no merge/delete/force-push is included.
- [x] Owner approved the source-only allowlist plus the license sidecar and staging/commit/push/PR/CI actions.
- [ ] Owner resolves rights, independent-machine verification, CI and final revision/asset review.
- [ ] Owner separately approves tag/draft upload, checks downloads, and finally approves publication.

## 7. Accurate public project copy

- [x] Concise description, resume bullets and demo summary prepared in release/PORTFOLIO_COPY.md and release/notes/RELEASE_NOTES.md.
- [x] Archived held-out comparisons retain scope/comparator: C−SAC persistent **+45.04 points [43.4,46.6]**; C−contact on random transient/on-off **+3.47 [2.39,4.58]**; C−SAC on that latter group **−2.22 [−3.2,−1.3]**. Results condition on three fixed policy seeds.
- [x] Simulation-state observations, integer replay/drop transport assumptions, intermittent regression and lack of physical/independent validation are explicit. Candidate C is not residual RL or a general failure classifier.

**Decision:** publish the existing scoped implementation only after the unchecked rights, independent verification, CI and owner-approval gates are completed. No additional controller research or training is needed to address these packaging/review gates.

## Owner approval update — 2026-12-05

The user confirmed authority and approved the exact model/numerical-figure redistribution statement. The grant is recorded with full hashes in release/notes/MODEL_WEIGHTS_LICENSE.md. Staging, committing, pushing, PR creation and artifact-backed CI are now approved for the source-only allowlist plus that authorization sidecar. Robot footage remains withheld; merging still requires a later explicit approval. Earlier pending-owner statements above describe the pre-approval review state.
