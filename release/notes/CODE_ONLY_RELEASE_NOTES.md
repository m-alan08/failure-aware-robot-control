# Portfolio V1 — source-only release candidate

This candidate packages the completed frozen-policy FetchPush-v4 simulation application, matched evaluation tools, integrity manifests, tests and quantitative documentation. No new policy training or scientific tuning is included.

**Artifact restrictions:** the source-only attachments omit checkpoint/model binaries, robot videos, embedded robot footage and new binary figures. The model owner has now confirmed authority and approved MIT redistribution in release/notes/MODEL_WEIGHTS_LICENSE.md; the initial source-only candidate still contains no model binaries. Fetch's upstream description package declares CC BY-NC-ND 4.0; public redistribution of the rendered robot footage has not been cleared. The repository's MIT source license is not an affirmative grant for third-party mesh/media rights. See release/PROVENANCE_AND_RIGHTS.md.

Archived held-out results remain: C−frozen SAC on persistent delays +45.04 success-rate points [43.4,46.6]; C−contact-aware compensation on random transient/on-off +3.47 [2.39,4.58]; C−SAC on that latter group −2.22 [−3.2,−1.3]. The comparisons have different comparators/scopes and condition on three fixed SAC policies.

The engineering implementation uses the same unmodified scientific code and pinned artifacts as the previously verified local demonstration. Running it requires separately authorized exact runtime files; the source-only archive does not pretend to provide them. Normalizers and F1 scalers are already in those pinned checkpoints/models. No retraining is needed. Installation/demo/evaluation commands and access limitations are in README.md.

Publication, remote CI and independent-machine status are pending until recorded as completed in artifacts/portfolio_v1_final_status.html. A clean local environment is not an independent machine. Runtime attachment publication awaits CI/merge approval. Robot footage requires its separate third-party clearance decision.

## Owner approval update — 2026-12-05

The user confirmed authority and approved the exact model/numerical-figure redistribution statement. The grant is recorded with full hashes in release/notes/MODEL_WEIGHTS_LICENSE.md. Staging, committing, pushing, PR creation and artifact-backed CI are now approved for the source-only allowlist plus that authorization sidecar. Robot footage remains withheld; merging still requires a later explicit approval. Earlier pending-owner statements above describe the pre-approval review state.
