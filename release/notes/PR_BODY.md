## Result

Packages the frozen-policy FetchPush-v4 system as a reproducible portfolio application: explicit observation/goal controller boundary, matched baseline/contact/C rollouts, bounded evaluation against the original reference loop, runtime installation/hash checks, private render/decode tests and publication documentation. This PR includes source and textual evidence; model/video binaries, embedded robot footage and new binary figures are excluded.

```mermaid
flowchart LR
  O[Observation + goal] --> E[Causal actuator estimator]
  H[Issued command history] --> E
  E --> C[Candidate C suspend/reset/reacquire]
  C --> F[Frozen F1 predicted observation]
  H --> F
  O --> F
  F --> P[Frozen SAC + saved normalizer]
  O --> P
  P --> A[Bounded issued command]
  A --> H
  A --> S[Evaluator-only disturbance + FetchPush]
  S --> O
```

## Evidence and validation

- Clean local source/environment/data/cache verification: 35 essential tests with zero skips; both matched demos generated and MP4s fully decoded; 360 development rollouts matched 360 original-reference rollouts exactly. This is same-Mac verification, not an independent-machine claim.
- Earlier implementation suite: 414 passed. Final packaging adds five strict JUnit result-gate tests. Ruff, formatting and mypy pass locally.
- Archived held-out research: C−SAC persistent-delay success +45.04 points [43.4,46.6]; C−contact on random transient/on-off +3.47 [2.39,4.58]; C−SAC on that latter group −2.22 [−3.2,−1.3]. These have different comparators/scopes and condition on three fixed policies.
- The PR workflow will restore hash-pinned historical runtime inputs, require all 35 essential tests without skips, run both demo/decode checks and bounded reference evaluation on a separate Linux runner. It uploads numerical/JUnit evidence, not weights or robot footage. Actual results must be inspected before merge.

## Reproduction

`uv sync --frozen --group video`; obtain the authorized pinned runtime files; `uv run --frozen python scripts/portfolio.py install --bundle /path/to/runtime.tar --target artifacts/clean-data`; set `FARC_DATA_DIR` to that fresh directory. Then use `demo`, `render`, `evaluate` and `verify` subcommands documented in README.md. `scripts/check_portfolio_junit.py` rejects missing/skipped essential tests.

## Scope and limitations

This branch starts at d352a27 and includes 25 existing G1–G4/consolidation/reproduction commits beyond main (127 inherited paths), plus the additive portfolio changes. All 273 baseline scientific source/config/result files and frozen model bytes remain unchanged. Later H/I/J/hardware/residual branches are not merged.

The owner explicitly confirmed authority and approved the exact MIT model/numerical-figure grant in release/notes/MODEL_WEIGHTS_LICENSE.md. Fetch's third-party rendered-media clearance remains unresolved, so robot footage is withheld. Simulator-state observations, integer replay/drop delay, intermittent regressions and no physical/sim-to-real validation remain explicit. No training or threshold tuning occurred.

Merging requires the user's later approval after actual CI/external-run evidence is available. This PR does not authorize a merge or claim an already published release.
