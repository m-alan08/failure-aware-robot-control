# Portfolio V1 simulation release

A reproducible FetchPush-v4 engineering demonstration using a frozen SAC+HER policy, causal actuator delay/gain estimation, frozen F1 contact dynamics and Candidate C supervisory switching. No base-policy retraining is required.

Includes a versioned runtime bundle, SHA-256 checksums, independent-machine verification handoff, matched-seed recovery and limitation MP4s, diagnostic figures and reference-backed bounded evaluation. The controller receives observations/goals, not true disturbance labels or a simulator handle.

Archived held-out results (conditional on three frozen policies): Candidate C versus frozen SAC on persistent delay **+45.04 success-rate points [43.4,46.6]**; C versus contact-aware compensation on random transient/on-off delay **+3.47 [2.39,4.58]**; C versus SAC there **−2.22 [−3.2,−1.3]**. These are different contrasts and scopes, not one universal improvement.

Engineering evidence: 360 fixed development rollouts matched 360 independent reference-loop rollouts exactly; the implementation's full local suite passed 414 tests. Final packaging adds a strict no-skip essential-test result gate. See FINAL_RELEASE_CHECKLIST.md for the latest packaging verification status.

The persistent example recovers from 15.77 cm baseline final error to 3.50 cm under C. The intermittent example regresses from 2.89 cm baseline to 6.13 cm under C. Both use development seed 3,690,000 and policy 0, selected by a documented rule.

Simulation only: state observations, integer replay/drop delay, simulator-trained contact model, and no physical safety/transfer claims. Independent-machine verification has **not** yet occurred. Do not publish these notes unchanged as a claim of independent reproduction; append the actual verifier's machine/run record only after it exists.

**Publication gate:** explicit trained-weight redistribution terms, media attribution/permission review and a real independent verification record must be resolved. Source MIT licensing alone does not settle the learned-weight terms. Runtime byte identities remain unchanged; any owner-approved weight grant accompanies them as a separate sidecar.

Download the runtime tar and verification package, verify SHA256SUMS against the reviewed source commit, and follow INDEPENDENT_VERIFICATION.md inside the package. The package is not an offline Python-wheel distribution: first installation requires access to locked package sources/cache and a working MuJoCo graphics backend.
