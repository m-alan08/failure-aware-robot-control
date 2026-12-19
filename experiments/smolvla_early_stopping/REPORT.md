# Early stopping in SmolVLA flow-matching inference on LIBERO: pilot report

**Date:** 2026-12-16. **Status:** preliminary pilot only (n = 5 placements per task per condition). No training was done. Superseded on `libero_10/0` by [VALIDATION_REPORT.md](VALIDATION_REPORT.md).

**Corrected 2026-12-19:** checkpoint provenance, wall time, the cause of the environment loss, the scope of the late-chunk finding, and the evidence behind the reduced-versus-truncated comparison. No result changed.

## Setup (reused from Phase 6B, read-only)

**Model and environment**
- **Model:** frozen SmolVLA, checkpoint `failure-conditioned-vla/research/phase2/checkpoint`.
  - This is `lerobot/smolvla_libero` (revision `1611e7bf…`), fine-tuned from `lerobot/smolvla_base`.
  - Weight SHA `9a9f6413…` was asserted at load. The frozen-parameter hash was checked after every episode, and all 90 checks passed.
- **Code:** prefix-KV encode and unnormalizer from `phase6b/scripts/common6b.py`.
- **Simulator:** LIBERO env server (`fcvla-6b-a` container, `init_states: false`).
- **Hardware:** Apple M5, 16 GB, PyTorch 2.15 on MPS. A single worker ran serially, so no GPU contention affected the latencies.
- **Rebuilt environment:** `/private/tmp/fcvla-phase2-venv` was missing many files dated up to Dec 13. macOS /tmp cleanup is the likely cause, but I did not confirm it. I rebuilt it with the exact same package versions at `~/.venvs/fcvla-phase2-rebuilt`. Lerobot is the same pinned source tree.

**Baseline solver** (checkpoint config `num_steps = 10`)
- Forward Euler with noise at t = 1 and actions at t = 0. The time grid is t = 1.0, 0.9, …, 0.1 with dt = 0.1.
- Each chunk is 50×32 (actions unpadded to 7 dimensions). The robot executes 10 steps per chunk (`n_action_steps = 10`).
- The predicted endpoint from state x_t is â = x_t − t·v(x_t, t).

**Conditions**

| condition | definition | NFE/chunk |
|---|---|---|
| full | the unchanged baseline. Bit-identical to stock `predict_action_chunk` (max \|Δ\| = 0.0) | 10 |
| trunc k | the baseline's first k steps on the same grid. Stop after the k-th velocity evaluation and return the endpoint â from it. Checked: this equals the baseline's own k-th endpoint prediction exactly | k |
| reduced k | k uniform Euler steps over the full interval [1, 0], with dt = 1/k | k |

- k ∈ {2, 4, 6, 8} corresponds to 20/40/60/80% of the trajectory. The 5-condition plan became 9 conditions so that truncation and reduced-step integration are compared at the same budgets.
- **Matched starting conditions:** fresh placement seeds 500000–500004, which no earlier phase used. Noise seed 8701, giving the same per-placement noise sequence in every condition. The initial-image SHA was identical across all 9 conditions for every placement.
- **Tasks:** `libero_spatial/3` (max 220 steps) and `libero_10/0` (the Phase 6B task, max 520 steps).
- **Totals:** 90 episodes, about 1.4 h wall time.

## Results

**Success**

| condition | libero_spatial/3 | libero_10/0 | libero_10/0 placements lost / gained vs full |
|---|---|---|---|
| full | 5/5 | 3/5 | — |
| trunc8 / trunc6 | 5/5 | 3/5 | 0 / 0 |
| trunc4 | 5/5 | 3/5 | lost 500001, gained 500003 |
| trunc2 | 5/5 | 3/5 | lost 500001, gained 500003 |
| reduced8 / reduced6 / reduced4 | 5/5 | 3/5 | 0 / 0 |
| reduced2 | 5/5 | 2/5 | lost 500001 |

- All failures were 520-step timeouts.
- `libero_spatial/3` is at ceiling in every condition.

**Compute** (mean per chunk, both tasks pooled; the two tasks agree within a few ms)

| NFE/chunk | decode ms | encode ms (prefix, fixed) | total inference ms | saving vs full |
|---|---|---|---|---|
| 10 (full) | 97.6 | 287 | 385 | — |
| 8 | 80 | ≈290 | ≈370 | ≈4% |
| 6 | 60 | ≈290 | ≈350 | ≈9% |
| 4 | 42 | ≈290 | ≈335 | ≈13% |
| 2 | 22 | ≈290 | ≈315 | ≈18% |

- **Decode cost is linear:** about 9.7 ms per NFE. Truncated and reduced-step runs at the same k cost the same.
- **Encode dominates:** the prefix encode (2 images plus language plus state through the VLM) is about 75% of inference, so cutting denoising saves at most about 25% end to end. In episode wall time, simulator stepping and rendering dominate even more.
- **Memory:** peak MPS driver memory was 1.52 GB in every condition, and process RSS was about 1.8 GB. Fewer denoising steps do not change memory, because the KV cache and weights set the peak.
- **Action validity:** all actions were finite. Max |action| was 1.03–1.07 for full and the large budgets, rising to 1.11–1.20 for trunc2/trunc4.

**Endpoint prediction along the full trajectory**

| NFE used | 1 | 2 | 4 | 6 | 8 | 9 |
|---|---|---|---|---|---|---|
| mean L1 to final, libero_10/0 | 0.081 | 0.073 | 0.060 | 0.047 | 0.030 | 0.018 |
| mean L1 to final, libero_spatial/3 | 0.074 | 0.065 | 0.055 | 0.045 | 0.030 | 0.017 |

- Values are the distance from the predicted endpoint to the final action, measured on the executed rows in normalized units. There are 202 chunks for libero_10/0 and 45 for libero_spatial/3.
- **No early plateau:** the endpoint estimate converges almost linearly in t. No chunk is within 0.02 of its final action before NFE 7 (most reach it at NFE 9).
- **But states differ:** at a 0.05 tolerance, the NFE needed on libero_10/0 is spread across 1–9 (21 chunks need 1 NFE, 41 need 7). The coefficient of variation of the relative error after 4 NFE is about 0.09.
- On libero_10/0, late-episode chunks converge more slowly than early ones: mean error after 4 NFE is 0.069 in the last third versus 0.048 in the first third. `libero_spatial/3` showed the opposite, so this is not a general trend.
- **Reduced-step beats truncation per NFE:** on the smoke observation, the mean L1 to the full output was 0.022 for reduced4 versus 0.067 for trunc4, and 0.050 for reduced2 versus 0.084 for trunc2. That is one observation. The validation run tests it on about 5,700 chunks.

## Interpretation

1. **No measurable success cost, but the test is weak.** Down to 2 NFE (80% fewer denoising evaluations), no condition differed from the baseline by more than one placement in 5.
   - That is far too few episodes to rule out a 10–20 point drop.
   - The only changes on libero_10/0 are on borderline placements: 500001 failed and 500003 flipped to success. This matches Phase 6B's finding that borderline placements behave close to a coin flip.
2. **The upside of adaptive stopping is capped by the encoder.** Denoising is about 25% of per-chunk inference here. A perfect stopping policy that always used 2 NFE would save about 18% of inference latency and much less of episode wall time. Caching or reusing the prefix encode across chunks would be a larger lever.
3. **Varying denoising budgets across states have some support at the action level, but not at the outcome level.**
   - Action level: per-chunk convergence varies (1–9 NFE to reach a 0.05 tolerance), with a within-episode trend on `libero_10/0` only.
   - Outcome level: even uniform 2-NFE sampling did not detectably lower success. With n = 5 we cannot tell which states, if any, need the full budget.
   - Placement 500001 is the one candidate: it fails under trunc2, trunc4 and reduced2.
4. **Reduced-step integration is the stronger fixed-budget baseline.** On the one observation compared, it stays closer to the full solution at the same NFE, and it has no solver discontinuity. A learned stopping policy should be compared against reduced k, not only against truncation.

## Recommended next steps (no training)
- Scale the comparison to about 50 placements on `libero_10/0` for full, reduced2, reduced4 and trunc4. That is roughly 4 × 50 × 80 s ≈ 4.5 h on one worker.
  - Reuse Phase 6B held-out F0 statistics for calibration, not held-out placements.
- Record a shadow full-budget decode at the states visited by the reduced-budget conditions (off the timer). This gives per-state action error under the policy's own state distribution, which is the label a stopping policy would need.
- Profile prefix-encode reuse across consecutive chunks, since it is the larger compute term.

## Files
- **Code:** `es_bench.py` (benchmark, resumable through append-only JSONL; includes solver self-checks) and `analyze.py`.
- **Episodes:** `results/smoke.jsonl` (9 episodes) and `results/pilot.jsonl` (90 episodes, with per-chunk NFE, latency, endpoint traces and memory).
- **Checks and summary:** `results/pilot_selfcheck.jsonl` and `results/summary.json`.
- **Logs:** `logs/`.
- **Reproduce:**
  ```bash
  HF_HUB_OFFLINE=1 ~/.venvs/fcvla-phase2-rebuilt/bin/python es_bench.py --port 7460 --tasks libero_spatial/3,libero_10/0 --placements 500000:5 --out results/pilot.jsonl
  ```
  Requires the `fcvla-6b-a` container running on port 7460.
