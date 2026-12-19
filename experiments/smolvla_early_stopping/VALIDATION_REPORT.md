# SmolVLA reduced-step validation and adaptive-compute decision

**Date:** 2026-12-19. **Task:** `libero_10/0`, 50 matched placements, 200 episodes. No training was done and the model stayed frozen.

## Decision

**NO-GO on learning a state-dependent stopping policy. Use uniform reduced-step denoising instead.**

| Locked criterion (all three needed for GO) | Result | Met? |
|---|---|---|
| Success headroom: a uniform reduced budget loses success, 95% interval excluding 0 | Both reduced arms scored above full budget, and neither difference is established | No |
| Predictability: cross-fitted AUC ≥ 0.70, lower bound > 0.60, better than episode progress | AUC 0.85 [0.82, 0.87]; 0.12 [0.09, 0.15] above progress | Yes |
| Compute headroom: saves ≥ 5% of inference versus the best uniform schedule at equal action error | Costs 1.3% more than uniform 3-step | No |

The rule was committed in `config/validation.json` before any of these placements ran. Intermediate signals do predict which chunks are hard. Acting on them saves nothing here, and there is no success loss to recover.

**Support by option**
- **Adaptive computation:** not supported.
- **Uniform reduced-step:** supported on this task, within a 10-point margin.

## A. Task success

![Success versus compute](figures/success_vs_compute.png)

| Condition | NFE per chunk | Success | Paired difference, points (95% interval) | Gained / lost | McNemar p (Holm) | Median inference per chunk | Paired saving (95% interval) |
|---|---|---|---|---|---|---|---|
| Full, 10 steps | 10 | 27/50 (54%) | – | – | – | 388 ms | – |
| Reduced-step, 2 | 2 | 30/50 (60%) | +6 (−6.1 to +17.7) | 6 / 3 | 0.51 (0.51) | 312 ms | 19.6% (18.9 to 20.5) |
| Reduced-step, 4 | 4 | 33/50 (66%) | +12 (−0.5 to +23.9) | 8 / 2 | 0.11 (0.22) | 331 ms | 14.5% (13.8 to 15.8) |
| Truncated at 4 (secondary) | 4 | 31/50 (62%) | +8 (−5.8 to +21.2) | 8 / 4 | 0.39 (–) | 326 ms | 16.2% (15.5 to 18.4) |

NFE is the number of denoising network evaluations. Inference is prefix encode plus denoising; simulator time is excluded.

![Paired differences](figures/paired_differences.png)

- **No arm is shown to be better than full budget.** All intervals include 0.
- **Both primary arms meet the 10-point non-inferiority margin.** They still do with a 97.5% interval that allows for two comparisons (lower bounds −7.7 and −2.3 points; this check was added after seeing the data).
- **Margin:** 10 points is generous against a 54% baseline. Losses of up to about 6 points for reduced-step-2 remain compatible with the data.

### Placements whose outcome changed

| Placement | Full | Reduced 2 | Reduced 4 | Truncated 4 |
|---|---|---|---|---|
| 510000 | success | success | success | **fail** |
| 510001 | success | success | success | **fail** |
| 510011 | fail | **success** | fail | **success** |
| 510013 | fail | **success** | **success** | **success** |
| 510019 | fail | **success** | fail | **success** |
| 510024 | fail | fail | **success** | fail |
| 510027 | fail | fail | **success** | **success** |
| 510031 | fail | **success** | **success** | **success** |
| 510034 | fail | fail | **success** | **success** |
| 510035 | success | **fail** | success | success |
| 510037 | fail | **success** | **success** | **success** |
| 510038 | success | **fail** | success | **fail** |
| 510042 | success | success | **fail** | success |
| 510046 | fail | fail | **success** | fail |
| 510047 | success | **fail** | **fail** | **fail** |
| 510048 | fail | **success** | **success** | **success** |

Bold marks a change from full budget. The other 34 placements had the same outcome in every arm: 21 succeeded and 13 failed.

Reduced-step-2, reduced-step-4 and truncated-at-4 changed 9, 10 and 12 outcomes. In Phase 6B, changing only the noise seed of the full-budget policy changed 8 to 11 of 50. These flips are therefore about what a noise change alone produces.

## B. Can early signals predict disagreement?

This section is about **action agreement**, not task success. Disagreement is the mean absolute difference from the 10-step action over the 10 executed rows, at the same observation and starting noise. Full-budget outputs were used only as offline labels.

![Signal AUCs](figures/signal_auc.png)

- **Best signal:** velocity change between the first two evaluations, AUC 0.87 [0.84, 0.89]. Velocity direction change reaches 0.85.
- **Trivial predictors:** episode progress reaches 0.73, and a fixed step count is 0.50 by definition.
- **Not just progress:** within 100-step bins of episode time, velocity change still averages 0.86.
- **Robustness:** choosing the signal on half the placements and testing on the other half gives 0.79 to 0.86 across all four label and state-distribution combinations.
- **Weak signals:** update norms, action-expert features and VLM features add little (0.43 to 0.65). Only training-free scalars were tested.
- **Why it works:** velocity change is close to a direct estimate of the solver's own step-size error, so it needs no learned model.

### Size of the disagreement

Means on states visited by the full-budget policy:

| Comparison with the 10-step action | Mean difference |
|---|---|
| Reduced-step, 4 | 0.024 |
| Reduced-step, 3 | 0.033 |
| Reduced-step, 2 | 0.045 |
| Full budget with different starting noise | 0.055 |
| Truncated at 4 | 0.057 |

- Reduced-step-2 is closer to the 10-step action than a different noise draw is on 73% of chunks; reduced-step-4 is on more than 99%.
- At 4 evaluations, reduced-step is much closer to full budget than truncation is. Their success rates are not distinguishable.

### Agreement does not track success here

Placements whose outcome changed had almost the same mean disagreement as those that did not: 0.041 versus 0.040 for reduced-step-2, and 0.023 versus 0.023 for reduced-step-4. The AUCs for predicting a change are 0.51 and 0.55. With only 9 and 10 changes this is weak evidence, but nothing suggests that fixing high-disagreement chunks would rescue episodes.

## C. Would adaptive allocation save compute?

![Allocation](figures/allocation.png)

The simulated policy runs 2 steps, then reruns the chunk at 4 steps if the signal is high. The rerun reuses the first evaluation, so an escalated chunk costs 5.

| Way to match uniform 3-step action error | Evaluations per chunk | Saving versus uniform 3-step |
|---|---|---|
| Velocity signal | 3.44 | −1.3% |
| Episode progress | 3.59 | −1.8% |
| Perfect selector | 3.29 | −0.9% |
| Perfect selector, no wasted evaluation (added after seeing the data) | 2.86 | +0.4% |

- **Better prediction cannot fix this scheme.** Even a perfect selector loses to uniform 3-step, counted in evaluations as well as milliseconds.
- **The ceiling is low.** Encoding costs about 292 ms per chunk and each denoising evaluation about 9.7 ms. Cutting every chunk from 4 steps to 2 saves at most 5.8% of inference.

## Recommendation

1. **Do not train a stopping policy** for this model and hardware.
2. **Use reduced-step-4 as the default candidate.** It saves about 15% of inference and tracks the 10-step action closely. Reduced-step-2 saves about 20% with a weaker success bound.
3. **Look at the encoder for larger gains.** It is about 75% of full-budget inference.

Reconsider adaptive stopping if a task shows a real success loss at low uniform budgets **and** denoising is a much larger share of inference, for example with a faster encoder.

## Limits

- One task, one checkpoint and one noise sequence. The result may not carry over to other tasks.
- The non-inferiority margin and the GO thresholds were my choices, fixed in advance.
- Latencies are for an Apple M5 on MPS. Full-budget and reduced arms were interleaved, but some periods were slower, so medians and paired savings are reported.
- Truncated-at-4 ran after the primary stage, so its latency comparison is descriptive.
- Only 2-to-4 escalation was simulated. It was an offline calculation on recorded states, not a closed-loop run.

## Checks

All 50 placements were present in all four arms with identical initial images. Frozen weights matched after every episode, evaluation counts were as designed, and the untimed repeat decode matched the executed actions exactly. Every diagnostic file matched its recorded hash. The paired interval code reproduces a published worked example.

## Reproduce

Start the `fcvla-6b-a` simulator container on port 7460, then:

```bash
./run_validation.sh
```

```bash
~/.venvs/fcvla-phase2-rebuilt/bin/python analyze_validation.py && ~/.venvs/fcvla-phase2-rebuilt/bin/python plot_validation.py
```

- **Configuration:** `config/validation.json`, `config/requirements.lock.txt`
- **Code:** `validate.py`, `es_bench.py`, `analyze_validation.py`, `plot_validation.py`
- **Results:** `results/validation_*.jsonl`, `results/validation_summary.json`, `results/paired_outcomes.csv`, `results/chunk_diagnostics.csv`
- **Not tracked:** `raw_diagnostics/` (549 MB, local only). `analyze_validation.py` needs it; the JSONL files hold its hashes.
