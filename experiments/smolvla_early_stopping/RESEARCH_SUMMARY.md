# Do robot policies need adaptive denoising? A negative result on SmolVLA

**In short:** on one LIBERO task, we found no case for learning when to stop denoising early. Using 4 fixed denoising steps instead of 10 cut inference time by about 15%, with no detected loss of task success.

## Question

SmolVLA generates robot actions by flow matching, running its action network 10 times per action chunk. Some situations might need fewer runs than others. If so, a learned rule could spend compute only where it matters. Before training one, we tested whether it would have anything to gain.

## Method

- We ran the unmodified `lerobot/smolvla_libero` policy on `libero_10/0`, a long two-object task.
- Each condition used the same 50 object placements and the same starting noise, for 200 simulated episodes in total.
- We set the success margin and the go/no-go rule before running these placements.
- At every decision we also computed the 10-step action offline, to measure how far each cheaper action was from it.

## Results

| Denoising | Success | Difference from 10 steps, points (paired 95% interval) | Inference time saved |
|---|---|---|---|
| 10 steps (default) | 27/50 | – | – |
| **4 steps** | 33/50 | +12 (−0.5 to +23.9) | 14.5% |
| 2 steps | 30/50 | +6 (−6.1 to +17.7) | 19.6% |
| First 4 of 10 steps, then extrapolate (secondary) | 31/50 | +8 (−5.8 to +21.2) | 16.2% |

![Task success against inference time](figures/success_vs_compute.png)

**Fixed fewer steps held up.** All three cheaper settings met the 10-point non-inferiority margin. We do not claim that fewer steps improve success, because every interval includes zero.

**Hard decisions were predictable.** How much the network's output changes between its first two evaluations flags the decisions where 2 steps differ most from 10 (cross-fitted AUC 0.85, against 0.73 for time elapsed in the episode).

**Acting on that prediction did not save compute.** In an offline simulation, starting with 2 steps and redoing flagged decisions at 4 took 3.44 evaluations per decision. Using 3 steps everywhere reached the same action error. Even a perfect selector needed 3.29.

![Action error against compute for adaptive and fixed schedules](figures/allocation.png)

## What we take from it

- **Compare adaptive methods with a fixed schedule that uses fewer steps**, not only with the default step count.
- **Being able to predict solver error is not enough.** The prediction must also lead to cheaper inference or better task outcomes.
- **Look at the whole pipeline.** Encoding the images, instruction and robot state took about 75% of inference time, which limits what any denoising change can save.

## Limits

- This covers one task, one checkpoint and one noise sequence, and the default policy succeeded only 54% of the time.
- A 10-point margin is generous. The 2-step result is still compatible with a loss of about 6 points.
- Timings are from an Apple M5 laptop. Hardware with a different balance between encoding and denoising could change the compute result.
- We tested one adaptive scheme, offline, with simple signals. Other schemes or harder tasks could behave differently.

Full methods, per-placement outcomes and code are in [VALIDATION_REPORT.md](VALIDATION_REPORT.md).
