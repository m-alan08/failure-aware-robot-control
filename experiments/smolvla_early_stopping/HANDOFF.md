# Research handoff: adaptive denoising for SmolVLA

**Status:** frozen 2026-12-19. **Decision accepted:** no learned stopping policy. No further episodes or training are planned.

| Read this | For |
|---|---|
| [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md) | Public-facing summary |
| [VALIDATION_REPORT.md](VALIDATION_REPORT.md) | Full methods, results and decision |
| [REPORT.md](REPORT.md) | Earlier 90-episode pilot |

## 1. What is frozen

`FREEZE.json` holds a SHA-256 hash for every tracked file in this directory except itself. To check the freeze, without a simulator or model:

```bash
~/.venvs/fcvla-phase2-rebuilt/bin/python verify_freeze.py
```

It fails if any file changed, was added or is missing. It then recomputes the statistics below from the raw episode records.

The protocol, `config/validation.json`, was committed in `b516df6` before the first validation episode. Its hash matches the one recorded when each stage started.

## 2. Statistics check

The recomputation uses separate code from `analyze_validation.py`. It matches that script's output and the report table. Rerunning the analysis also reproduced its output files exactly.

All values are percentage points versus the full budget:

| Condition | Difference | Newcombe 95% (reported) | Lower bound at 97.5% | Tango 95% lower | Tango 97.5% lower | Within −10 margin |
|---|---|---|---|---|---|---|
| Reduced-step, 2 | +6 | −6.1 to +17.7 | −7.7 | −6.6 | −8.8 | Yes |
| Reduced-step, 4 | +12 | −0.5 to +23.9 | −2.3 | −0.5 | −2.7 | Yes |
| Truncated at 4 (secondary) | +8 | −5.8 to +21.2 | −7.6 | −6.2 | −8.5 | Yes |

- The locked test is the Newcombe 95% column. The others are sensitivity checks added after seeing the data. Tango is a different interval method, and 97.5% allows for two primary comparisons.
- The conclusion depends on the margin. Reduced-step-2 would fail a 5-point margin; reduced-step-4 would pass it.
- No arm is shown to be better than the full budget.

## 3. Why action disagreement is not a useful stopping objective here

Disagreement is the distance between a cheap action and the 10-step action. Three findings count against training a stopping policy on it:

1. **The 10-step action is a reference, not the correct action.** Changing only the starting noise moves the full-budget action by 0.055 on average. Reduced-step-2 moves it by 0.045 and reduced-step-4 by 0.024. A stopping policy would spend compute removing differences smaller than the policy's own randomness.
2. **We found no link to task outcome.** Placements whose outcome changed did not show more disagreement:

   | Condition | Outcomes changed | AUC, mean disagreement (95% interval) | AUC, worst chunk (95% interval) |
   |---|---|---|---|
   | Reduced-step, 2 | 9 | 0.51 (0.28 to 0.73) | 0.42 (0.20 to 0.66) |
   | Reduced-step, 4 | 10 | 0.55 (0.33 to 0.76) | 0.53 (0.31 to 0.74) |

3. **Uniform steps reduce it more cheaply.** Even a perfect selector needs 3.29 evaluations per chunk to match the error of uniform 3-step in the 2-to-4 scheme tested.

Disagreement *is* predictable (cross-fitted AUC 0.85). The problem is its usefulness as an objective, not whether it can be learned.

### Limits of this evidence

- **The outcome link is untested, not ruled out.** The intervals above are wide enough to hide a moderate relationship in either direction.
- **Most outcome changes may be noise.** Reseeding the noise alone changed 8 to 11 of 50 outcomes in Phase 6B. Few of the changes were losses: 3 for reduced-step-2 and 2 for reduced-step-4.
- **Averages can hide critical moments.** One bad chunk at a grasp could matter more than its size suggests. The worst-chunk check looks for this only crudely.
- **No intervention was run.** We did not correct high-disagreement chunks in closed loop and measure success.
- **Scope is narrow:** one task, checkpoint and noise sequence, and one escalation scheme simulated offline.

## 4. Encoder optimization hypotheses (untested)

Encoding takes about 289 ms per chunk: 75% of full-budget inference and 87% with reduced-step-4. These ideas come from reading the code and config. No experiment was run, and the split between the vision model and the language model is not known.

**H1. Remove redundant work without changing the output.**
- *Basis:* the two camera images go through the vision model one at a time, the instruction is padded to 48 tokens, and pooled features that denoising does not use are computed on every call.
- *Prediction:* batching the cameras, trimming padding and skipping the pooled features lowers encode time, with actions equal up to numerical precision.
- *Main risk:* the gain may be small on MPS. Batching can change low-order bits in reduced precision.
- *Would reject it:* a saving under 5% of encode time, or action changes that are not negligible beside noise reseeding.

**H2. Encode images at lower resolution.**
- *Basis:* cameras produce 256×256 images, which are upsampled to 512×512. That gives 1,024 patches and 64 output tokens per camera, with no added image detail. At 384×384 there would be 576 patches and 36 tokens.
- *Prediction:* vision time falls by roughly the patch ratio (44%) or more, with a smaller language-model saving.
- *Main risk:* the checkpoint was trained at 512×512, so the frozen model may lose success at other sizes. This needs a success test, not only action agreement.
- *Would reject it:* a success loss beyond a margin set in advance.

**H3. Reuse vision features between consecutive chunks.**
- *Basis:* the policy re-encodes both images every 10 simulator steps, and much of the fixed-camera view may not change.
- *Prediction:* refreshing the fixed camera every second chunk, while always refreshing the wrist camera, removes about a quarter of vision-model time.
- *Main risk:* stale features around grasps and object motion. The language-model pass must still run, because its image, text and state tokens all attend to each other.
- *Would reject it:* a success loss beyond the margin, or vision being a small share of encode time.

**Suggested order:** profile the vision and language stages first, then H1, since it should not affect behavior. H2 and H3 need new closed-loop runs and your approval.

## 5. Artifacts

**Branch:** `claude/smolvla-early-stopping-research-e6998a`, based on `fd3a149` and not merged into `main`.

| Commit | Contents |
|---|---|
| `b516df6` | Pilot, locked protocol, validation runner, `.gitignore` exception |
| `ce9c38e` | Validation results, analysis, figures, report |
| `f8b11cd` | Handoff, public summary, freeze manifest and verifier |
| The commit after it | Backup and restoration instructions, refreshed manifest |

### Local-only dependencies

| Dependency | Location | Needed for |
|---|---|---|
| Raw diagnostics: 203 `.npz` files, 549 MB | `raw_diagnostics/{smoke,primary,secondary}/` in this worktree, with a backup (see below) | Rerunning `analyze_validation.py` |
| Python environment | `~/.venvs/fcvla-phase2-rebuilt` (pinned in `config/requirements.lock.txt`) | Running any script |
| Checkpoint, LeRobot source and Phase 6B code | `~/Documents/failure-conditioned-vla/research/` (untracked in that repository's git) | Rerunning episodes |
| Simulator | Container `fcvla-6b-a` (stopped), image `fcvla-libero-osmesa:arm64` | Rerunning episodes |

- `validation_*.jsonl` records a hash for each raw file. All 203 match, in the worktree and in the backup.
- Without them, the report's success statistics can still be recomputed, and the figures redrawn from `results/validation_summary.json`. Per-chunk values are in `results/chunk_diagnostics.csv`.
- `*.npz` is ignored by git, so `git status` does not mention these files.

### Raw diagnostics backup

**Location:** `~/farc-data/experiments/smolvla_early_stopping/`, under this project's data directory (`$FARC_DATA_DIR`, default `~/farc-data`).

- `raw_diagnostics/` has the same layout as the original, and its files are read-only.
- `SHA256SUMS` lists a checksum for each of the 203 files.
- **This copy is on the same Mac and disk.** It survives deleting the worktree, but not a disk failure or losing the machine. Copy the folder to an external drive or private cloud storage to cover that.

To restore, run these from this directory in a fresh checkout. First check the backup:

```bash
(cd ~/farc-data/experiments/smolvla_early_stopping/raw_diagnostics && shasum -a 256 -c ../SHA256SUMS | grep -v ': OK$' || echo "all files OK")
```

Then copy it into place:

```bash
cp -R ~/farc-data/experiments/smolvla_early_stopping/raw_diagnostics .
```

Then check it against the hashes in the repository. The last line should report 203 matching files and 0 absent:

```bash
~/.venvs/fcvla-phase2-rebuilt/bin/python verify_freeze.py
```

After that, `analyze_validation.py` and `plot_validation.py` regenerate the results and figures. They need only Python, numpy and matplotlib. Rerunning episodes also needs the other dependencies in the table above, which this backup does not include.

### Changes outside this repository

Two README files in `failure-conditioned-vla/research` (`phase6b`, `phase2_5`) now point to the rebuilt environment. They are untracked there, so no commit records the change.
