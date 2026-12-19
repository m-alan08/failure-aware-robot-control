"""Figures for VALIDATION_REPORT.md, drawn only from results/validation_summary.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results/validation_summary.json").read_text())
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, INK, SOFT, GRID = "#257de0", "#f47230", "#00b894", "#f2a600", "#191919", "#666666", "#e4e4e4"
COL = {"full": BLUE, "reduced2": ORANGE, "reduced4": AQUA, "trunc4": YELLOW}
NAME = {"full": "Full, 10 steps", "reduced2": "Reduced-step, 2", "reduced4": "Reduced-step, 4", "trunc4": "Truncated at 4"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "svg.hashsalt": "es"})


def start(title, sub, size=(7.2, 4.4), left=0.1):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=left, right=0.95, top=0.82, bottom=0.14)
    fig.text(0.02, 0.95, title, fontsize=12.5, weight="bold", va="center")
    fig.text(0.02, 0.885, sub, fontsize=9, color=SOFT, va="center")
    ax.tick_params(length=0)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=170, facecolor="white")
    fig.savefig(OUT / f"{name}.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)


# 1. task success vs inference compute
fig, ax = start("Fewer denoising steps cut inference time with no detected loss of success",
                "libero_10/0, 50 matched placements, Wilson 95% intervals per arm (not paired)")
for c, a in S["arms"].items():
    x, y, (lo, hi) = a["infer_ms_median"], 100 * a["rate"], a["wilson95"]
    ax.plot([x, x], [100 * lo, 100 * hi], color=COL[c], lw=2, solid_capstyle="round")
    ax.plot(x, y, "o", ms=9, color=COL[c], mec="white", mew=2, zorder=3)
    if c == "trunc4":  # sits between its neighbours: label below the interval
        ax.annotate(f"{NAME[c]}\n{a['success']}/50, {x:.0f} ms", (x, 100 * lo), xytext=(0, -6), textcoords="offset points", ha="center", va="top", fontsize=9)
        continue
    left = c in ("reduced2", "full")
    ax.annotate(f"{NAME[c]}\n{a['success']}/50, {x:.0f} ms", (x, y), xytext=(-9 if left else 9, 0), textcoords="offset points",
                ha="right" if left else "left", va="center", fontsize=9)
ax.set(xlim=(285, 400), ylim=(0, 100), xlabel="Median inference time per 10-step action chunk, encode + denoise (ms)", ylabel="Task success (%)")
ax.grid(axis="y", color=GRID, lw=0.8)
save(fig, "success_vs_compute")

# 2. paired differences
fig, ax = start("Reduced-step arms clear the 10-point margin; no arm is shown to be better",
                "Success minus full-budget success on the same placements, paired 95% Newcombe intervals", (7.2, 3.3), 0.2)
order = ["reduced2", "reduced4", "trunc4"]
for i, c in enumerate(order):
    q = S["contrasts"][c]
    y = len(order) - 1 - i
    ax.plot([100 * v for v in q["newcombe95"]], [y, y], color=COL[c], lw=2, solid_capstyle="round")
    ax.plot(100 * q["diff"], y, "o", ms=9, color=COL[c], mec="white", mew=2, zorder=3)
    ax.text(27, y, f"+{100 * q['diff']:.0f} points\n{q['gained']} gained, {q['lost']} lost", va="center", fontsize=9)
ax.axvline(0, color=SOFT, lw=1)
ax.axvline(-10, color=SOFT, lw=1, ls=(0, (4, 3)))
ax.text(-9.6, 2.62, "margin −10", color=SOFT, fontsize=8.5, va="center")
ax.set(yticks=[2, 1, 0], ylim=(-0.5, 2.8), xlim=(-13, 40), xticks=[-10, 0, 10, 20], xlabel="Difference in success (percentage points)")
ax.set_yticklabels([NAME["reduced2"], NAME["reduced4"], NAME["trunc4"] + "\n(secondary)"], color=INK)
ax.grid(axis="x", color=GRID, lw=0.8)
save(fig, "paired_differences")

# 3. signals vs trivial predictors
lab = {"velocity_change": "Velocity change, step 1 to 2", "direction_inconsistency": "Velocity direction change", "boundary_jump": "Jump from last executed action",
       "action_roughness": "Action roughness", "gripper_ambiguity": "Gripper ambiguity", "norm_change": "Update-norm change", "expert_hidden_change": "Action-expert feature change",
       "vlm_feature_change": "VLM feature change", "update_norm_2": "Update norm, step 2", "update_norm_1": "Update norm, step 1", "action_magnitude": "Action magnitude",
       "elapsed_steps": "Episode progress (trivial)"}
sig = S["signals"]["D_reduced2|visited_by_reduced2"]["signals"]
fig, ax = start("Velocity change predicts which chunks disagree with the full budget",
                "AUC for the quarter of chunks where 2-step actions differ most from 10-step actions; placement-bootstrap 95%", (7.2, 5), 0.33)
names = sorted(sig, key=lambda s: sig[s]["auc"])
for i, s in enumerate(names):
    col = ORANGE if s == "elapsed_steps" else BLUE
    ax.plot(sig[s]["auc95"], [i, i], color=col, lw=2, solid_capstyle="round")
    ax.plot(sig[s]["auc"], i, "o", ms=8, color=col, mec="white", mew=1.5, zorder=3)
    ax.text(0.945, i, f"{sig[s]['auc']:.2f}", va="center", ha="right", fontsize=9)
ax.axvline(0.5, color=SOFT, lw=1, ls=(0, (4, 3)))
ax.text(0.505, len(names) - 0.35, "fixed step count = 0.50", color=SOFT, fontsize=8.5, va="center")
ax.set(yticks=range(len(names)), xlim=(0.3, 0.95), ylim=(-0.6, len(names)), xlabel="AUC (action disagreement, not task success)")
ax.set_yticklabels([lab[s] for s in names], color=INK)
ax.grid(axis="x", color=GRID, lw=0.8)
save(fig, "signal_auc")

# 4. allocation
A = S["allocation"]["visited_by_reduced2"]
fig, ax = start("Uniform 3 steps beats escalating selected chunks, even with a perfect selector",
                "Mean action error vs the 10-step output when a share of chunks is escalated from 2 to 4 steps")
for k, col, name in (("random", YELLOW, "Random"), ("progress", ORANGE, "Progress"), ("signal", BLUE, "Velocity signal"), ("oracle", AQUA, "Oracle")):
    ax.plot(A["nfe"], A["curves"][k], color=col, lw=2, label=f"{name} escalation")
u = A["uniform_error"]
ax.plot([2, 3, 4], [u[k] for k in "234"], "D", ms=8, color=INK, mec="white", mew=1.5, zorder=4, label="Uniform reduced-step")
for k, dx, ha in (("2", 9, "left"), ("3", -9, "right"), ("4", -9, "right")):
    ax.annotate(f"uniform {k}", (int(k), u[k]), xytext=(dx, 3 if k == "2" else -7), textcoords="offset points", ha=ha, fontsize=9)
ax.set(xlim=(1.9, 5.1), ylim=(0, 0.048), xticks=[2, 3, 4, 5], xlabel="Mean denoising evaluations per chunk", ylabel="Mean |action difference| (normalised)")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.legend(frameon=False, loc="lower left", fontsize=9, labelcolor=INK)
save(fig, "allocation")
