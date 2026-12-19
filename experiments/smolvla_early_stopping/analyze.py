"""Summarise results/pilot.jsonl -> results/summary.json and printed markdown tables."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
src = HERE / (sys.argv[1] if len(sys.argv) > 1 else "results/pilot.jsonl")
rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
ORDER = ["full", "trunc8", "trunc6", "trunc4", "trunc2", "reduced8", "reduced6", "reduced4", "reduced2"]
tasks = sorted({(r["suite"], r["task_id"]) for r in rows})
by = defaultdict(list)
for r in rows:
    by[(r["suite"], r["task_id"], r["condition"])].append(r)

# matched initial states: one initial-image hash per (task, placement) across all conditions
hash_ok = all(len({r["initial_observation_sha256"] for r in rows if (r["suite"], r["task_id"], r["placement"]) == k}) == 1
              for k in {(r["suite"], r["task_id"], r["placement"]) for r in rows})

summary = {"n_episodes": len(rows), "initial_states_matched": hash_ok,
           "frozen_hash_ok_all": all(r["frozen_hash_ok"] for r in rows), "tasks": {}}


def cond_stats(rs, full_by_p):
    chunks = [c for r in rs for c in r["chunks"]]
    succ = [r["success"] for r in rs]
    flips = {"lost": sorted(r["placement"] for r in rs if full_by_p.get(r["placement"]) and not r["success"]),
             "gained": sorted(r["placement"] for r in rs if full_by_p.get(r["placement"]) is False and r["success"])}
    return {"n": len(rs), "success": int(sum(succ)), "success_rate": float(np.mean(succ)),
            "nfe_per_chunk": sorted({c["nfe"] for c in chunks}),
            "decode_ms_chunk": float(np.mean([c["decode_ms"] for c in chunks])),
            "encode_ms_chunk": float(np.mean([c["encode_ms"] for c in chunks])),
            "infer_ms_chunk": float(np.mean([c["decode_ms"] + c["encode_ms"] for c in chunks])),
            "decode_ms_chunk_p95": float(np.percentile([c["decode_ms"] for c in chunks], 95)),
            "steps_mean": float(np.mean([r["steps"] for r in rs])),
            "steps_success_mean": float(np.mean([r["steps"] for r in rs if r["success"]])) if any(succ) else None,
            "nfe_episode_mean": float(np.mean([r["nfe_total"] for r in rs])),
            "infer_s_episode_mean": float(np.mean([r["encode_s"] + r["decode_s"] for r in rs])),
            "wall_s_mean": float(np.mean([r["wall_s"] for r in rs])),
            "peak_mps_driver_gb": float(max(r["peak_mps_driver_gb"] for r in rs)),
            "peak_mps_current_gb": float(max(r["peak_mps_current_gb"] for r in rs)),
            "host_rss_gb": float(max(r["host_rss_gb"] for r in rs)),
            "action_abs_max": float(max(c["action_abs_max"] for c in chunks)),
            "per_episode": [{"placement": r["placement"], "success": r["success"], "steps": r["steps"],
                             "truncated": r["truncated"]} for r in sorted(rs, key=lambda r: r["placement"])],
            "vs_full": flips}


for su, ti in tasks:
    key = f"{su}/{ti}"
    full_by_p = {r["placement"]: r["success"] for r in by[(su, ti, "full")]}
    T = {c: cond_stats(by[(su, ti, c)], full_by_p) for c in ORDER if by[(su, ti, c)]}
    # endpoint-prediction convergence along the baseline (full) trajectory, per chunk = per visited state
    H = np.array([c["hat_to_final_l1"] for r in by[(su, ti, "full")] for c in r["chunks"]])
    conv = {}
    if len(H):
        rel = H / H[:, :1]  # error relative to the first (t=1) endpoint prediction
        conv = {"n_chunks": int(len(H)), "hat_to_final_l1_mean": H.mean(0).round(5).tolist(),
                "hat_to_final_l1_p10": np.percentile(H, 10, 0).round(5).tolist(),
                "hat_to_final_l1_p90": np.percentile(H, 90, 0).round(5).tolist()}
        for tau in (0.02, 0.05):
            first = np.array([int(np.argmax(h <= tau)) + 1 for h in H])  # NFE needed for endpoint within tau of final
            conv[f"nfe_to_within_{tau}"] = {str(k): int((first == k).sum()) for k in range(1, 11)}
        conv["rel_err_after_4_nfe_cv"] = float(rel[:, 3].std() / rel[:, 3].mean())
        # within-episode position effect: does convergence differ early vs late in the episode?
        pos = np.array([i / max(1, r["n_chunks"] - 1) for r in by[(su, ti, "full")] for i, _ in enumerate(r["chunks"])])
        conv["hat4_err_first_third_vs_last_third"] = [float(H[pos < 1 / 3, 3].mean()), float(H[pos > 2 / 3, 3].mean())]
    summary["tasks"][key] = {"conditions": T, "full_convergence": conv}

(HERE / "results/summary.json").write_text(json.dumps(summary, indent=1))

print(f"episodes={len(rows)} initial_states_matched={hash_ok} frozen={summary['frozen_hash_ok_all']}\n")
for key, d in summary["tasks"].items():
    print(f"### {key}\n")
    print("| condition | NFE/chunk | success | Δ vs full | decode ms/chunk | encode ms/chunk | inference ms/chunk (Δ) | NFE/episode | steps | peak MPS GB |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    f = d["conditions"].get("full")
    for c, s in d["conditions"].items():
        dl = f"-{len(s['vs_full']['lost'])}/+{len(s['vs_full']['gained'])}" if c != "full" else ""
        dinf = f" ({100 * (s['infer_ms_chunk'] / f['infer_ms_chunk'] - 1):+.0f}%)" if f and c != "full" else ""
        print(f"| {c} | {','.join(map(str, s['nfe_per_chunk']))} | {s['success']}/{s['n']} | {dl} | {s['decode_ms_chunk']:.1f} | "
              f"{s['encode_ms_chunk']:.0f} | {s['infer_ms_chunk']:.0f}{dinf} | {s['nfe_episode_mean']:.0f} | {s['steps_mean']:.0f} | {s['peak_mps_driver_gb']:.2f} |")
    print()
    cv = d["full_convergence"]
    if cv:
        print("full-trajectory endpoint error to final (mean L1, executed rows):", cv["hat_to_final_l1_mean"])
        print("NFE to within 0.02:", cv["nfe_to_within_0.02"], " within 0.05:", cv["nfe_to_within_0.05"])
        print("CV of relative error after 4 NFE:", round(cv["rel_err_after_4_nfe_cv"], 3),
              " hat4 err early vs late:", [round(x, 4) for x in cv["hat4_err_first_third_vs_last_third"]], "\n")
