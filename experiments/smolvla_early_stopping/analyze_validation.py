"""Analysis for config/validation.json: paired outcomes, early-signal diagnostics, allocation. numpy only; trains nothing.

Writes results/validation_summary.json, results/paired_outcomes.csv and results/chunk_diagnostics.csv.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES, RAW = HERE / "results", HERE / "raw_diagnostics"
E = 10  # executed rows
BOOT, SEED = 2000, 8702


def load(name):
    p = RES / name
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


# ---------- paired outcome statistics ----------
def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def newcombe_paired(a, b, c, d, z=1.959964):
    """95% interval (default z) for p1 - p2 (Newcombe 1998, method 10). a both succeed, b only arm 1, c only arm 2, d neither."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    if num > 0:
        num = max(num - n / 2, 0)
    phi = num / math.sqrt(den) if den else 0.0
    t = p1 - p2
    lo = t - math.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    hi = t + math.sqrt((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    return lo, hi


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def contrast(x, y, rng):
    """x = reduced arm, y = full arm: success arrays aligned by placement."""
    a, b, c, d = int((x & y).sum()), int((x & ~y).sum()), int((~x & y).sum()), int((~x & ~y).sum())
    diff = x.astype(float) - y
    boot = diff[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    lo, hi = newcombe_paired(a, b, c, d)
    return {"n": len(x), "both_succeed": a, "gained": b, "lost": c, "both_fail": d, "diff": float(diff.mean()),
            "newcombe95": [lo, hi], "newcombe97_5_posthoc": list(newcombe_paired(a, b, c, d, 2.241403)), "bootstrap95": np.percentile(boot, [2.5, 97.5]).tolist(), "mcnemar_p": mcnemar(b, c)}


# ---------- signals ----------
def auc(s, y):
    """P(signal higher in positives), ties = 1/2."""
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((rank[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b):
    r = [np.unique(v, return_inverse=True, return_counts=True) for v in (a, b)]
    k = [(np.cumsum(c) - (c - 1) / 2)[i] for _, i, c in r]
    return float(np.corrcoef(*k)[0, 1])


def onemcos(a, b):
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


SIGNALS = {
    "velocity_change": "mean |v(0.5) - v(1)|, equals 2x the change in predicted final action",
    "direction_inconsistency": "1 - cos(v(1), v(0.5))",
    "update_norm_1": "rms of v(1)",
    "update_norm_2": "rms of v(0.5)",
    "norm_change": "| rms v(0.5) / rms v(1) - 1 |",
    "expert_hidden_change": "1 - cos of pooled action-expert hidden state, evaluation 1 vs 2",
    "vlm_feature_change": "1 - cos of pooled VLM prefix features versus the previous chunk",
    "action_magnitude": "mean |predicted action|",
    "action_roughness": "mean |row-to-row change| within the executed chunk",
    "boundary_jump": "mean |first new action - last executed action|",
    "gripper_ambiguity": "minus mean |normalised gripper command|",
}


def episode_table(r, stage):
    z = np.load(RAW / stage / r["diagnostics"])
    v = z["reduced2_v"]
    x2, x3, x4, t4, f, alt = (z[f"{k}_x0"][:, :E] for k in ("reduced2", "reduced3", "reduced4", "trunc4", "full", "full_altnoise"))
    rms = np.sqrt((v ** 2).mean((2, 3)))
    ex = z["executed_x0"][:, :E]
    vlm = z["vlm_feat"][:, :2880]
    l1 = lambda a, b: np.abs(a - b).mean((1, 2))  # noqa: E731
    n = len(v)
    t = {
        "placement": np.full(n, r["placement"]), "chunk": np.arange(n), "elapsed_steps": z["start_step"].astype(float),
        "fraction_of_episode": np.arange(n) / max(1, n - 1),
        "velocity_change": l1(v[:, 1], v[:, 0]), "direction_inconsistency": onemcos(v[:, 0], v[:, 1]),
        "update_norm_1": rms[:, 0], "update_norm_2": rms[:, 1], "norm_change": np.abs(rms[:, 1] / rms[:, 0] - 1),
        "expert_hidden_change": onemcos(z["reduced2_hidden"][:, 0], z["reduced2_hidden"][:, 1]),
        "vlm_feature_change": np.r_[0.0, onemcos(vlm[1:], vlm[:-1])] if n > 1 else np.zeros(n),
        "action_magnitude": np.abs(x2).mean((1, 2)), "action_roughness": np.abs(np.diff(x2, axis=1)).mean((1, 2)),
        "boundary_jump": np.r_[0.0, np.abs(x2[1:, 0] - ex[:-1, -1]).mean(1)] if n > 1 else np.zeros(n),
        "gripper_ambiguity": -np.abs(x2[:, :, 6]).mean(1),
        "D_reduced2": l1(x2, f), "D_reduced3": l1(x3, f), "D_reduced4": l1(x4, f), "D_trunc4": l1(t4, f),
        "D_altnoise": l1(alt, f), "D_reduced2_motion": np.abs(x2 - f)[:, :, :6].mean((1, 2)),
        "D_reduced2_gripper": np.abs(x2 - f)[:, :, 6].mean(1), "D_altnoise_motion": np.abs(alt - f)[:, :, :6].mean((1, 2)),
        "gripper_sign_flip": (np.sign(x2[:, :, 6]) != np.sign(f[:, :, 6])).any(1).astype(float),
        "gripper_sign_flip_altnoise": (np.sign(alt[:, :, 6]) != np.sign(f[:, :, 6])).any(1).astype(float),
    }
    return t


def table(rows, stage):
    ts = [episode_table(r, stage) for r in sorted(rows, key=lambda r: r["placement"])]
    return {k: np.concatenate([t[k] for t in ts]) for k in ts[0]}


class Clusters:
    """Placement bootstrap: resample whole episodes."""

    def __init__(self, placement, seed=SEED):
        self.idx = [np.flatnonzero(placement == p) for p in np.unique(placement)]
        self.rng = np.random.default_rng(seed)

    def draws(self, n=BOOT):
        for _ in range(n):
            yield np.concatenate([self.idx[i] for i in self.rng.integers(0, len(self.idx), len(self.idx))])


def ci(v):
    return np.nanpercentile(v, [2.5, 97.5]).tolist()


def oriented(s, y, sign):
    return auc(sign * s, y)


def signal_analysis(T, target):
    d = T[target]
    y = d >= np.quantile(d, 0.75)
    prog = T["elapsed_steps"]
    names = list(SIGNALS)
    draws = list(Clusters(T["placement"]).draws())
    out = {"n_chunks": len(d), "n_placements": len(np.unique(T["placement"])), "label_threshold": float(np.quantile(d, 0.75)), "signals": {}}
    for s in names + ["elapsed_steps"]:
        b = [auc(T[s][i], y[i]) for i in draws]
        # within-progress association: average AUC inside elapsed-time bins
        bins = [(prog >= lo) & (prog < lo + 100) for lo in range(0, 520, 100)]
        w = [(auc(T[s][m], y[m]), m.sum()) for m in bins if 0 < y[m].sum() < m.sum()]
        out["signals"][s] = {"auc": auc(T[s], y), "auc95": ci(b), "spearman": spearman(T[s], d),
                             "auc_within_progress_bins": float(np.average([a for a, _ in w], weights=[n for _, n in w])) if w else None}
    # cross-fitting: pick on one half of placements, score on the other. "registered": positive sign only. "free_sign": either sign.
    fold = T["placement"] % 2
    for mode in ("registered", "free_sign"):
        picks, score, pscore = {}, np.zeros(len(d)), np.zeros(len(d))
        for f in (0, 1):
            tr, te = fold != f, fold == f
            ytr = d[tr] >= np.quantile(d[tr], 0.75)
            cand = [(auc(T[s][tr], ytr), s, 1) for s in names]
            if mode == "free_sign":
                cand += [(1 - a, s, -1) for a, s, _ in cand]
            _, s, sg = max(cand)
            picks[f"test_fold_{f}"] = [s, sg]
            psg = 1 if auc(prog[tr], ytr) >= 0.5 else -1
            # rank within the training distribution so the two folds share a scale
            rank = lambda v, ref: np.searchsorted(np.sort(ref), v) / len(ref)  # noqa: E731
            score[te], pscore[te] = rank(sg * T[s][te], sg * T[s][tr]), rank(psg * prog[te], psg * prog[tr])
        b = np.array([(auc(score[i], y[i]), auc(pscore[i], y[i])) for i in draws])
        out[f"crossfit_{mode}"] = {"picked": picks, "auc": auc(score, y), "auc95": ci(b[:, 0]), "progress_auc": auc(pscore, y),
                                   "progress_auc95": ci(b[:, 1]), "auc_minus_progress": auc(score, y) - auc(pscore, y),
                                   "auc_minus_progress95": ci(b[:, 0] - b[:, 1])}
        out[f"_score_{mode}"], out["_pscore"] = score, pscore
    return out


def allocation(T, score, pscore, lat):
    """Mean action error when a fraction q of chunks is escalated from reduced2 to reduced4 (2 + 3q NFE)."""
    lo, hi = T["D_reduced2"].astype(float), T["D_reduced4"].astype(float)  # float64: float32 cumsums miss the q=1 endpoint
    qs = np.linspace(0, 1, 101)

    def curve(rank, d2=lo, d4=hi):
        gain = (d2 - d4)[np.argsort(-rank, kind="stable")]
        cum = np.r_[0, np.cumsum(gain)]
        return d2.mean() - np.interp(qs * len(d2), np.arange(len(d2) + 1), cum) / len(d2)
    curves = {"signal": curve(score), "progress": curve(pscore), "oracle": curve(lo - hi), "random": lo.mean() - qs * (lo - hi).mean()}
    uniform = {"2": float(lo.mean()), "3": float(T["D_reduced3"].mean()), "4": float(hi.mean())}
    per_nfe, enc = lat
    res = {"fraction": qs.tolist(), "nfe": (2 + 3 * qs).tolist(), "curves": {k: v.tolist() for k, v in curves.items()}, "uniform_error": uniform, "at_target_error": {}}
    for k in ("3", "4"):
        tgt, r = uniform[k], {}
        for name, c in curves.items():
            if c.min() > tgt + 1e-9:
                r[name] = None
                continue
            nfe = float(2 + 3 * qs[np.flatnonzero(c <= tgt + 1e-9)[0]])
            base = enc + int(k) * per_nfe
            r[name] = {"nfe": nfe, "saving_pct_of_inference": 100 * (int(k) - nfe) * per_nfe / base}
        res["at_target_error"][f"reduced{k}"] = r
    # post-hoc bound: perfect foresight with no wasted evaluation (chooses 2 or 4 NFE before starting, 2 + 2q)
    for k in ("3", "4"):
        q = qs[np.flatnonzero(curves["oracle"] <= uniform[k] + 1e-9)[0]]
        nfe = float(2 + 2 * q)
        res["at_target_error"][f"reduced{k}"]["oracle_no_waste_posthoc"] = {"nfe": nfe, "saving_pct_of_inference": 100 * (int(k) - nfe) * per_nfe / (enc + int(k) * per_nfe),
                                                                           "saving_pct_of_decode": 100 * (int(k) - nfe) / int(k)}
    # ceiling: even a zero-cost perfect policy cannot spend less than 2 NFE
    res["max_saving_pct"] = {f"reduced{k}_to_2NFE": 100 * (k - 2) * per_nfe / (enc + k * per_nfe) for k in (3, 4, 10)}
    return res


def main():
    prim, sec = load("validation_primary.jsonl"), load("validation_secondary.jsonl")
    rows = prim + sec
    arms = {c: {r["placement"]: r for r in rows if r["condition"] == c} for c in ("full", "reduced4", "reduced2", "trunc4")}
    arms = {c: v for c, v in arms.items() if v}
    P = sorted(arms["full"])
    S = {"n_placements": len(P), "checks": {
        "all_arms_same_placements": all(sorted(v) == P for v in arms.values()),
        "initial_images_matched": all(len({v[p]["initial_observation_sha256"] for v in arms.values()}) == 1 for p in P),
        "frozen_weights_ok": all(r["frozen_hash_ok"] for r in rows),
        "nfe_as_designed": all({x["nfe"] for r in v.values() for x in r["chunks"]} == {10 if c == "full" else int(c[-1])} for c, v in arms.items()),
        "shadow_matches_executed_maxabs": max(x["shadow_repeat_maxabs"] for r in rows for x in r["chunks"]),
        "diagnostic_files_match_sha": None}}
    import hashlib
    S["checks"]["diagnostic_files_match_sha"] = all(
        hashlib.sha256((RAW / st / r["diagnostics"]).read_bytes()).hexdigest() == r["diagnostics_sha256"]
        for st, rs in (("primary", prim), ("secondary", sec)) for r in rs)

    S["arms"] = {}
    for c, v in arms.items():
        ch = [x for r in v.values() for x in r["chunks"]]
        dec, enc = np.array([x["decode_ms"] for x in ch]), np.array([x["encode_ms"] for x in ch])
        k = sum(r["success"] for r in v.values())
        S["arms"][c] = {"success": k, "n": len(v), "rate": k / len(v), "wilson95": wilson(k, len(v)), "nfe_per_chunk": ch[0]["nfe"],
                        "decode_ms_median": float(np.median(dec)), "encode_ms_median": float(np.median(enc)),
                        "infer_ms_median": float(np.median(dec + enc)), "infer_ms_mean": float((dec + enc).mean()),
                        "infer_ms_p95": float(np.percentile(dec + enc, 95)), "steps_mean": float(np.mean([r["steps"] for r in v.values()])),
                        "infer_s_per_episode": float(np.mean([r["encode_s"] + r["decode_s"] for r in v.values()])),
                        "nfe_per_episode": float(np.mean([r["nfe_total"] for r in v.values()])),
                        "peak_mps_driver_gb": max(r["peak_mps_driver_gb"] for r in v.values())}
    rng = np.random.default_rng(SEED)
    ok = {c: np.array([v[p]["success"] for p in P]) for c, v in arms.items()}
    S["contrasts"] = {}
    for c in [x for x in arms if x != "full"]:
        q = contrast(ok[c], ok["full"], rng)
        q["lost_placements"] = [p for p, a, b in zip(P, ok[c], ok["full"]) if b and not a]
        q["gained_placements"] = [p for p, a, b in zip(P, ok[c], ok["full"]) if a and not b]
        # paired latency saving: median over placements of each episode's mean per-chunk inference time
        m = lambda r: 1e3 * (r["encode_s"] + r["decode_s"]) / r["n_chunks"]  # noqa: E731
        sv = np.array([1 - m(arms[c][p]) / m(arms["full"][p]) for p in P])
        bt = np.median(sv[rng.integers(0, len(sv), (10000, len(sv)))], axis=1)
        q["inference_saving_median"], q["inference_saving95"] = float(np.median(sv)), np.percentile(bt, [2.5, 97.5]).tolist()
        S["contrasts"][c] = q
    ps = sorted((S["contrasts"][c]["mcnemar_p"], c) for c in ("reduced2", "reduced4"))
    S["contrasts"][ps[0][1]]["holm_p"] = min(1.0, 2 * ps[0][0])
    S["contrasts"][ps[1][1]]["holm_p"] = max(min(1.0, 2 * ps[0][0]), ps[1][0])
    with (RES / "paired_outcomes.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["placement"] + [f"{c}_{k}" for c in arms for k in ("success", "steps")] + ["changed_vs_full"])
        for i, p in enumerate(P):
            w.writerow([p] + [z for c in arms for z in (int(ok[c][i]), arms[c][p]["steps"])]
                       + [" ".join(f"{c}:{'gained' if ok[c][i] else 'lost'}" for c in arms if ok[c][i] != ok["full"][i])])

    # ---- phase B ----
    tabs = {c: table([r for r in prim if r["condition"] == c], "primary") for c in ("reduced2", "reduced4", "full")}
    with (RES / "chunk_diagnostics.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        keys = list(tabs["full"])
        w.writerow(["visited_by"] + keys)
        for c, T in tabs.items():
            for row in zip(*[T[k] for k in keys]):
                w.writerow([c] + [f"{x:.5g}" if isinstance(x, np.floating) else int(x) for x in row])
    per_nfe = (S["arms"]["full"]["decode_ms_median"] - S["arms"]["reduced2"]["decode_ms_median"]) / 8
    enc = S["arms"]["full"]["encode_ms_median"] + S["arms"]["full"]["decode_ms_median"] - 10 * per_nfe
    S["latency_model"] = {"ms_per_nfe": per_nfe, "fixed_ms": enc}
    S["agreement"] = {c: {k: {"mean": float(T[k].mean()), "median": float(np.median(T[k])), "p90": float(np.percentile(T[k], 90))}
                          for k in T if k.startswith("D_") or k.startswith("gripper_sign")} for c, T in tabs.items()}
    for c, T in tabs.items():
        for k in ("D_reduced2", "D_reduced4"):
            S["agreement"][c][k]["share_of_chunks_below_altnoise"] = float((T[k] < T["D_altnoise"]).mean())
    S["signals"], S["allocation"] = {}, {}
    for visited, target in (("reduced2", "D_reduced2"), ("full", "D_reduced2"), ("reduced4", "D_reduced4"), ("full", "D_reduced4")):
        a = signal_analysis(tabs[visited], target)
        sc, psc = {m: a.pop(f"_score_{m}") for m in ("registered", "free_sign")}, a.pop("_pscore")
        S["signals"][f"{target}|visited_by_{visited}"] = a
        if target == "D_reduced2":
            S["allocation"][f"visited_by_{visited}"] = allocation(tabs[visited], sc["registered"], psc, (per_nfe, enc))
    # ---- locked decision rule ----
    cf = {k: a["crossfit_registered"] for k, a in S["signals"].items()}
    sav = {v: {k: a["at_target_error"][k]["signal"]["saving_pct_of_inference"] for k in ("reduced3", "reduced4")} for v, a in S["allocation"].items()}
    crit = {"success_headroom": any(S["contrasts"][c]["newcombe95"][1] < 0 for c in ("reduced2", "reduced4")),
            "predictability": all(a["auc"] >= .7 and a["auc95"][0] > .6 and a["auc_minus_progress95"][0] > 0 for a in cf.values()),
            "compute_headroom": all(max(v.values()) >= 5 for v in sav.values())}
    S["decision"] = {"criteria": crit, "signal_saving_pct": sav, "learned_stopping_policy": "GO" if all(crit.values()) else "NO-GO",
                     "noninferior_at_10_points": {c: S["contrasts"][c]["newcombe95"][0] > -.1 for c in S["contrasts"]}}
    # does action disagreement relate to outcome change? (full-visited states; per-placement mean over the shared first 25 chunks)
    S["disagreement_vs_outcome"] = {}
    T = tabs["full"]
    for c in ("reduced2", "reduced4"):
        dm = np.array([T[f"D_{c}"][(T["placement"] == p) & (T["chunk"] < 25)].mean() for p in P])
        flip = ok[c] != ok["full"]
        S["disagreement_vs_outcome"][c] = {"n_flipped": int(flip.sum()), "mean_D_flipped": float(dm[flip].mean()) if flip.any() else None,
                                           "mean_D_same": float(dm[~flip].mean()), "auc_flip": auc(dm, flip)}
    (RES / "validation_summary.json").write_text(json.dumps(S, indent=1))
    return S


if __name__ == "__main__":
    s = main()
    print(json.dumps({k: s[k] for k in ("checks", "arms", "contrasts", "latency_model", "agreement", "disagreement_vs_outcome", "decision")}, indent=1))
    for k, a in s["signals"].items():
        print("\n", k, a["n_chunks"], "chunks; threshold", round(a["label_threshold"], 4))
        for n, q in a["signals"].items():
            print(f"  {n:26s} AUC {q['auc']:.3f} [{q['auc95'][0]:.3f},{q['auc95'][1]:.3f}] rho {q['spearman']:+.2f} within-progress {q['auc_within_progress_bins']:.3f}")
        for m in ("registered", "free_sign"):
            print("  crossfit", m, json.dumps(a[f"crossfit_{m}"]))
    for k, a in s["allocation"].items():
        print(k, a["uniform_error"], json.dumps(a["at_target_error"]), a["max_saving_pct"])
