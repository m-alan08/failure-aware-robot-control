"""Adaptive early-stopping study (preliminary, inference-only) for frozen SmolVLA on LIBERO.

Reuses the Phase 6B rollout stack read-only (failure-conditioned-vla/research/phase6b/scripts/common6b.py):
same pinned checkpoint (phase2/checkpoint, weight SHA asserted), same prefix-KV encode, same unnormalizer,
same env-server containers. Nothing under failure-conditioned-vla is written.

SmolVLA convention (NOISE_AT_ONE): x_t = t*eps + (1-t)*a, Euler x <- x - dt*v from t=1 to t=0.
Baseline: 10 uniform steps (dt=0.1), 10 NFE. Endpoint (clean-action) prediction at x_t: a_hat = x_t - t*v.

Conditions
  full            : 10 Euler steps, 10 NFE (baseline; checked bit-identical to stock predict_action_chunk)
  trunc{k}        : run the first k of the baseline's 10 steps (same t grid, same dt=0.1); stop after the k-th
                    velocity evaluation and return the endpoint extrapolation a_hat = x_{t_{k-1}} - t_{k-1} v_{k-1}
                    (equivalently: k-1 baseline Euler steps then one jump of size t_{k-1} to t=0). k NFE.
  reduced{k}      : k uniform Euler steps over the full interval [1,0] (dt=1/k). k NFE.
k in {2,4,6,8} -> ~20/40/60/80% of the original trajectory.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

FCVLA = Path.home() / "Documents/failure-conditioned-vla/research"
sys.path.insert(0, str(FCVLA / "phase6b/scripts"))
import common6b as C  # noqa: E402

OUT = Path(__file__).resolve().parent
KS = (2, 4, 6, 8)
CONDITIONS = ["full"] + [f"trunc{k}" for k in KS] + [f"reduced{k}" for k in KS]
MAX_STEPS = {"libero_10": 520, "libero_spatial": 220, "libero_object": 280, "libero_goal": 300}  # LIBERO/lerobot defaults
EXEC = 10


class NFECounter:
    def __init__(self, model):
        self.n = 0
        self._orig = model.denoise_step
        model.denoise_step = self._wrap

    def _wrap(self, *a, **kw):
        self.n += 1
        return self._orig(*a, **kw)


def velocity(model, ppm, kv, x, t):
    tt = torch.full((x.shape[0],), t, device=x.device, dtype=torch.float32)
    return model.denoise_step(prefix_pad_masks=ppm, past_key_values=kv, x_t=x, timestep=tt)


def endpoint_rows(a):
    return a[0, :EXEC, :7].float()


@torch.no_grad()
def sample(model, ppm, kv, eps, cond):
    """Returns final x0 (1,50,32) and the per-NFE endpoint predictions (executed rows, 7 dims)."""
    if cond == "full":
        n_steps, n_eval, dt = 10, 10, 0.1
    elif cond.startswith("trunc"):
        n_steps, n_eval, dt = 10, int(cond[5:]), 0.1
    elif cond.startswith("reduced"):
        n_steps = n_eval = int(cond[7:]); dt = 1.0 / n_steps
    else:
        raise ValueError(cond)
    x, hats = eps, []
    for i in range(n_eval):
        t = round(1.0 - i * dt, 10)
        v = velocity(model, ppm, kv, x, t)
        hat = x - t * v
        hats.append(endpoint_rows(hat))
        if i == n_eval - 1 and n_eval < n_steps:  # truncation: return extrapolated endpoint
            return hat, hats
        x = x - dt * v
    return x, hats


def hat_stats(hats, x0):
    final = endpoint_rows(x0)
    to_final = [float((h - final).abs().mean()) for h in hats]
    step_change = [float((hats[i] - hats[i - 1]).abs().mean()) for i in range(1, len(hats))]
    return {"hat_to_final_l1": [round(v, 6) for v in to_final], "hat_step_change_l1": [round(v, 6) for v in step_change]}


def sync():
    torch.mps.synchronize()


def run_episode(stack, env, nfe, *, suite, task_id, placement, cond, noise_seed):
    t0 = time.time()
    obs, _ = env.reset(seed=placement)
    instr = env.call("task_description")[0]
    start_hash = hashlib.sha256(obs["observation.images.image"].tobytes()).hexdigest()
    rng = np.random.default_rng(noise_seed * 1000003 + placement)  # identical eps sequence across conditions until divergence
    stack.policy.reset()
    steps, success, done, cut = 0, False, False, False
    chunks, peak_drv, peak_cur = [], 0.0, 0.0
    tm = {"encode_s": 0.0, "decode_s": 0.0, "env_s": 0.0}
    max_steps = MAX_STEPS[suite]
    while steps < max_steps:
        sync(); t = time.perf_counter()
        ppm, kv, _ = stack.encode(obs, instr)
        sync(); enc = time.perf_counter() - t
        eps = torch.from_numpy(rng.standard_normal((1, 50, 32)).astype(np.float32)).to("mps")
        n0 = nfe.n
        sync(); t = time.perf_counter()
        x0, hats = sample(stack.model, ppm, kv, eps, cond)
        actions = stack.to_env(x0)  # asserts shape + finite; includes the .cpu() sync
        dec = time.perf_counter() - t
        n_used = nfe.n - n0
        tm["encode_s"] += enc; tm["decode_s"] += dec
        peak_drv = max(peak_drv, torch.mps.driver_allocated_memory() / 1e9)
        peak_cur = max(peak_cur, torch.mps.current_allocated_memory() / 1e9)
        n = min(EXEC, max_steps - steps)
        executed = 0
        for j in range(n):
            t = time.perf_counter()
            obs, reward, terminal, truncated, info = env.step(actions[:, j])
            tm["env_s"] += time.perf_counter() - t
            steps += 1; executed += 1
            success = bool(info["is_success"][0])
            done = bool(terminal[0]) or success
            cut = bool(truncated[0]) or (steps >= max_steps and not done)
            if done or cut:
                break
        a_exec = actions[0, :executed]
        chunks.append({"steps": steps, "nfe": n_used, "encode_ms": round(enc * 1e3, 2), "decode_ms": round(dec * 1e3, 2),
                       "action_abs_max": float(np.abs(a_exec).max()), "gripper_mean": float(a_exec[:, 6].mean()),
                       **hat_stats(hats, x0)})
        if done or cut:
            break
    return {"suite": suite, "task_id": task_id, "placement": placement, "condition": cond, "noise_seed": noise_seed,
            "instruction": instr, "initial_observation_sha256": start_hash, "success": success, "steps": steps,
            "terminated": done, "truncated": cut, "n_chunks": len(chunks), "nfe_total": sum(c["nfe"] for c in chunks),
            "nfe_per_chunk": sorted({c["nfe"] for c in chunks}), "wall_s": round(time.time() - t0, 2),
            **{k: round(v, 3) for k, v in tm.items()},
            "decode_ms_per_chunk_mean": round(float(np.mean([c["decode_ms"] for c in chunks])), 2),
            "encode_ms_per_chunk_mean": round(float(np.mean([c["encode_ms"] for c in chunks])), 2),
            "peak_mps_driver_gb": round(peak_drv, 3), "peak_mps_current_gb": round(peak_cur, 3),
            "host_rss_gb": round(psutil.Process().memory_info().rss / 1e9, 3), "chunks": chunks,
            "frozen_hash_ok": None}


def self_checks(stack, env, nfe):
    """Solver-correctness checks on one real observation: full == stock sampling; trunc10/reduced10 == full;
    NFE counts; truncation's first k-1 steps identical to the baseline's."""
    obs, _ = env.reset(seed=599999)
    instr = env.call("task_description")[0]
    eps = torch.from_numpy(np.random.default_rng(1).standard_normal((1, 50, 32)).astype(np.float32)).to("mps")
    from lerobot.envs.utils import prepare_canonical_observation
    stack.policy.reset()
    with torch.inference_mode():
        b = prepare_canonical_observation(obs); b["task"] = [instr]
        stock = stack.policy.predict_action_chunk(stack.pre(b), noise=eps)
    stack.policy.reset()
    ppm, kv, _ = stack.encode(obs, instr)
    out = {}
    x_full, hats_full = sample(stack.model, ppm, kv, eps, "full")
    out["full_vs_stock_maxabs"] = float((x_full[:, :, :7] - stock).abs().max())
    for k in KS:
        for kind in ("trunc", "reduced"):
            n0 = nfe.n
            x, hats = sample(stack.model, ppm, kv, eps, f"{kind}{k}")
            out[f"{kind}{k}_nfe"] = nfe.n - n0
            out[f"{kind}{k}_vs_full_exec_l1"] = float((endpoint_rows(x) - endpoint_rows(x_full)).abs().mean())
            a = stack.to_env(x)
            out[f"{kind}{k}_valid"] = bool(np.isfinite(a).all())
            if kind == "trunc":  # trunc_k endpoint must equal the baseline's k-th endpoint prediction
                out[f"trunc{k}_equals_full_hat{k}"] = float((endpoint_rows(x) - hats_full[k - 1]).abs().max())
    out["full_hat_to_final_l1"] = hat_stats(hats_full, x_full)["hat_to_final_l1"]
    stack.policy.reset()
    ok = (out["full_vs_stock_maxabs"] <= 1e-5 and all(out[f"{c}{k}_nfe"] == k for k in KS for c in ("trunc", "reduced"))
          and all(out[f"trunc{k}_equals_full_hat{k}"] <= 1e-5 for k in KS))
    out["ok"] = bool(ok)
    return out


def done_keys(path):
    if not path.exists():
        return set()
    return {(r["suite"], r["task_id"], r["placement"], r["condition"]) for r in map(json.loads, path.read_text().splitlines()) if r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tasks", required=True, help="suite/id,suite/id")
    ap.add_argument("--placements", required=True, help="start:count")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--noise-seed", type=int, default=8701)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    a = ap.parse_args()
    out = OUT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    s0, cnt = map(int, a.placements.split(":"))
    tasks = [(t.split("/")[0], int(t.split("/")[1])) for t in a.tasks.split(",")]
    conds = a.conditions.split(",")
    jobs = [(su, ti, p, c) for (su, ti) in tasks for p in range(s0, s0 + cnt) for c in conds]
    jobs = [j for i, j in enumerate(jobs) if i % a.nworkers == a.worker]

    stack = C.Stack6B(a.port)
    nfe = NFECounter(stack.model)
    print(f"[w{a.worker}] model loaded, weight sha {stack.weight_sha[:12]}, base hash {stack.base_hash0[:12]}", flush=True)
    for su, ti in tasks:
        env = C.c46.Stack.env(stack, su, ti)
        if a.worker == 0 and su == tasks[0][0] and ti == tasks[0][1]:
            chk = self_checks(stack, env, nfe)
            chk.update(port=a.port, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
            C.append_jsonl(out.with_name(out.stem + "_selfcheck.jsonl"), chk)
            print(f"[w{a.worker}] self-check: {json.dumps(chk)}", flush=True)
            assert chk["ok"], "solver self-check failed"
        for (su2, ti2, p, c) in jobs:
            if (su2, ti2) != (su, ti) or (su, ti, p, c) in done_keys(out):
                continue
            r = run_episode(stack, env, nfe, suite=su, task_id=ti, placement=p, cond=c, noise_seed=a.noise_seed)
            r["frozen_hash_ok"] = stack.base_hash() == stack.base_hash0
            r["worker"], r["port"] = a.worker, a.port
            C.append_jsonl(out, r)
            print(f"[w{a.worker}] {su}/{ti} p={p} {c}: success={r['success']} steps={r['steps']} nfe={r['nfe_total']} "
                  f"dec={r['decode_ms_per_chunk_mean']}ms enc={r['encode_ms_per_chunk_mean']}ms wall={r['wall_s']}s "
                  f"peak={r['peak_mps_driver_gb']}GB", flush=True)
        env.close()


if __name__ == "__main__":
    main()
