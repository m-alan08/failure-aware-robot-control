"""Phase A/B runner: matched-placement validation plus off-the-clock denoising diagnostics.

Imports the pilot solver (es_bench.sample) unchanged. For every executed chunk, after the timed decode and
before stepping the simulator, a *shadow* pass decodes the same observation with the same noise at several
budgets. Shadow work is excluded from latency and NFE, and never influences the executed action. It is the
same work in every condition. Full-budget shadow outputs are offline labels only.

Episodes go to an append-only JSONL (resumable); per-chunk arrays go to raw_diagnostics/<tag>/*.npz.
Condition order is rotated by placement so slow drift in machine load does not favour one condition.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import es_bench as B

C = B.C
SHADOW = ("full", "reduced2", "reduced3", "reduced4", "trunc4")


class HiddenTap:
    """Mean-pooled action-expert output over the executed rows (input of action_out_proj), per evaluation."""

    def __init__(self, model):
        self.on, self.rows = False, []
        model.action_out_proj.register_forward_pre_hook(self._hook)

    def _hook(self, _mod, args):
        if self.on:
            self.rows.append(args[0][0, :B.EXEC].float().mean(0))


class VelocityTap:
    """Records full-chunk velocity for each evaluation while on."""

    def __init__(self, model):
        self.on, self.v = False, []
        inner = model.denoise_step

        def wrapped(*a, **kw):
            v = inner(*a, **kw)
            if self.on:
                self.v.append(v[0].float())
            return v
        model.denoise_step = wrapped


@torch.no_grad()
def shadow(stack, ppm, kv, eps, eps2, htap, vtap):
    out = {"eps": eps[0, :B.EXEC, :7]}
    for c in SHADOW:
        htap.rows, vtap.v = [], []
        htap.on = vtap.on = True
        x0, _ = B.sample(stack.model, ppm, kv, eps, c)
        htap.on = vtap.on = False
        v = torch.stack(vtap.v)
        out[f"{c}_x0"] = x0[0, :, :7].float()
        out[f"{c}_v"] = v[:, :B.EXEC, :7]
        out[f"{c}_vnorm_all"] = v.flatten(1).norm(dim=1)
        out[f"{c}_hidden"] = torch.stack(htap.rows)
    x0, _ = B.sample(stack.model, ppm, kv, eps2, "full")  # same state, different noise: reference disagreement
    out["full_altnoise_x0"] = x0[0, :, :7].float()
    return {k: t.cpu().numpy().astype(np.float32) for k, t in out.items()}


def run_episode(stack, env, nfe, htap, vtap, *, suite, task_id, placement, cond, noise_seed, diag_dir):
    t0 = time.time()
    obs, _ = env.reset(seed=placement)
    instr = env.call("task_description")[0]
    start_hash = hashlib.sha256(obs["observation.images.image"].tobytes()).hexdigest()
    rng = np.random.default_rng(noise_seed * 1000003 + placement)
    rng2 = np.random.default_rng([noise_seed, placement, 2])
    stack.policy.reset()
    steps, success, done, cut = 0, False, False, False
    chunks, diags, peak = [], [], 0.0
    max_steps = B.MAX_STEPS[suite]
    env_s = shadow_s = 0.0
    while steps < max_steps:
        B.sync(); t = time.perf_counter()
        ppm, kv, feat = stack.encode(obs, instr)
        B.sync(); enc = time.perf_counter() - t
        eps = torch.from_numpy(rng.standard_normal((1, 50, 32)).astype(np.float32)).to("mps")
        eps2 = torch.from_numpy(rng2.standard_normal((1, 50, 32)).astype(np.float32)).to("mps")
        n0 = nfe.n
        B.sync(); t = time.perf_counter()
        x0, _ = B.sample(stack.model, ppm, kv, eps, cond)
        actions = stack.to_env(x0)
        dec = time.perf_counter() - t
        n_used = nfe.n - n0
        peak = max(peak, torch.mps.driver_allocated_memory() / 1e9)
        t = time.perf_counter()
        d = shadow(stack, ppm, kv, eps, eps2, htap, vtap)
        d["executed_x0"] = x0[0, :, :7].float().cpu().numpy()
        d["vlm_feat"] = feat.astype(np.float32)
        d["state"] = np.asarray(obs["observation.state"][0], np.float32)
        d["start_step"] = np.int32(steps)
        repeat_err = float(np.abs(d["executed_x0"] - d[f"{cond}_x0"]).max())
        shadow_s += time.perf_counter() - t
        start, executed = steps, 0
        for j in range(min(B.EXEC, max_steps - steps)):
            t = time.perf_counter()
            obs, _r, terminal, truncated, info = env.step(actions[:, j])
            env_s += time.perf_counter() - t
            steps += 1; executed += 1
            success = bool(info["is_success"][0])
            done = bool(terminal[0]) or success
            cut = bool(truncated[0]) or (steps >= max_steps and not done)
            if done or cut:
                break
        diags.append(d)
        chunks.append({"start": start, "executed": executed, "nfe": n_used, "encode_ms": round(enc * 1e3, 2),
                       "decode_ms": round(dec * 1e3, 2), "shadow_repeat_maxabs": repeat_err,
                       "action_abs_max": float(np.abs(actions[0, :executed]).max())})
        if done or cut:
            break
    diag_dir.mkdir(parents=True, exist_ok=True)
    npz = diag_dir / f"{suite}_{task_id}_p{placement}_{cond}.npz"
    np.savez_compressed(npz, **{k: np.stack([d[k] for d in diags]) for k in diags[0]})
    return {"suite": suite, "task_id": task_id, "placement": placement, "condition": cond, "noise_seed": noise_seed,
            "instruction": instr, "initial_observation_sha256": start_hash, "success": success, "steps": steps,
            "terminated": done, "truncated": cut, "n_chunks": len(chunks), "nfe_total": sum(c["nfe"] for c in chunks),
            "encode_s": round(sum(c["encode_ms"] for c in chunks) / 1e3, 3),
            "decode_s": round(sum(c["decode_ms"] for c in chunks) / 1e3, 3),
            "env_s": round(env_s, 2), "shadow_s": round(shadow_s, 2), "wall_s": round(time.time() - t0, 2),
            "peak_mps_driver_gb": round(peak, 3), "diagnostics": npz.name,
            "diagnostics_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(), "chunks": chunks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True, help="stage name in the config")
    a = ap.parse_args()
    raw_cfg = Path(a.config).read_bytes()
    cfg = json.loads(raw_cfg)
    st = {**cfg["run"], **cfg["stages"][a.stage]}
    out = B.OUT / st["out"]
    suite, task_id = st["suite"], st["task_id"]
    stack = C.Stack6B(st["port"])
    nfe = B.NFECounter(stack.model)
    vtap, htap = VelocityTap(stack.model), HiddenTap(stack.model)
    env = C.c46.Stack.env(stack, suite, task_id)
    chk = B.self_checks(stack, env, nfe)
    chk.update(stage=a.stage, config_sha256=hashlib.sha256(raw_cfg).hexdigest(), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    C.append_jsonl(out.with_name(out.stem + "_selfcheck.jsonl"), chk)
    assert chk["ok"], chk
    finished = B.done_keys(out)
    conds = st["conditions"]
    for i in range(st["n_placements"]):
        p = st["first_placement"] + i
        for c in conds[i % len(conds):] + conds[:i % len(conds)]:
            if (suite, task_id, p, c) in finished:
                continue
            r = run_episode(stack, env, nfe, htap, vtap, suite=suite, task_id=task_id, placement=p, cond=c,
                            noise_seed=st["noise_seed"], diag_dir=B.OUT / "raw_diagnostics" / a.stage)
            r["frozen_hash_ok"] = stack.base_hash() == stack.base_hash0
            assert r["frozen_hash_ok"]
            r["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            C.append_jsonl(out, r)
            print(f"{r['finished_at']} p={p} {c}: success={r['success']} steps={r['steps']} nfe={r['nfe_total']} "
                  f"dec={1e3 * r['decode_s'] / r['n_chunks']:.1f}ms enc={1e3 * r['encode_s'] / r['n_chunks']:.0f}ms "
                  f"shadow={r['shadow_s']}s wall={r['wall_s']}s rep={max(x['shadow_repeat_maxabs'] for x in r['chunks']):.1e}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
