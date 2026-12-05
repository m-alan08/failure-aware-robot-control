"""Bounded engineering checks and read-only recovery of archived point estimates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from farc.portfolio.assets import ROOT, digest
from farc.portfolio.simulation import Runtime, development_seed, parity

KEYS = ["policy_seed", "condition", "episode_seed"]


def validate_pairs(frame: pd.DataFrame, config: dict[str, Any]) -> None:
    expected = {
        (p, c, s, m)
        for p in config["policy_seeds"]
        for c in config["conditions"]
        for s in config["episode_seeds"]
        for m in config["modes"]
    }
    columns = KEYS + ["mode"]
    if (
        frame.duplicated(columns).any()
        or frame[columns + ["success", "final_distance_m"]].isna().any().any()
    ):
        raise ValueError("duplicate or missing evaluation rows")
    if set(frame[columns].itertuples(index=False, name=None)) != expected:
        raise ValueError("incomplete paired evaluation")
    if (frame.groupby(KEYS)["initial_state_sha256"].nunique() != 1).any():
        raise ValueError("unmatched initial states")


def contrasts(frame: pd.DataFrame, config: dict[str, Any]) -> list[dict[str, Any]]:
    results = []
    for scope, group in [("all", frame), *((c, f) for c, f in frame.groupby("condition"))]:
        pivot = group.pivot(index=KEYS, columns="mode", values="success")
        for a, b in [("candidate_c", "base"), ("contact", "base"), ("candidate_c", "contact")]:
            difference = pivot[a].astype(int) - pivot[b].astype(int)
            # Cluster by episode seed, carrying all policies/conditions of each seed together.
            clusters = difference.groupby(level="episode_seed").agg(["sum", "count"])
            rng = np.random.default_rng(config["bootstrap_seed"])
            indices = rng.integers(0, len(clusters), (config["bootstrap_resamples"], len(clusters)))
            samples = clusters["sum"].to_numpy()[indices].sum(1) / clusters["count"].to_numpy()[
                indices
            ].sum(1)
            results.append(
                {
                    "scope": scope,
                    "contrast": f"{a} - {b}",
                    "pairs": len(difference),
                    "difference_points": float(difference.mean() * 100),
                    "ci95_points": (np.quantile(samples, [0.025, 0.975]) * 100).tolist(),
                    "rescued": int((difference == 1).sum()),
                    "harmed": int((difference == -1).sum()),
                }
            )
    return results


def evaluate(runtime: Runtime, config_path: Path, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    if len(config["episode_seeds"]) * len(config["policy_seeds"]) * len(config["conditions"]) > 120:
        raise ValueError("engineering evaluation exceeds the 120 paired-fixture bound")
    if config["modes"] != ["base", "contact", "candidate_c"]:
        raise ValueError("evaluation requires the three fixed controller modes")
    if len(config["episode_seeds"]) != len(set(config["episode_seeds"])):
        raise ValueError("duplicate episode seeds")
    for seed in config["episode_seeds"]:
        development_seed(seed)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    traces = []
    for seed in config["episode_seeds"]:
        for p in config["policy_seeds"]:
            for cond in config["conditions"]:
                for mode in config["modes"]:
                    record, _ = runtime.rollout(p, seed, cond, mode, config["perturbation_seed"])
                    if config["reference_parity"]:
                        reference, _ = runtime.rollout(
                            p, seed, cond, mode, config["perturbation_seed"], reference=True
                        )
                        parity(record, reference)
                    row = {
                        k: record[k]
                        for k in (
                            *KEYS,
                            "mode",
                            "success",
                            "final_distance_m",
                            "initial_state_sha256",
                        )
                    }
                    row["reference_parity"] = bool(config["reference_parity"])
                    records.append(row)
                    traces.append(record)
    frame = pd.DataFrame(records)
    validate_pairs(frame, config)
    frame.to_csv(output / "episodes.csv", index=False)
    rates = frame.groupby(["condition", "mode"]).agg(
        success_rate=("success", "mean"),
        mean_final_distance_m=("final_distance_m", "mean"),
        episodes=("success", "size"),
    )
    rates.to_csv(output / "rates.csv")
    frame.groupby(["policy_seed", "condition", "mode"]).agg(
        success_rate=("success", "mean"), mean_final_distance_m=("final_distance_m", "mean")
    ).to_csv(output / "per_policy.csv")
    (output / "traces.json").write_text(json.dumps(traces, allow_nan=False))
    report = {
        "evidence_kind": config["evidence_kind"],
        "config_sha256": digest(config_path),
        "episodes": len(frame),
        "reference_episodes": len(frame) if config["reference_parity"] else 0,
        "reference_parity": bool(config["reference_parity"]),
        "contrasts": contrasts(frame, config),
        "config": config,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def archived(data: Path, output: Path) -> list[dict[str, Any]]:
    """Read hash-pinned frozen raw episodes only; never step or write research directories."""
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for phase in ("heldout_confirmation_e_f1", "phase_g4_heldout"):
        source = data / "experiments" / phase / "episodes.csv.gz"
        analysis = json.loads((ROOT / "results" / phase / "analysis.json").read_text())
        if digest(source) != analysis["raw_sha256"]["episodes.csv.gz"]:
            raise ValueError(f"archived raw hash mismatch: {phase}")
        frame = pd.read_csv(source)
        if frame.duplicated(KEYS + ["configuration"]).any() or frame.success.isna().any():
            raise ValueError("invalid archived episode keys or outcomes")
        if phase.startswith("heldout"):
            subset = frame[frame.condition.str.match("C[1-7]_")]
            tests = [
                ("H1", subset, "phase_e_predictor", "base_only", 44.920634920634924),
                ("H2", subset, "contact_learned", "phase_e_predictor", 9.333333333333334),
                ("H3", subset, "contact_learned", "learned_gripper_consistent", 8.682539682539682),
            ]
        else:
            transient = frame[frame.family.isin(["RT", "RI"])]
            persistent = frame[frame.family.isin(["RP", "F-P"])]
            tests = [
                ("P1", transient, "C", "contact_learned", 3.4722222222222223),
                ("P2", persistent, "C", "contact_learned", 0.513888888888889),
                ("P3", transient, "C", "sham_C_cross_yoked", 3.166666666666667),
                ("S1", transient, "C", "base_only", -2.2222222222222223),
                ("S3", persistent, "C", "base_only", 45.04166666666667),
            ]
        for name, subset, a, b, expected in tests:
            pairs = subset.pivot(index=KEYS, columns="configuration", values="success")[[a, b]]
            if pairs.isna().any().any():
                raise ValueError("incomplete archived contrast")
            difference = pairs[a].astype(int) - pairs[b].astype(int)
            effect = float(difference.mean() * 100)
            if not np.isclose(effect, expected, rtol=0, atol=1e-10):
                raise ValueError("canonical point estimate differs")
            results.append(
                {
                    "phase": phase,
                    "test": name,
                    "difference_points": effect,
                    "pairs": len(pairs),
                    "rescued": int((difference == 1).sum()),
                    "harmed": int((difference == -1).sum()),
                    "raw_sha256": digest(source),
                    "evidence_kind": "archived held-out research; read-only point check",
                }
            )
    (output / "point_estimates.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
