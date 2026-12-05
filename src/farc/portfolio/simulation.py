"""Evaluator boundary: schedules and simulator truth never enter Controller."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from farc.adaptation.estimator import ActuatorEstimator, EstimatorConfig
from farc.base_policy.checkpoint import deterministic_policy_function, load_policy
from farc.contact.dynamics import load_dynamics
from farc.contact.episodes import learned_predictor
from farc.delaychange.mechanism import run_episode, sequential
from farc.delaychange.schedule import DelaySchedule, ScheduledDelaySession
from farc.delaychange.stage3 import Latched
from farc.disturbances.config import ConditionSpec, DisturbanceSpec
from farc.disturbances.rollout import FrozenNormalizer, normalizer_digest
from farc.envs.factory import make_env
from farc.portfolio.assets import MODEL_SHA, verify
from farc.portfolio.controller import CONSTANTS, ESTIMATOR, MODES, Controller

CONDITIONS = (
    "nominal",
    "persistent3",
    "changing",
    "intermittent4",
    "noise005",
    "noise01",
    "delay3_noise005",
    "action_noise01",
)


def condition(name: str) -> tuple[ConditionSpec, DelaySchedule]:
    if name not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    pulses: tuple[tuple[int, int | None, int], ...] = ()
    if name in ("persistent3", "delay3_noise005"):
        pulses = ((0, None, 3),)
    elif name == "changing":
        pulses = ((0, 20, 1), (20, None, 4))
    elif name == "intermittent4":
        pulses = ((6, 8, 4), (20, 8, 4), (34, 8, 4))
    extra: tuple[DisturbanceSpec, ...] = ()
    if name in ("noise005", "noise01", "delay3_noise005"):
        extra = (
            DisturbanceSpec(
                "observation_noise", 0.01 if name == "noise01" else 0.005, mask="positions"
            ),
        )
    elif name == "action_noise01":
        extra = (DisturbanceSpec("action_noise", 0.1),)
    return ConditionSpec(name, extra), DelaySchedule(pulses)


def development_seed(seed: int) -> None:
    if not 3_500_000 <= seed < 4_000_000:
        raise ValueError("portfolio simulation accepts development seeds [3500000,4000000) only")


class RecordedSession(ScheduledDelaySession):
    """Evaluator-side capture of the exact existing reference session."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.issued_records: list[np.ndarray] = []
        self.executed_records: list[np.ndarray] = []

    def act(self, command: np.ndarray) -> np.ndarray:
        self.issued_records.append(command.copy())
        executed = super().act(command)
        self.executed_records.append(executed.copy())
        return executed


@dataclass
class Runtime:
    data: Path

    def __post_init__(self) -> None:
        verify(self.data)
        torch.set_num_threads(1)
        self.model = load_dynamics(self.data / "models/contact_predictor/model.pt", MODEL_SHA)
        self.model.net.requires_grad_(False)
        self.policies = {
            seed: load_policy(
                self.data / f"checkpoints/fetch_push_fp32_seed{seed}" / "checkpoint.pt"
            )
            for seed in range(3)
        }

    def weight_digest(self) -> str:
        h = hashlib.sha256()
        for frozen in self.policies.values():
            for tensor in frozen.actor.state_dict().values():
                h.update(tensor.detach().cpu().numpy().tobytes())
            h.update(normalizer_digest(frozen.normalizer).encode())
        for tensor in self.model.net.state_dict().values():
            h.update(tensor.detach().cpu().numpy().tobytes())
        for array in (self.model.x_mean, self.model.x_std, self.model.y_mean, self.model.y_std):
            h.update(array.tobytes())
        return h.hexdigest()

    def rollout(
        self,
        policy_seed: int,
        episode_seed: int,
        name: str,
        mode: str,
        perturbation_seed: int = 20261800,
        *,
        render: bool = False,
        reference: bool = False,
    ) -> tuple[dict[str, Any], np.ndarray | None]:
        development_seed(episode_seed)
        if mode not in MODES or policy_seed not in self.policies:
            raise ValueError("invalid controller mode or policy seed")
        frozen = self.policies[policy_seed]
        policy = deterministic_policy_function(frozen.actor)
        normalizer = FrozenNormalizer(frozen.normalizer)
        predictor = learned_predictor(self.model, move_object=True)
        spec, schedule = condition(name)
        env = make_env(
            frozen.env_config,
            render_mode="rgb_array" if render else None,
            render_width=480,
            render_height=360,
        )
        if render:
            # Camera only: no changes to dynamics, observations, goals or controller inputs.
            cast(Any, env.unwrapped).mujoco_renderer.default_cam_config = {
                "distance": 1.25,
                "azimuth": 132.0,
                "elevation": -30.0,
                "lookat": np.array([1.3, 0.75, 0.45]),
            }
        before_weights = self.weight_digest()
        frames: list[np.ndarray] = []
        try:
            session = RecordedSession(
                env, policy, normalizer, spec, episode_seed, perturbation_seed, schedule
            )
            initial = {k: np.asarray(v).tolist() for k, v in session.observation.items()}
            initial_digest = hashlib.sha256(
                json.dumps(initial, sort_keys=True).encode()
            ).hexdigest()
            rows: list[dict[str, Any]] = []
            if reference:
                ctrl: Any = sequential(CONSTANTS) if mode == "candidate_c" else Latched()
                result = run_episode(
                    session,
                    ActuatorEstimator(EstimatorConfig(**ESTIMATOR)),
                    ctrl,
                    {"learned": predictor},
                    mode="base" if mode == "base" else "normal",
                )
                rows = result["rows"]
            else:
                controller = Controller(mode, policy, normalizer, predictor)
                while not session.done:
                    view = session.observe()
                    assert view.observation is not None
                    output = controller.step(view.observation.copy(), view.goal.copy())
                    t = session.step
                    executed = session.act(output.command)
                    rows.append(
                        {
                            "controller": {
                                "observation": view.observation.tolist(),
                                "goal": view.goal.tolist(),
                                "command": output.command.tolist(),
                                **output.diagnostics,
                            },
                            "evaluator": {
                                "true_delay": schedule.delay_at(t),
                                "executed_action": executed.tolist(),
                                "distance_m": session.final_distance,
                                "success": bool(session.successes[t]),
                            },
                        }
                    )
                    if render:
                        frames.append(np.asarray(env.render(), dtype=np.uint8))
            normalizer.verify()
            if self.weight_digest() != before_weights:
                raise RuntimeError("frozen policy, normalizer or dynamics weights changed")
            record = {
                "policy_seed": policy_seed,
                "episode_seed": episode_seed,
                "condition": name,
                "mode": mode,
                "perturbation_seed": perturbation_seed,
                "initial_state_sha256": initial_digest,
                "initial": initial,
                "success": session.final_success,
                "final_distance_m": session.final_distance,
                "issued_actions": np.asarray(session.issued_records).tolist(),
                "executed_actions": np.asarray(session.executed_records).tolist(),
                "steps": rows,
                "reference": reference,
                "frozen_weights_sha256": before_weights,
            }
            return record, np.stack(frames) if frames else None
        finally:
            env.close()


def parity(actual: dict[str, Any], reference: dict[str, Any]) -> None:
    for key in (
        "initial_state_sha256",
        "success",
        "final_distance_m",
        "issued_actions",
        "executed_actions",
    ):
        if actual[key] != reference[key]:
            raise AssertionError(f"reference parity failed: {key}")
    for a, b in zip(actual["steps"], reference["steps"], strict=True):
        for key in ("delay_used", "active", "alarm", "suspended", "reset_start"):
            # Latched has no reset_start in reference, which uses -1 as a diagnostic sentinel.
            if key == "reset_start" and actual["mode"] != "candidate_c":
                continue
            if a["controller"][key] != b[key]:
                raise AssertionError(f"reference switching parity failed: {key}")


def matched_demo(
    runtime: Runtime,
    policy_seed: int,
    episode_seed: int,
    name: str,
    output: Path,
    *,
    render: bool = False,
    include_contact: bool = False,
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    modes = [
        ("nominal_baseline", "nominal", "base"),
        ("disturbed_baseline", name, "base"),
        ("candidate_c", name, "candidate_c"),
    ]
    if include_contact:
        modes.append(("contact_reference", name, "contact"))
    summaries = []
    for label, cond, mode in modes:
        record, frames = runtime.rollout(policy_seed, episode_seed, cond, mode, render=render)
        record["label"] = label
        (output / f"{label}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        if frames is not None:
            np.savez_compressed(output / f"{label}_frames.npz", frames=frames)
        summaries.append(
            {
                k: record[k]
                for k in (
                    "label",
                    "policy_seed",
                    "episode_seed",
                    "condition",
                    "mode",
                    "success",
                    "final_distance_m",
                    "initial_state_sha256",
                )
            }
        )
    if len({r["initial_state_sha256"] for r in summaries}) != 1:
        raise AssertionError("unmatched initial states")
    (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
