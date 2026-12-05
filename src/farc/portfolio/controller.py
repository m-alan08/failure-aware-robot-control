"""Sensor-only facade preserving mechanism.run_episode's exact operation order."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from farc.adaptation.estimator import ActuatorEstimator, EstimatorConfig
from farc.contact.episodes import Predictor, queued_commands
from farc.delaychange.mechanism import sequential
from farc.delaychange.stage3 import Latched
from farc.disturbances.rollout import PolicyFunction

ESTIMATOR: dict[str, Any] = {
    "nominal_gain": 0.62,
    "window": 10,
    "max_lag": 4,
    "min_transitions": 4,
    "min_excitation": 0.000225,
    "min_r2": 0.8,
    "min_margin": 2.0,
}
CONSTANTS = {"C_threshold": 12.0, "C_sigma0_mm": 4.0, "C_variant": "gauss"}
MODES = ("base", "contact", "candidate_c")


@dataclass(frozen=True)
class ControllerOutput:
    command: np.ndarray
    diagnostics: dict[str, Any]


class Controller:
    """No simulator, labels, schedules or evaluator arguments are accepted."""

    def __init__(
        self,
        mode: str,
        policy: PolicyFunction,
        normalizer: Callable[[np.ndarray, np.ndarray], np.ndarray],
        predictor: Predictor,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode, self.policy, self.normalizer, self.predictor = (
            mode,
            policy,
            normalizer,
            predictor,
        )
        self.reset()

    def reset(self) -> None:
        self.estimator = ActuatorEstimator(EstimatorConfig(**ESTIMATOR))
        self.supervisor = sequential(CONSTANTS) if self.mode == "candidate_c" else Latched()
        self.commands: list[np.ndarray] = []

    def step(self, observation: np.ndarray, goal: np.ndarray) -> ControllerOutput:
        observation, goal = np.asarray(observation, np.float64), np.asarray(goal, np.float64)
        if observation.shape != (25,) or goal.shape != (3,):
            raise ValueError("expected FetchPush observation (25,) and goal (3,)")
        if not np.isfinite(observation).all() or not np.isfinite(goal).all():
            raise ValueError("observation and goal must be finite")
        start = time.perf_counter_ns()
        # Base inference in EpisodeSession.observe precedes estimator.observe in the reference.
        base = np.asarray(self.policy(self.normalizer(observation, goal)[None])[0], np.float64)
        self.estimator.observe(observation[:3].copy())
        decision = self.supervisor.step(self.estimator)
        active = decision.active and self.mode != "base"
        if active:
            predicted = self.predictor(
                observation.copy(),
                queued_commands(self.commands, decision.delay),
                self.supervisor.gain,
            )
            command = np.asarray(self.policy(self.normalizer(predicted, goal)[None])[0], np.float64)
        else:
            command = base
        command = np.clip(command, -1.0, 1.0)
        self.estimator.issued(command)
        self.commands.append(command.copy())
        estimate = decision.estimate
        pending = bool(getattr(self.supervisor, "pending", False))
        state = (
            "baseline"
            if self.mode == "base"
            else "suspended"
            if decision.suspended
            else "pending"
            if pending
            else "compensating"
            if active
            else "monitoring"
        )
        diagnostics = {
            "t": len(self.commands) - 1,
            "mode": state,
            "active": bool(active),
            "delay_used": int(decision.delay),
            "estimated_delay": estimate.delay,
            "estimated_gain": float(estimate.gain) if np.isfinite(estimate.gain) else None,
            "gain_used": float(self.supervisor.gain),
            "delay_reliable": bool(estimate.delay_reliable),
            "gain_reliable": bool(estimate.gain_reliable),
            "alarm": bool(decision.alarm),
            "suspended": bool(decision.suspended),
            "reset_start": int(getattr(self.supervisor, "reset_start", 0)),
            "latency_ns": time.perf_counter_ns() - start,
        }
        return ControllerOutput(command.copy(), diagnostics)
