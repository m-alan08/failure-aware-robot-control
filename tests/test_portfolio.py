"""Release contracts, artifact safety, paired reference actions and real video smoke test."""

from __future__ import annotations

import inspect
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from farc.delaychange.schedule import DelaySchedule
from farc.portfolio import assets
from farc.portfolio.controller import CONSTANTS, ESTIMATOR, Controller
from farc.portfolio.evaluation import archived, validate_pairs
from farc.portfolio.simulation import Runtime, condition, development_seed, matched_demo, parity


@pytest.fixture(scope="module")
def runtime():
    root = assets.ROOT / "artifacts/clean-data"
    if not root.is_dir():
        pytest.skip("integration assets absent; install runtime bundle to artifacts/clean-data")
    return Runtime(root)


def test_constants_match_frozen_g4():
    config = json.loads((assets.ROOT / "configs/delaychange/g4_heldout.json").read_text())
    assert config["estimator"] == ESTIMATOR
    assert config["constants"] == CONSTANTS


@pytest.mark.parametrize("mode", ["base", "contact", "candidate_c"])
@pytest.mark.parametrize(
    "name",
    [
        "nominal",
        "persistent3",
        "changing",
        "intermittent4",
        "noise005",
        "noise01",
        "delay3_noise005",
        "action_noise01",
    ],
)
def test_reference_action_and_switching_parity(runtime, mode, name):
    actual, _ = runtime.rollout(0, 3690000, name, mode)
    reference, _ = runtime.rollout(0, 3690000, name, mode, reference=True)
    parity(actual, reference)


def test_episode_reset_and_label_invariance():
    def policy(inputs):
        return np.ones((len(inputs), 4)) * 0.5

    def normalizer(obs, goal):
        return np.concatenate([obs, goal])

    def predictor(obs, queued, gain):
        return obs

    first = Controller("candidate_c", policy, normalizer, predictor)
    second = Controller("candidate_c", policy, normalizer, predictor)
    assert list(inspect.signature(first.step).parameters) == ["observation", "goal"]
    outputs = []
    states = []
    for t in range(30):
        obs = np.zeros(25)
        obs[:3] = 0.015 * max(0, t - 3)
        # Evaluator labels can change arbitrarily without being accessible to either controller.
        evaluator = {"true_delay": 3 if t < 15 else 0, "future": "unused"}
        a = first.step(obs, np.ones(3))
        evaluator.update(true_delay=99, future="changed")
        b = second.step(obs, np.ones(3))
        assert np.array_equal(a.command, b.command)
        assert {k: v for k, v in a.diagnostics.items() if k != "latency_ns"} == {
            k: v for k, v in b.diagnostics.items() if k != "latency_ns"
        }
        outputs.append(a.command)
        states.append({k: v for k, v in a.diagnostics.items() if k != "latency_ns"})
    first.reset()
    for t in range(30):
        obs = np.zeros(25)
        obs[:3] = 0.015 * max(0, t - 3)
        replay = first.step(obs, np.ones(3))
        assert np.array_equal(replay.command, outputs[t])
        assert {k: v for k, v in replay.diagnostics.items() if k != "latency_ns"} == states[t]
    with pytest.raises(TypeError):
        first.step(np.zeros(25), np.zeros(3), true_delay=3)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="finite"):
        first.step(np.full(25, np.nan), np.zeros(3))


def test_replay_drop_queue_semantics(runtime):
    record, _ = runtime.rollout(0, 3690001, "changing", "candidate_c")
    _, schedule = condition("changing")
    issued = np.array(record["issued_actions"])
    executed = np.array(record["executed_actions"])
    for t in range(50):
        index = t - schedule.delay_at(t)
        assert np.array_equal(executed[t], issued[index] if index >= 0 else np.zeros(4))
    assert DelaySchedule(((6, 8, 4),)).delay_at(14) == 0


@pytest.mark.parametrize("seed", [0, 4000000, 4000600, -1])
def test_heldout_simulation_refused(seed):
    with pytest.raises(ValueError, match="development"):
        development_seed(seed)


def test_matched_pairing_and_duplicate_rejection(runtime, tmp_path):
    matched_demo(runtime, 1, 3690002, "noise01", tmp_path / "demo", include_contact=True)
    summary = json.loads((tmp_path / "demo/summary.json").read_text())
    assert len({r["initial_state_sha256"] for r in summary}) == 1
    records = [json.loads((tmp_path / "demo" / f"{r['label']}.json").read_text()) for r in summary]
    # Controller observation noise on the very first view is identical across disturbed arms.
    disturbed = records[1:]
    assert all(
        r["steps"][0]["controller"]["observation"]
        == disturbed[0]["steps"][0]["controller"]["observation"]
        for r in disturbed
    )
    config: dict[str, Any] = {
        "policy_seeds": [0],
        "episode_seeds": [3690000],
        "conditions": ["nominal"],
        "modes": ["base", "contact", "candidate_c"],
    }
    frame = pd.DataFrame(
        [
            {
                "policy_seed": 0,
                "episode_seed": 3690000,
                "condition": "nominal",
                "mode": mode,
                "success": True,
                "final_distance_m": 0.01,
                "initial_state_sha256": "same",
            }
            for mode in config["modes"]
        ]
    )
    validate_pairs(frame, config)
    with pytest.raises(ValueError, match="duplicate"):
        validate_pairs(pd.concat([frame, frame.iloc[:1]]), config)
    with pytest.raises(ValueError, match="incomplete"):
        validate_pairs(frame.iloc[:2], config)
    frame.loc[0, "initial_state_sha256"] = "different"
    with pytest.raises(ValueError, match="unmatched"):
        validate_pairs(frame, config)


@pytest.fixture
def tiny_bundle(tmp_path, monkeypatch):
    source = tmp_path / "source"
    asset = source / "checkpoints/test/checkpoint.pt"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"frozen weights with normalizer")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "files": {
                    "checkpoints/test/checkpoint.pt": {
                        "bytes": asset.stat().st_size,
                        "sha256": assets.digest(asset),
                    }
                }
            }
        )
    )
    monkeypatch.setattr(assets, "MANIFEST", manifest)
    bundle = tmp_path / "runtime.tar"
    assets.build(source, bundle)
    return bundle


def test_fresh_install_missing_corrupt_assets(tiny_bundle, tmp_path):
    target = tmp_path / "fresh"
    assets.install(tiny_bundle, target)
    assets.verify(target)
    with pytest.raises(ValueError, match="must not exist"):
        assets.install(tiny_bundle, target)
    p = target / "checkpoints/test/checkpoint.pt"
    p.chmod(0o644)
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        assets.verify(target)
    p.unlink()
    with pytest.raises(ValueError, match="missing"):
        assets.verify(target)


def test_bundle_rejects_unexpected_members(tiny_bundle, tmp_path):
    with tarfile.open(tiny_bundle, "a") as archive:
        member = tarfile.TarInfo("../escape")
        member.size = 4
        archive.addfile(member, io.BytesIO(b"evil"))
    with pytest.raises(ValueError, match="unexpected"):
        assets.install(tiny_bundle, tmp_path / "bad")
    assert not (tmp_path / "escape").exists()
    assert not (tmp_path / "bad").exists()


def test_archive_points_read_only(tmp_path):
    data = Path.home() / "farc-data"
    source = data / "experiments/phase_g4_heldout/episodes.csv.gz"
    if not source.exists():
        pytest.skip("archived research raw data not installed")
    before = assets.digest(source)
    points = archived(data, tmp_path / "points")
    assert len(points) == 8
    assert assets.digest(source) == before
    assert next(r for r in points if r["test"] == "P1")["rescued"] == 270


def test_real_simulator_video_generation(runtime, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    from farc.portfolio.media import plots, video

    matched_demo(runtime, 0, 3690000, "persistent3", tmp_path / "render", render=True)
    report = video(tmp_path / "render", tmp_path / "demo.mp4")
    plots(tmp_path / "render", tmp_path / "diagnostics.png")
    assert report["decode_verified"] and report["frames"] == 75
    assert (tmp_path / "demo.mp4").stat().st_size > 10000
    assert (tmp_path / "diagnostics.png").stat().st_size > 10000
