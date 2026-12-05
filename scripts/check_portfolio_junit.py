"""Fail release verification when an essential portfolio test skips or disappears."""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

EXPECTED_TESTS = 35  # 36 portfolio tests minus the optional archived-raw point check.
REQUIRED_NAMES = (
    "test_reference_action_and_switching_parity",
    "test_episode_reset_and_label_invariance",
    "test_replay_drop_queue_semantics",
    "test_heldout_simulation_refused",
    "test_matched_pairing_and_duplicate_rejection",
    "test_fresh_install_missing_corrupt_assets",
    "test_bundle_rejects_unexpected_members",
    "test_real_simulator_video_generation",
    "test_constants_match_frozen_g4",
)


def check(path: Path) -> int:
    root = ET.parse(path).getroot()
    cases = list(root.iter("testcase"))
    if len(cases) != EXPECTED_TESTS:
        raise ValueError(f"expected {EXPECTED_TESTS} essential tests, got {len(cases)}")
    for case in cases:
        if any(case.find(tag) is not None for tag in ("skipped", "failure", "error")):
            raise ValueError(f"essential test did not pass: {case.get('name')}")
    names = [case.get("name", "").split("[", 1)[0] for case in cases]
    if set(names) != set(REQUIRED_NAMES) or names.count(REQUIRED_NAMES[0]) != 24:
        raise ValueError("essential test inventory differs; review the release gate explicitly")
    return len(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(f"PASS: {check(args.report)} essential tests; zero skipped/failed/error")
