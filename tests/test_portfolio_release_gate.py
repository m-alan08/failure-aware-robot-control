"""Result-gate tests; no simulation or research experiments."""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "release_gate", Path(__file__).resolve().parents[1] / "scripts/check_portfolio_junit.py"
)
assert SPEC is not None and SPEC.loader is not None
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


def report(path, *, problem=None):
    root = ET.Element("testsuite")
    names = [GATE.REQUIRED_NAMES[0]] * 24
    names += ["test_heldout_simulation_refused"] * 4
    names += [
        n
        for n in GATE.REQUIRED_NAMES
        if n not in (GATE.REQUIRED_NAMES[0], "test_heldout_simulation_refused")
    ]
    for i, name in enumerate(names):
        case = ET.SubElement(root, "testcase", name=f"{name}[{i}]")
        if i == 0 and problem:
            ET.SubElement(case, problem)
    ET.ElementTree(root).write(path)
    return path


def test_complete_result_passes(tmp_path):
    assert GATE.check(report(tmp_path / "ok.xml")) == 35


@pytest.mark.parametrize("problem", ["skipped", "failure", "error"])
def test_nonpass_result_refused(tmp_path, problem):
    with pytest.raises(ValueError, match="did not pass"):
        GATE.check(report(tmp_path / "bad.xml", problem=problem))


def test_missing_test_refused(tmp_path):
    path = report(tmp_path / "missing.xml")
    tree = ET.parse(path)
    tree.getroot().remove(tree.getroot()[0])
    tree.write(path)
    with pytest.raises(ValueError, match="expected 35"):
        GATE.check(path)
