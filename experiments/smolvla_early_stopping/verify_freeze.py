"""Verify the frozen study without rerunning anything. Standard library and numpy only; does not import analyze_validation.

  python verify_freeze.py            check hashes, statistics and report numbers (raw diagnostics too, if present)
  python verify_freeze.py --write    rebuild FREEZE.json (only when deliberately re-freezing)
"""
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAN = HERE / "FREEZE.json"
ARMS = {"reduced2": "Reduced-step, 2", "reduced4": "Reduced-step, 4", "trunc4": "Truncated at 4 (secondary)"}
Z95, Z975 = 1.959963984540054, 2.241402727604947


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def jl(name):
    return [json.loads(x) for x in (HERE / "results" / name).read_text().splitlines() if x.strip()]


def tracked():
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "."], cwd=HERE, capture_output=True, text=True, check=True).stdout
    return sorted(f for f in out.splitlines() if f != MAN.name)


def wilson(k, n, z):
    """Roots of (p - k/n)^2 = z^2 p(1-p)/n."""
    a, b, c = 1 + z * z / n, -(2 * k / n + z * z / n), (k / n) ** 2
    d = math.sqrt(b * b - 4 * a * c)
    return (-b - d) / (2 * a), (-b + d) / (2 * a)


def newcombe(a, b, c, d, z):
    """Newcombe 1998 paired method 10, with the continuity correction on phi."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    (l1, u1), (l2, u2) = wilson(a + b, n, z), wilson(a + c, n, z)
    e = a * d - b * c
    phi = (max(e - n / 2, 0) if e > 0 else e) / math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    t = p1 - p2
    return (t - math.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2),
            t + math.sqrt((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))


def tango(b, c, n, z):
    """Tango 1998 score interval: a different method, used as a sensitivity check."""
    def stat(t):
        q2 = -b - c + (2 * n - b + c) * t
        q = (math.sqrt(q2 * q2 + 8 * n * c * t * (1 - t)) - q2) / (4 * n)
        return (b - c - n * t) / math.sqrt(n * (2 * q + t * (1 - t)))

    def root(target, lo, hi):
        for _ in range(100):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if stat(m) > target else (lo, m)
        return lo
    return root(z, -0.999, (b - c) / n), root(-z, (b - c) / n, 0.999)


def auc(s, y):
    d = s[y][:, None] - s[~y][None]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def check_stats(say):
    summ = json.loads((HERE / "results/validation_summary.json").read_text())
    ok = {}
    for r in jl("validation_primary.jsonl") + jl("validation_secondary.jsonl"):
        ok.setdefault(r["condition"], {})[r["placement"]] = r["success"]
    ps = list(range(510000, 510050))
    assert all(sorted(v) == ps for v in ok.values()) and len(ok) == 4
    report = (HERE / "VALIDATION_REPORT.md").read_text()
    for arm, label in ARMS.items():
        x = [(ok[arm][p], ok["full"][p]) for p in ps]
        a, b, c, d = (x.count(k) for k in ((True, True), (True, False), (False, True), (False, False)))
        ci, wide = newcombe(a, b, c, d, Z95), newcombe(a, b, c, d, Z975)
        p = min(1.0, 2 * sum(math.comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c))
        q = summ["contrasts"][arm]
        assert max(abs(u - v) for u, v in zip(ci + wide, q["newcombe95"] + q["newcombe97_5_posthoc"])) < 1e-6 and abs(p - q["mcnemar_p"]) < 1e-12
        assert (ci[0] > -0.10) == summ["decision"]["noninferior_at_10_points"][arm]
        row = re.search(r"^\| " + re.escape(label) + r" \|.*$", report, re.M).group(0).replace("−", "-")
        want = f"+{100 * (b - c) / 50:.0f} ({100 * ci[0]:.1f} to +{100 * ci[1]:.1f}) | {b} / {c} | {p:.2f}"
        assert want in row, (want, row)
        t95, t97 = tango(b, c, 50, Z95), tango(b, c, 50, Z975)
        say(f"{arm}: Newcombe 95% {100 * ci[0]:.2f}..{100 * ci[1]:.2f}; 97.5% lower {100 * wide[0]:.2f}; Tango lower 95% {100 * t95[0]:.2f}, 97.5% {100 * t97[0]:.2f}; "
            f"non-inferior at 10 points: {ci[0] > -0.10}; summary and report agree")
    # does disagreement track outcome change? interval and worst-chunk version (added at handoff)
    with (HERE / "results/chunk_diagnostics.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["visited_by"] == "full" and int(r["chunk"]) < 25]
    rng = np.random.default_rng(8703)
    for arm in ("reduced2", "reduced4"):
        flip = np.array([ok[arm][p] != ok["full"][p] for p in ps])
        for name, f in (("mean", np.mean), ("max", np.max)):
            v = np.array([f([float(r[f"D_{arm}"]) for r in rows if int(r["placement"]) == p]) for p in ps])
            bs = [auc(v[i], flip[i]) for i in rng.integers(0, 50, (4000, 50)) if 0 < flip[i].sum() < 50]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            say(f"{arm}: AUC of per-placement {name} disagreement for outcome change {auc(v, flip):.2f} [{lo:.2f}, {hi:.2f}], {flip.sum()} changes")


def check_raw(say):
    raw, miss, n = HERE / "raw_diagnostics", 0, 0
    for stage in ("smoke", "primary", "secondary"):
        for r in jl(f"validation_{stage}.jsonl"):
            p = raw / stage / r["diagnostics"]
            if not p.exists():
                miss += 1
                continue
            assert sha(p) == r["diagnostics_sha256"], p
            n += 1
    say(f"raw diagnostics: {n} files match their recorded hashes, {miss} absent")


if __name__ == "__main__":
    if "--write" in sys.argv:
        MAN.write_text(json.dumps({"frozen": "2026-12-19", "algorithm": "sha256", "files": {f: sha(HERE / f) for f in tracked()}}, indent=1) + "\n")
    man = json.loads(MAN.read_text())["files"]
    bad = [f for f, h in man.items() if not (HERE / f).exists() or sha(HERE / f) != h]
    extra = sorted(set(tracked()) - set(man))
    assert not bad and not extra, {"changed_or_missing": bad, "not_in_manifest": extra}
    cfg = sha(HERE / "config/validation.json")
    assert all(r["config_sha256"] == cfg for s in ("primary", "secondary") for r in jl(f"validation_{s}_selfcheck.jsonl"))
    print(f"{len(man)} files match FREEZE.json; config matches the hash recorded when each stage started")
    check_stats(print)
    check_raw(print)
