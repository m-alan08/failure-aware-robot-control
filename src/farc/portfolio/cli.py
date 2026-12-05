"""Engineering release commands. No training or held-out simulation entry points."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from farc.portfolio import assets
from farc.portfolio.evaluation import archived, evaluate
from farc.portfolio.simulation import CONDITIONS, Runtime, matched_demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("FARC_DATA_DIR", "~/farc-data")).expanduser(),
    )
    subs = parser.add_subparsers(dest="command", required=True)
    build = subs.add_parser("bundle", help="build a local runtime tar; does not publish")
    build.add_argument("--out", type=Path, required=True)
    install = subs.add_parser("install")
    install.add_argument("--bundle", type=Path, required=True)
    install.add_argument("--target", type=Path, required=True)
    subs.add_parser("verify")
    demo = subs.add_parser("demo")
    demo.add_argument("--policy-seed", type=int, choices=range(3), default=0)
    demo.add_argument("--episode-seed", type=int, default=3690000)
    demo.add_argument("--condition", choices=CONDITIONS, default="persistent3")
    demo.add_argument("--out", type=Path, required=True)
    demo.add_argument("--render", action="store_true")
    demo.add_argument("--include-contact", action="store_true")
    render = subs.add_parser("render")
    render.add_argument("--input", type=Path, required=True)
    render.add_argument("--out", type=Path, required=True)
    evaluation = subs.add_parser("evaluate")
    evaluation.add_argument(
        "--config", type=Path, default=assets.ROOT / "configs/portfolio/v1.json"
    )
    evaluation.add_argument("--out", type=Path, required=True)
    archive = subs.add_parser("archived-points")
    archive.add_argument("--out", type=Path, required=True)
    select = subs.add_parser(
        "select-demos", help="fixed 20 development candidates; report all outcomes"
    )
    select.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "bundle":
        assets.build(args.data_dir, args.out)
    elif args.command == "install":
        assets.install(args.bundle, args.target)
    elif args.command == "verify":
        print(json.dumps(assets.verify(args.data_dir), indent=2))
    elif args.command == "archived-points":
        print(json.dumps(archived(args.data_dir, args.out), indent=2))
    elif args.command == "render":
        from farc.portfolio.media import plots, video

        print(json.dumps(video(args.input, args.out), indent=2))
        plots(args.input, args.out.with_suffix(".png"))
    elif args.command == "demo":
        matched_demo(
            Runtime(args.data_dir),
            args.policy_seed,
            args.episode_seed,
            args.condition,
            args.out,
            render=args.render,
            include_contact=args.include_contact,
        )
    elif args.command == "evaluate":
        print(json.dumps(evaluate(Runtime(args.data_dir), args.config, args.out), indent=2))
    elif args.command == "select-demos":
        select_demos(Runtime(args.data_dir), args.out)


def select_demos(runtime: Runtime, output: Path) -> None:
    config = json.loads((assets.ROOT / "configs/portfolio/v1.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    chosen = {}
    for cond in ("persistent3", "intermittent4"):
        candidates = []
        for seed in config["episode_seeds"]:
            entries = {}
            distances = {}
            for label, name, mode in [
                ("nominal", "nominal", "base"),
                ("base", cond, "base"),
                ("candidate_c", cond, "candidate_c"),
            ]:
                r, _ = runtime.rollout(0, seed, name, mode, config["perturbation_seed"])
                entries[label], distances[label] = r["success"], r["final_distance_m"]
            row = {
                "condition": cond,
                "episode_seed": seed,
                "policy_seed": 0,
                "outcomes": entries,
                "final_distances_m": distances,
            }
            rows.append(row)
            desired = (
                entries["nominal"] and not entries["base"] and entries["candidate_c"]
                if cond == "persistent3"
                else entries["nominal"] and entries["base"] and not entries["candidate_c"]
            )
            if desired:
                candidates.append(seed)
        chosen[cond] = {
            "episode_seed": min(candidates) if candidates else config["episode_seeds"][0],
            "requested_outcome_found": bool(candidates),
        }
    report = {
        "rule": config["demo_selection"],
        "candidates": rows,
        "selected": chosen,
        "evidence_kind": "development-only visualization selection; no tuning",
    }
    (output / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
