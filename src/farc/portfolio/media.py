"""Synchronized real simulator footage and diagnostics, encoded by imageio-ffmpeg."""

from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def encoder() -> str:
    try:
        imageio_ffmpeg = importlib.import_module("imageio_ffmpeg")
    except ImportError as exc:
        raise RuntimeError("video requires: uv sync --frozen --group video") from exc
    return str(imageio_ffmpeg.get_ffmpeg_exe())


def video(input_dir: Path, output: Path) -> dict[str, Any]:
    from PIL import Image, ImageDraw, ImageFont

    if output.exists():
        raise ValueError("video output already exists")
    summary = json.loads((input_dir / "summary.json").read_text())
    labels = [r["label"] for r in summary]
    records = [json.loads((input_dir / f"{label}.json").read_text()) for label in labels]
    frames = [np.load(input_dir / f"{label}_frames.npz")["frames"] for label in labels]
    if any(f.shape != (50, 360, 480, 3) for f in frames):
        raise ValueError("video requires 50 synchronized 480x360 RGB frames per mode")
    if len({r["initial_state_sha256"] for r in records}) != 1:
        raise ValueError("video inputs have unmatched initial states")
    if len({(r["episode_seed"], r["policy_seed"]) for r in records}) != 1:
        raise ValueError("video inputs have unmatched seeds")
    font: Any
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default(size=17)
    width, height = 480 * len(labels), 472
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        encoder(),
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(output),
    ]
    # One 40ms control step per frame, then hold the final frame for one second.
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        assert process.stdin is not None and process.stderr is not None
        for t in [*range(50), *([49] * 25)]:
            canvas = Image.new("RGB", (width, height), (16, 27, 32))
            draw = ImageDraw.Draw(canvas)
            for i, (r, f) in enumerate(zip(records, frames, strict=True)):
                x = 480 * i
                step = r["steps"][t]
                c, e = step["controller"], step["evaluator"]
                title = r["label"].replace("_", " ").upper()
                outcome = ("SUCCESS" if r["success"] else "FAILURE") if t == 49 else "in progress"
                draw.text((x + 12, 8), title, fill=(132, 222, 211), font=font)
                draw.text(
                    (x + 12, 32),
                    f"seed {r['episode_seed']} | policy {r['policy_seed']} | {r['condition']}",
                    fill="white",
                    font=font,
                )
                canvas.paste(Image.fromarray(f[t]), (x, 60))
                draw.text(
                    (x + 12, 424),
                    f"t={t + 1:02d}/50  {c['mode']}  delay est={c['delay_used']}",
                    fill="white",
                    font=font,
                )
                draw.text(
                    (x + 12, 448),
                    f"goal distance {e['distance_m'] * 100:.1f} cm | {outcome}",
                    fill="white",
                    font=font,
                )
            process.stdin.write(np.asarray(canvas).tobytes())
        process.stdin.close()
        stderr = process.stderr.read().decode()
        code = process.wait()
        if code:
            raise RuntimeError(f"ffmpeg failed: {stderr}")
    # Decode all output frames to validate the actual file, not just its existence.
    decoded = subprocess.run(
        [encoder(), "-v", "error", "-i", str(output), "-f", "null", "-"],
        capture_output=True,
        check=False,
    )
    if decoded.returncode:
        raise RuntimeError(decoded.stderr.decode())
    report = {
        "file": output.name,
        "frames": 75,
        "fps": 25,
        "duration_s": 3,
        "dimensions": [width, height],
        "source": "actual FetchPush-v4 RGB renders",
        "decode_verified": True,
        "episode_seed": records[0]["episode_seed"],
        "policy_seed": records[0]["policy_seed"],
    }
    output.with_suffix(".video.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def plots(input_dir: Path, output: Path) -> None:
    summary = json.loads((input_dir / "summary.json").read_text())
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True, layout="constrained")
    names = [
        "True delay (evaluator only)",
        "Estimated delay",
        "Compensation active",
        "Goal distance (cm)",
    ]
    for i, entry in enumerate(summary):
        r = json.loads((input_dir / f"{entry['label']}.json").read_text())
        t = np.arange(1, 51)
        c = [s["controller"] for s in r["steps"]]
        e = [s["evaluator"] for s in r["steps"]]
        values = [
            [v["true_delay"] for v in e],
            [v["delay_used"] for v in c],
            [int(v["active"]) for v in c],
            [v["distance_m"] * 100 for v in e],
        ]
        for ax, y in zip(axes, values, strict=True):
            ax.step(
                t,
                y,
                where="post",
                label=entry["label"].replace("_", " "),
                alpha=0.85,
                linewidth=1.7,
                linestyle=("--" if i == 0 else "-"),
            )
    for ax, title in zip(axes, names, strict=True):
        ax.set_ylabel(title)
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=2, fontsize=9)
    axes[3].axhline(5, color="gray", linestyle=":", label="success threshold 5 cm")
    axes[3].set_xlabel("Completed control steps (40 ms each)")
    fig.suptitle(
        f"Matched FetchPush development episode {summary[0]['episode_seed']} — "
        f"{summary[1]['condition']}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
