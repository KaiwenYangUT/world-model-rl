"""Export Dreamer observed reconstructions and open-loop predictions beside real frames.

    .venv-dreamer-cuda/bin/python scripts/imagine_demo.py --config configs/demo_imagination.yaml

Reuses the pinned upstream Agent.report openloop/image video (agent.py:281-315).
Each independent window starts from a fresh model state, observes 16 frames and predicts
16 using recorded actions. No training, replay loading, or third-party edits are performed.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from scripts.collect_heldout import checkpoint_paths, load_dreamer_agent  # noqa: E402
from scripts.make_demo import (  # noqa: E402
    clip_filename, display_path, find_ffmpeg, fresh_output, load_recording, sha256,
    text_line, video_options, write_mp4,
)
from rlproj.utils.config import load_config  # noqa: E402
from rlproj.utils.meta import RunMeta  # noqa: E402

CONTEXT = 16
HORIZON = 16


def report_batch(data, start):
    """Convert transition-aligned T15 arrays to an observation-aligned 32-frame window."""
    length = CONTEXT + HORIZON
    if type(start) is not int or start < 0 or start + length > len(data["image"]):
        raise ValueError("start_frame must select 32 real frames within one episode")
    sl = slice(start, start + length)
    terminal = np.concatenate(([False], data["is_terminal"]))
    truncated = np.concatenate(([False], data["is_truncated"]))
    batch = dict(
        image=data["image"][sl],
        reward=np.concatenate((np.zeros(1, np.float32), data["reward"]))[sl],
        is_first=data["is_first"][sl],
        is_last=(terminal | truncated)[sl],
        is_terminal=terminal[sl],
        # action[i] leaves image[i]. Upstream prepends the carry's previous action.
        # A final dummy is present only when this window includes the last observation.
        action=np.concatenate((data["action"], np.zeros(1, np.int32)))[sl],
        stepid=np.zeros((length, 20), np.uint8),
        consec=np.zeros(length, np.int32),
    )
    return {key: value[None].copy() for key, value in batch.items()}


def prepare_report_batch(agent, batch):
    # Same device placement and seed construction as embodied/jax/agent.py:326-337,
    # without its infinite replay-prefetch worker. Counter 0 is fixed per independent clip.
    from embodied.jax import internal
    return {**internal.device_put(batch, agent.train_sharded),
            "seed": agent._seeds(0, agent.train_mirrored)}


def predict_window(agent, batch):
    _, metrics = agent.report(agent.init_report(1), prepare_report_batch(agent, batch))
    grid = np.asarray(metrics["openloop/image"])
    # Upstream stacks true/pred/error vertically, adds a two-pixel border, and ten blank frames.
    length = CONTEXT + HORIZON
    if grid.shape != (length + 10, 196, 68, 3) or grid.dtype != np.uint8:
        raise ValueError(f"unexpected upstream video layout: {grid.shape}, {grid.dtype}")
    np.testing.assert_array_equal(grid[:length, 2:66, 2:66], batch["image"][0])
    return grid[:length, 66:130, 2:66].copy()


def verify_future_independence(agent, batch, prediction):
    """Changing future pictures must not change either the reconstruction or predictions."""
    changed = {key: value.copy() for key, value in batch.items()}
    changed["image"][:, CONTEXT:] = 255 - changed["image"][:, CONTEXT:]
    repeated = predict_window(agent, changed)
    np.testing.assert_array_equal(prediction, repeated)


def comparison_frames(batch, prediction, start, title, scale):
    side = 64 * scale
    width = max(800, 2 * side + 24)
    height = side + 144
    x0, x1 = (width - 2 * side - 16) // 2, (width + 16) // 2
    for i, (true, pred) in enumerate(zip(batch["image"][0], prediction)):
        canvas = Image.new("RGB", (width, height), "#151b23")
        draw = ImageDraw.Draw(canvas)
        observed = i < CONTEXT
        color = "#80e2b4" if observed else "#ffc96a"
        text_line(draw, (12, 8), title, width - 24, 19)
        text_line(draw, (x0, 40), "Recorded reality", side, 18)
        label = "Reconstruction (observed)" if observed else "Prediction (future unseen)"
        text_line(draw, (x1, 40), label, side, 18, color)
        for x, pixels in ((x0, true), (x1, pred)):
            canvas.paste(Image.fromarray(pixels).resize((side, side), Image.Resampling.NEAREST), (x, 72))
        step = "Context" if observed else f"Prediction horizon {i - CONTEXT + 1}"
        text_line(draw, (12, side + 82), f"Frame {start + i} | {step}", width - 24, 18, color)
        text_line(draw, (12, side + 110),
                  "Fixed recorded actions | fresh model state per clip | no future image updates",
                  width - 24, 17)
        yield np.asarray(canvas)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", type=Path, help="Fresh output directory")
    args = parser.parse_args()
    settings = load_config(args.config)
    fps, scale = video_options(settings)
    cfg = load_config(REPO_ROOT / settings["run_config"])
    if "algo" in cfg:
        parser.error("imagination requires a Dreamer model")
    seed, step = settings["seed"], settings["checkpoint_step"]
    checkpoint, weights = checkpoint_paths(cfg, seed, step)
    checkpoint_hash = sha256(weights)
    names = [clip_filename(clip) for clip in settings["clips"]]
    if not names or len(names) != len(set(names)):
        parser.error("provide a nonempty list of clips with unique names")
    inputs = []
    for clip in settings["clips"]:
        source = REPO_ROOT / clip["recording"]
        data, collection = load_recording(source)
        if collection["checkpoint_sha256"] != checkpoint_hash or collection["run_config"] != cfg:
            parser.error("prediction checkpoint/config must match the recording's policy")
        if collection["seed"] != seed:
            parser.error("recording belongs to a different training seed")
        inputs.append((source, report_batch(data, clip["start_frame"]), int(data["world_seed"])))
    ffmpeg = find_ffmpeg()
    output = fresh_output(settings, args.output_dir)
    platform = cfg["dreamer_flags"].get("jax.platform", "cpu")
    meta = RunMeta(settings, config_path=args.config, device=f"{platform} (jax)")
    meta.data.update(checkpoint=display_path(checkpoint), checkpoint_sha256=checkpoint_hash,
                     context_frames=CONTEXT, horizon_frames=HORIZON,
                     model_state="fresh per window", recorded_actions=True,
                     implementation="pinned dreamerv3 Agent.report openloop/image",
                     diagnostic_overrides={"batch_size": 1, "replay_context": 0,
                                           "report_length": 32, "jax.precompile": False})
    meta.finish(output / "meta.json", status="started")
    manifest = []
    try:
        agent = load_dreamer_agent(cfg, seed, checkpoint, output / "agent", {
            "batch_size": 1, "replay_context": 0, "report_length": 32,
            "jax.precompile": False, "agent.report": True, "agent.report_gradnorms": False,
        })
        for clip, name, (source, batch, world) in zip(settings["clips"], names, inputs):
            prediction = predict_window(agent, batch)
            if settings["verify_future_independence"]:
                verify_future_independence(agent, batch, prediction)
            title = f"{cfg['method']} | seed {seed} | world {world}"
            result = write_mp4(output / name, comparison_frames(
                batch, prediction, clip["start_frame"], title, scale), fps, ffmpeg)
            manifest.append(dict(
                file=name, source=display_path(source), source_sha256=sha256(source),
                checkpoint_sha256=checkpoint_hash, seed=seed, world_seed=world,
                start_frame=clip["start_frame"], context_frames=CONTEXT, horizon_frames=HORIZON,
                future_independence_verified=settings["verify_future_independence"], **result))
            print(f"[imagine_demo] {output / name}: future independence checked", flush=True)
        if sha256(weights) != checkpoint_hash:
            raise ValueError("source checkpoint changed during video generation")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        meta.finish(output / "meta.json", status="complete", n_videos=len(manifest))
    except BaseException as error:
        meta.finish(output / "meta.json", status="failed", error=f"{type(error).__name__}: {error}",
                    n_videos=len(manifest))
        raise


if __name__ == "__main__":
    main()
