"""Export complete recorded episodes as MP4, without loading a policy or playing again.

    .venv-sb3/bin/python scripts/make_demo.py --config configs/demo_gameplay.yaml

Optional dependencies: requirements-demo.txt. Outputs remain under runs/ by default.
"""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import crafter
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from scripts.collect_heldout import validate_trajectory  # noqa: E402
from rlproj.utils.config import load_config  # noqa: E402
from rlproj.utils.meta import RunMeta  # noqa: E402


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def display_path(path):
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def find_ffmpeg():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as error:
        raise RuntimeError("Install requirements-demo.txt or provide ffmpeg on PATH") from error


def video_options(settings):
    fps, scale = settings["fps"], settings["scale"]
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if type(scale) is not int or scale < 1:
        raise ValueError("scale must be a positive integer")
    return fps, scale


def fresh_output(settings, override):
    output = (override or REPO_ROOT / settings["output_dir"]).resolve()
    if output.exists():
        raise ValueError(f"output directory already exists: {output}")
    output.mkdir(parents=True)
    return output


def clip_filename(clip):
    name = clip["name"]
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("clip name must be a single filename without directories")
    return name + ".mp4"


def load_recording(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        validate_trajectory(archive)
        data = {key: archive[key] for key in archive.files}
    meta = json.loads((path.parent / "meta.json").read_text())
    if meta["status"] != "complete":
        raise ValueError(f"recording collection is not complete: {path}")
    if int(data["world_seed"]) not in meta["world_seeds"]:
        raise ValueError("recording world is absent from its collection metadata")
    expected = meta.get("trajectory_sha256", {}).get(path.name)
    if expected and expected != sha256(path):
        raise ValueError(f"recording checksum mismatch: {path}")
    return data, meta


def font(size):
    # Pillow ships a scalable fallback; no machine-specific font path is required.
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def text_line(draw, xy, text, width, size=18, fill="#e6edf3"):
    face = font(size)
    while text and draw.textlength(text, font=face) > width:
        text = text[:-2]
    draw.text(xy, text, font=face, fill=fill)


def episode_ending(data, meta):
    if data["is_truncated"][-1]:
        return "time limit"
    if meta["run_config"]["env"].get("reward_mode") == "sparse":
        target = meta["run_config"]["env"].get("target", "place_table")
        index = list(data["achievement_names"]).index(target)
        if data["unlock_mask"][:, index].any():
            return "target success"
    return "death"


def gameplay_frames(data, meta, fps, scale):
    side = 64 * scale
    width = max(640, side)
    size = (width, side + 160)
    achieved = set()
    names = list(data["achievement_names"])
    last_event, event_step = "", -100000
    for i, pixels in enumerate(data["image"]):
        canvas = Image.new("RGB", size, "#151b23")
        canvas.paste(Image.fromarray(pixels).resize((side, side), Image.Resampling.NEAREST),
                     ((width - side) // 2, 64))
        draw = ImageDraw.Draw(canvas)
        title = (f"{meta['run_config']['method']} | seed {meta['seed']} | "
                 f"world {int(data['world_seed'])}")
        text_line(draw, (12, 8), title, width - 24, 19)
        text_line(draw, (12, 36), f"Recorded gameplay | {fps:g} game steps / second", width - 24,
                  17, "#a9b9cc")
        caption = f"Frame {i} / {len(data['action'])} | initial observation"
        if i:
            unlocked = [name for j, name in enumerate(names) if data["unlock_mask"][i - 1, j]]
            achieved.update(unlocked)
            if unlocked:
                last_event, event_step = ", ".join(unlocked), i
            action = crafter.constants.actions[int(data["action"][i - 1])]
            caption = f"Step {i} / {len(data['action'])} | {action} | reward {data['reward'][i - 1]:+.1f}"
        y = side + 70
        text_line(draw, (12, y), caption, width - 24)
        status = " | ".join(f"{label}: {'yes' if name in achieved else 'no'}" for label, name in (
            ("Wood", "collect_wood"), ("Table", "place_table"), ("Wood pickaxe", "make_wood_pickaxe")))
        text_line(draw, (12, y + 28), status, width - 24, fill="#80e2b4")
        if i == len(data["action"]):
            message = "Episode ended: " + episode_ending(data, meta)
        else:
            message = "New: " + last_event if i - event_step < fps else ""
        text_line(draw, (12, y + 56), message, width - 24, 17, "#ffc96a")
        yield np.asarray(canvas)


def write_mp4(path, frames, fps, ffmpeg=None):
    """Encode to a temporary MP4; fully decode and count frames before publishing it."""
    path = Path(path)
    if path.exists():
        raise ValueError(f"video already exists: {path}")
    ffmpeg = ffmpeg or find_ffmpeg()
    frames = iter(frames)
    first = np.asarray(next(frames))
    height, width, channels = first.shape
    if channels != 3 or height % 2 or width % 2:
        raise ValueError("video frames must be RGB with even dimensions")
    temporary = path.with_name(path.stem + ".partial.mp4")
    process = None
    try:
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                   "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
        # File-backed stderr avoids a full pipe blocking the encoder on errors.
        import tempfile
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            count = 0
            import itertools
            try:
                for frame in itertools.chain((first,), frames):
                    frame = np.asarray(frame)
                    if frame.shape != first.shape or frame.dtype != np.uint8:
                        raise ValueError("all video frames must have identical shapes and uint8 dtype")
                    process.stdin.write(frame.tobytes())
                    count += 1
            finally:
                process.stdin.close()
                process.wait()
            if process.returncode:
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors="replace"))
        decoded = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-i", str(temporary),
             "-map", "0:v:0", "-progress", "pipe:1", "-nostats", "-f", "null", "-"],
            capture_output=True, text=True, check=True)
        decoded_count = [int(line.split("=", 1)[1]) for line in decoded.stdout.splitlines()
                         if line.startswith("frame=")][-1]
        if decoded_count != count:
            raise ValueError(f"encoded video has {decoded_count} frames, expected {count}")
        temporary.replace(path)
        return dict(frames=count, duration_s=count / fps, fps=fps, resolution=[width, height],
                    bytes=path.stat().st_size, sha256=sha256(path), full_decode_verified=True)
    finally:
        if process and process.poll() is None:
            process.kill()
            process.wait()
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", type=Path, help="Fresh output directory")
    args = parser.parse_args()
    settings = load_config(args.config)
    fps, scale = video_options(settings)
    names = [clip_filename(clip) for clip in settings["clips"]]
    if not names or len(names) != len(set(names)):
        parser.error("provide a nonempty list of clips with unique names")
    ffmpeg = find_ffmpeg()
    output = fresh_output(settings, args.output_dir)
    meta = RunMeta(settings, config_path=args.config, device="cpu (video encoding)")
    meta.finish(output / "meta.json", status="started")
    manifest = []
    try:
        for clip, name in zip(settings["clips"], names):
            source = REPO_ROOT / clip["recording"]
            data, collection = load_recording(source)
            result = write_mp4(output / name, gameplay_frames(data, collection, fps, scale), fps, ffmpeg)
            manifest.append(dict(file=name, source=display_path(source), source_sha256=sha256(source),
                                 method=collection["run_config"]["method"], seed=collection["seed"],
                                 world_seed=int(data["world_seed"]), **result))
            print(f"[make_demo] {output / name}: {result['frames']} frames", flush=True)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        meta.finish(output / "meta.json", status="complete", n_videos=len(manifest))
    except BaseException as error:
        meta.finish(output / "meta.json", status="failed", error=f"{type(error).__name__}: {error}",
                    n_videos=len(manifest))
        raise


if __name__ == "__main__":
    main()
