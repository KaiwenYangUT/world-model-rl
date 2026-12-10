"""Run one fresh config/seed through the existing Dreamer train and shared eval scripts.

    venv_dreamer/bin/python scripts/run_dreamer_experiment.py --config CONFIG --seed 0 --dry-run
    venv_dreamer/bin/python scripts/run_dreamer_experiment.py --config CONFIG --seed 0

No algorithm or evaluation changes. Existing training directories are refused. Use
--phase evaluate to retry postprocessing/evaluation after a completed training run.
Optional backups copy only completed agent checkpoints while the child is running;
a full run archive is written only after all child processes have stopped.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlproj.utils.config import load_config  # noqa: E402
from rlproj.utils.meta import RunMeta  # noqa: E402


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=2, default=str) + "\n")
    part.replace(path)


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def paths(root, cfg, seed):
    for key in ("exp", "method"):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(cfg[key])):
            raise ValueError(f"{key} must be one directory name, without slashes")
    rel = Path(cfg["exp"]) / cfg["method"] / f"seed{seed}"
    return root / "runs" / rel, root / "results" / rel, rel


def commands(root, config, seed, phase, python=None):
    names = (["train_dreamer.py"] if phase == "train" else
             ["dreamer_results.py", "eval_dreamer.py"] if phase == "evaluate" else
             ["train_dreamer.py", "dreamer_results.py", "eval_dreamer.py"])
    return [[python or sys.executable, str(root / "scripts" / name),
             "--config", str(config), "--seed", str(seed)] for name in names]


def verify_grid(run_dir, cfg):
    interval, budget = int(cfg["ckpt_every_steps"]), int(cfg["dreamer_flags"]["run.steps"])
    expected = set(range(0, budget + 1, interval))
    complete = set()
    for p in (run_dir / "ckpt_steps").glob("step_*"):
        if not (p / "done").is_file() or not (p / "info.json").is_file():
            continue
        step = int(p.name.removeprefix("step_"))
        if int(json.loads((p / "info.json").read_text())["env_steps"]) != step:
            raise ValueError(f"Checkpoint step metadata mismatch: {p}")
        complete.add(step)
    missing = expected - complete
    if missing:
        raise ValueError(f"Training did not produce the complete step-checkpoint grid: {sorted(missing)}")
    return sorted(complete)


class Backup:
    def __init__(self, root, directory, rel, launch_id):
        self.root, self.rel = root, rel
        self.target = directory.resolve() / rel
        run = (root / "runs" / rel).resolve()
        if self.target == run or run in self.target.parents:
            raise ValueError("Backup must be outside the active run directory")
        self.target.mkdir(parents=True, exist_ok=True)
        owner = self.target / "backup_owner.json"
        if owner.exists():
            if json.loads(owner.read_text())["launch_id"] != launch_id:
                raise FileExistsError(f"Backup belongs to another launch: {self.target}")
        elif any(self.target.iterdir()):
            raise FileExistsError(f"Backup destination is not empty: {self.target}")
        else:
            write_json(owner, {"launch_id": launch_id})

    def checkpoints(self):
        run = self.root / "runs" / self.rel
        for src in sorted((run / "ckpt_steps").glob("step_*")):
            if not (src / "done").is_file() or not (src / "info.json").is_file():
                continue
            try:
                info = json.loads((src / "info.json").read_text())
                if int(info["env_steps"]) != int(src.name.removeprefix("step_")):
                    continue
            except (OSError, ValueError, KeyError):
                # The trainer writes info.json after elements creates the done marker.
                continue
            dst = self.target / "ckpt_steps" / src.name
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            part = dst.with_name(dst.name + ".part-" + uuid.uuid4().hex)
            try:
                shutil.copytree(src, part)
                part.replace(dst)
            finally:
                if part.exists():
                    shutil.rmtree(part)
        result = self.root / "results" / self.rel / "execution.json"
        if result.exists():
            write_json(self.target / "execution.json", json.loads(result.read_text()))

    def final_archive(self):
        # Called only after the child has exited; never archive an actively changing replay.
        self.checkpoints()
        archive = self.target / "run_and_results.tar.gz"
        part = archive.with_suffix(".gz.part")
        try:
            with tarfile.open(part, "w:gz", compresslevel=1) as tar:
                for folder in ("runs", "results"):
                    src = self.root / folder / self.rel
                    if src.exists():
                        tar.add(src, arcname=str(Path(folder) / self.rel))
            part.replace(archive)
            write_json(self.target / "archive.json", {
                "sha256": file_sha(archive), "bytes": archive.stat().st_size,
                "execution_sha256": file_sha(self.root / "results" / self.rel / "execution.json"),
                "note": "Archive of a stopped run, not a claim that training/evaluation completed. See execution.json.",
            })
        finally:
            part.unlink(missing_ok=True)


def run_child(cmd, root, backup=None, interval=300):
    proc = subprocess.Popen(cmd, cwd=root, start_new_session=True)
    next_backup = time.monotonic()
    try:
        while True:
            try:
                code = proc.wait(timeout=5)
                if code:
                    raise subprocess.CalledProcessError(code, cmd)
                return
            except subprocess.TimeoutExpired:
                if backup and time.monotonic() >= next_backup:
                    backup.checkpoints()
                    next_backup = time.monotonic() + interval
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def execute(root, config, seed, phase="all", backup_dir=None, interval=300, dry_run=False):
    cfg = load_config(config)
    run, result, rel = paths(root, cfg, seed)
    flags = cfg["dreamer_flags"]
    if flags.get("run.from_checkpoint"):
        raise ValueError("This launcher requires fresh initialization, not run.from_checkpoint")
    grid = int(cfg.get("ckpt_every_steps", 0))
    if grid <= 0 or int(flags["run.steps"]) % grid:
        raise ValueError("A positive ckpt_every_steps dividing run.steps is required")
    cmds = commands(root, config, seed, phase)
    for cmd in cmds:
        print(shlex.join(cmd), flush=True)
    if dry_run:
        print(f"Run: {run}\nResults: {result}\nNo files written or training started.")
        return
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Run with the project's Python 3.11 Dreamer environment")
    state_path = result / "execution.json"
    if phase != "evaluate":
        if run.exists() or result.exists():
            raise FileExistsError(f"Fresh training refuses existing output: {run} or {result}")
        result.mkdir(parents=True, exist_ok=False)
        state = RunMeta(cfg, str(config), "cuda (jax)").data
        state.update(launch_id=uuid.uuid4().hex, training_status="not_started",
                     evaluation_status="not_started", config_sha256=file_sha(config))
        state["source_sha256"] = {
            p.relative_to(root).as_posix(): file_sha(p)
            for folder in ("rlproj", "scripts", "third_party/dreamerv3")
            for p in sorted((root / folder).rglob("*.py")) if "__pycache__" not in p.parts
        }
        snapshot = root / "COLAB_SOURCE.json"
        state["colab_source_snapshot"] = json.loads(snapshot.read_text()) if snapshot.exists() else None
        try:
            state["nvidia_smi"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                text=True, stderr=subprocess.STDOUT).strip()
        except (OSError, subprocess.CalledProcessError) as e:
            state["nvidia_smi"] = str(e)
    else:
        state = json.loads(state_path.read_text())
        if state["training_status"] != "completed" or state["config_sha256"] != file_sha(config):
            raise ValueError("Evaluation requires this launch's completed training and unchanged config")
        verify_grid(run, cfg)
        if "error" in state:
            state.setdefault("previous_errors", []).append(state.pop("error"))
    backup = Backup(root, backup_dir, rel, state["launch_id"]) if backup_dir else None
    write_json(state_path, state)
    stage = "training_status" if phase != "evaluate" else "evaluation_status"
    try:
        for cmd in cmds:
            training = Path(cmd[1]).name == "train_dreamer.py"
            stage = "training_status" if training else "evaluation_status"
            state[stage] = "running"
            write_json(state_path, state)
            run_child(cmd, root, backup, interval)
            if training:
                state["complete_checkpoints"] = verify_grid(run, cfg)
                state["training_status"] = "completed"
                write_json(state_path, state)
        if phase != "train":
            state["evaluation_status"] = "completed"
    except BaseException as e:
        state[stage] = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
        state["error"] = repr(e)
        raise
    finally:
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(state_path, state)
        if backup:
            backup.final_archive()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    parser.add_argument("--phase", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument("--backup-interval", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.backup_interval < 1:
        parser.error("--backup-interval must be positive")
    execute(ROOT, args.config.resolve(), args.seed, args.phase,
            args.backup_dir, args.backup_interval, args.dry_run)


if __name__ == "__main__":
    main()
