"""Unattended T34 queue: smoke -> seeds 0/1/2 -> shared evaluation -> backup -> summary.

Run with Python 3.11 in the Dreamer environment. This does not reconnect Colab or
bypass runtime limits. Rerunning restores completed work; an interrupted training
attempt is preserved and restarted fresh, never resumed from agent-only copies.
"""

import argparse
import fcntl
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlproj.utils.config import load_config  # noqa: E402
from scripts.run_dreamer_experiment import Backup, execute, file_sha, paths, verify_grid, write_json  # noqa: E402


def model_sources(root):
    """Fingerprint training/evaluation semantics, independently of queue/UI revisions."""
    files = {p for folder in ("rlproj", "third_party/dreamerv3")
             for p in (root / folder).rglob("*.py") if "__pycache__" not in p.parts}
    files.update(root / "scripts" / name for name in
                 ("train_dreamer.py", "eval_dreamer.py", "dreamer_results.py", "wm_eval.py")
                 if (root / "scripts" / name).exists())
    return {p.relative_to(root).as_posix(): file_sha(p) for p in sorted(files)}


def validate_state(state, config, sources):
    if state["config_sha256"] != file_sha(config):
        raise ValueError("Existing run has a different experiment configuration; refusing to mix results")
    recorded = state.get("source_sha256", {})
    if any(recorded.get(p) != digest for p, digest in sources.items()):
        raise ValueError("Existing run used different model/environment/evaluation source code")


def tree_hashes(folder):
    return {p.relative_to(folder).as_posix(): file_sha(p)
            for p in sorted(folder.rglob("*")) if p.is_file()}


def restore_archive(root, target, rel, config, sources):
    archive = target / "run_and_results.tar.gz"
    meta = json.loads((target / "archive.json").read_text())
    if file_sha(archive) != meta["sha256"]:
        raise ValueError(f"Backup archive checksum failed: {archive}")
    for folder in ("runs", "results"):
        if (root / folder / rel).exists():
            raise FileExistsError(f"Refusing to overwrite local {folder}/{rel}")
    with tempfile.TemporaryDirectory(prefix="t34-restore-") as tmp:
        staging = Path(tmp)
        with tarfile.open(archive) as tar:
            state = json.load(tar.extractfile((Path("results") / rel / "execution.json").as_posix()))
            validate_state(state, config, sources)
            if state["training_status"] != "completed":
                raise ValueError("Archive is not a completed training run")
            allowed = [(staging / folder / rel).resolve() for folder in ("runs", "results")]
            for member in tar.getmembers():
                dest = (staging / member.name).resolve()
                if not (member.isfile() or member.isdir()) or not any(
                        dest == p or p in dest.parents for p in allowed):
                    raise ValueError(f"Unexpected path/link in backup: {member.name}")
            tar.extractall(staging, filter="data")
        for folder in ("runs", "results"):
            dst = root / folder / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staging / folder / rel), dst)


def restore_completed_results(root, target, rel, config, sources):
    marker = target / "complete.json"
    if not marker.exists():
        return False
    data = json.loads(marker.read_text())
    if data["config_sha256"] != file_sha(config) or data["model_sources"] != sources:
        raise ValueError("Completed seed belongs to a different configuration or source version")
    archive = target / "run_and_results.tar.gz"
    meta = json.loads((target / "archive.json").read_text())
    if (not archive.is_file() or archive.stat().st_size != meta["bytes"] or
            meta["sha256"] != data["archive_sha256"]):
        raise ValueError("Completed seed's archive is missing or its metadata changed")
    remote = target / "results"
    if tree_hashes(remote) != data["result_sha256"]:
        raise ValueError("Completed result-table backup checksum failed")
    result = root / "results" / rel
    if result.exists():
        if tree_hashes(result) != data["result_sha256"]:
            raise ValueError("Local results differ from the completed backup; refusing overwrite")
    else:
        result.parent.mkdir(parents=True, exist_ok=True)
        temporary = result.with_name("." + result.name + ".restore-" + uuid.uuid4().hex)
        try:
            shutil.copytree(remote, temporary)
            temporary.rename(result)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    return True


def publish_completed(root, config, cfg, seed, backup_dir, sources):
    run, result, rel = paths(root, cfg, seed)
    state = json.loads((result / "execution.json").read_text())
    validate_state(state, config, sources)
    assert state["training_status"] == state["evaluation_status"] == "completed"
    verify_grid(run, cfg)
    backup = Backup(root, backup_dir, rel, state["launch_id"])
    meta_file = backup.target / "archive.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    archive = backup.target / "run_and_results.tar.gz"
    if (meta.get("execution_sha256") != file_sha(result / "execution.json") or
            not archive.exists() or archive.stat().st_size != meta.get("bytes")):
        backup.final_archive()
        meta = json.loads(meta_file.read_text())
    # Publish a small result copy, then a commit marker. No partial result is skipped as done.
    temporary = backup.target / ("results.part-" + uuid.uuid4().hex)
    shutil.copytree(result, temporary)
    remote = backup.target / "results"
    if remote.exists():
        if tree_hashes(remote) != tree_hashes(result):
            raise ValueError("Previously published result files differ; refusing overwrite")
        shutil.rmtree(temporary)
    else:
        temporary.rename(remote)
    write_json(backup.target / "complete.json", dict(
        config_sha256=file_sha(config), model_sources=sources, seed=seed,
        archive_sha256=meta["sha256"], result_sha256=tree_hashes(remote),
    ))


def preserve_incomplete(root, backup_dir, rel, attempt):
    """Keep failed evidence; do not resume partial weights or discard user data."""
    for folder in ("runs", "results"):
        src = root / folder / rel
        if src.exists():
            dst = root / "runs/t34_incomplete" / attempt / folder / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
    remote = backup_dir / rel
    if remote.exists():
        dst = backup_dir / "incomplete_attempts" / attempt / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        remote.rename(dst)


def run_seed(root, config, seed, backup_dir, interval, retries, sources):
    cfg = load_config(config)
    run, result, rel = paths(root, cfg, seed)
    target = backup_dir / rel
    if restore_completed_results(root, target, rel, config, sources):
        print(f"[T34] seed {seed}: verified completed backup, skipped", flush=True)
        return
    local = result / "execution.json"
    remote = target / "execution.json"
    state = json.loads(local.read_text()) if local.exists() else (
        json.loads(remote.read_text()) if remote.exists() else None)
    if state is not None:
        validate_state(state, config, sources)
    if state and state["training_status"] == "completed":
        if not local.exists():
            restore_archive(root, target, rel, config, sources)
        verify_grid(run, cfg)
    elif state:
        preserve_incomplete(root, backup_dir, rel, uuid.uuid4().hex)
        state = None
    elif run.exists() or result.exists() or target.exists():
        raise FileExistsError("Unrecognized existing output: refusing automatic overwrite")
    if state is None:
        execute(root, config, seed, phase="train", backup_dir=backup_dir, interval=interval)
        state = json.loads(local.read_text())
    if state["evaluation_status"] != "completed":
        for attempt in range(retries + 1):
            try:
                execute(root, config, seed, phase="evaluate", backup_dir=backup_dir, interval=interval)
                break
            except (subprocess.CalledProcessError, OSError):
                if attempt == retries:
                    raise
                print(f"[T34] seed {seed}: retrying evaluation only", flush=True)
    publish_completed(root, config, cfg, seed, backup_dir, sources)


def pipeline(root, workflow, backup_dir, dry_run=False):
    cfg = load_config(workflow)
    experiment = (root / cfg["experiment_config"]).resolve()
    smoke = (root / cfg["smoke_config"]).resolve()
    seeds = cfg["seeds"]
    if seeds != [0, 1, 2] or root.resolve() not in experiment.parents or root.resolve() not in smoke.parents:
        raise ValueError("T34 requires seeds [0, 1, 2] and repository-local config files")
    interval, retries = int(cfg["backup_interval_seconds"]), int(cfg["evaluation_retries"])
    if interval < 1 or not 0 <= retries <= 2:
        raise ValueError("Invalid backup interval or evaluation retry limit")
    if dry_run:
        print("Smoke -> seed 0 train/eval/save -> seed 1 -> seed 2 -> summary")
        for config in (smoke, experiment):
            execute(root, config, 0, dry_run=True)
        return
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Use the Python 3.11 Dreamer environment")
    lockfile = root / "runs/colab_t34/pipeline.lock"
    lockfile.parent.mkdir(parents=True, exist_ok=True)
    with lockfile.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A T34 pipeline is already running in this workspace") from None
        backup_dir.mkdir(parents=True, exist_ok=True)
        progress = dict(status="running", stage="checking", seeds=seeds,
                        started_utc=datetime.now(timezone.utc).isoformat())

        def report(stage):
            progress["stage"] = stage
            progress["updated_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(backup_dir / "progress.json", progress)
            print("[T34]", stage, flush=True)

        sources = model_sources(root)
        try:
            # An all-completed restart can go directly to restoring small results/summary.
            exp_cfg = load_config(experiment)
            all_done = all((backup_dir / paths(root, exp_cfg, s)[2] / "complete.json").exists() for s in seeds)
            if not all_done:
                report("smoke")
                smoke_cfg = load_config(smoke)
                _, smoke_result, smoke_rel = paths(root, smoke_cfg, 0)
                state_file = smoke_result / "execution.json"
                state = json.loads(state_file.read_text()) if state_file.exists() else None
                if state:
                    validate_state(state, smoke, sources)
                if not state or state["training_status"] != "completed" or state["evaluation_status"] != "completed":
                    if state:
                        preserve_incomplete(root, backup_dir / "runtime_checks", smoke_rel, uuid.uuid4().hex)
                    execute(root, smoke, 0, backup_dir=backup_dir / "runtime_checks" / uuid.uuid4().hex,
                            interval=interval)
                else:
                    verify_grid(root / "runs" / smoke_rel, smoke_cfg)
            for seed in seeds:
                report(f"seed{seed}")
                run_seed(root, experiment, seed, backup_dir, interval, retries, sources)
            report("summary")
            subprocess.run([sys.executable, str(root / "plots/summarize_results.py"),
                            "--exp", exp_cfg["exp"]], cwd=root, check=True)
            summary = backup_dir / exp_cfg["exp"]
            summary.mkdir(exist_ok=True)
            for name in ("summary.csv", "summary.md"):
                shutil.copy2(root / "results" / exp_cfg["exp"] / name, summary / name)
            progress["status"] = "completed"
            report("completed")
        except BaseException as e:
            progress["status"] = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
            progress["error"] = repr(e)
            progress["traceback"] = traceback.format_exc()
            report(progress["stage"])
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", type=Path, default=ROOT / "configs/t34_pipeline.yaml")
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pipeline(ROOT, args.workflow.resolve(), args.backup_dir.resolve(), args.dry_run)


if __name__ == "__main__":
    main()
