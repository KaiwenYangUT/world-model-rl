"""Local job queue for the extension runs (real-experience actor branch), single GPU.

    venv_dreamer/bin/python scripts/run_ext_queue.py --plan runs/ext_queue/plan.json

Three lanes run side by side: "big" (size12m training, one at a time), "small" (size1m
train+eval) and "eval" (size12m evaluation after each big training run). Before a job starts,
the lane waits until enough GPU memory and RAM are free. The plan file is re-read whenever a
lane picks its next job, so pending jobs can be edited while the queue runs.

Failure handling: a failed training run with an upstream checkpoint (logdir/ckpt) is resumed
with scripts/train_dreamer.py (up to 2 times); off-grid step checkpoints written by a resume are
removed, and execution.json is marked completed so `--phase evaluate` accepts it. A failure
before any checkpoint deletes the partial output and restarts the run fresh once.

Extending a finished run to a larger budget (big lane): a job written as
[CONFIG, SEED, {"extend_from": SHORTER_CONFIG}] continues the run that SHORTER_CONFIG trained
(same exp/method/seed, so the same runs/ and results/ folders) until CONFIG's run.steps.
scripts/train_dreamer.py restarts from the last upstream checkpoint in logdir/ckpt, which is
usually a few thousand steps before the old budget; existing step checkpoints are never
overwritten, so the old evaluation points stay as they were. The old meta.json and
execution.json are kept as *_part1.json. Evaluation then runs scripts/eval_dreamer.py on all
step checkpoints and checks that rows up to the old budget equal the earlier eval_episodes.csv.
Training-log conversion (dreamer_results.py) is skipped for extended runs: its env-step
mapping assumes one uninterrupted process, so train_episodes.csv keeps the first part only.
"""

import argparse
import csv
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlproj.utils.config import load_config  # noqa: E402

PY = str(ROOT / "venv_dreamer" / "bin" / "python")
NEED = {"big": (7200, 6000), "small": (2600, 4000), "eval": (3200, 4000)}  # MiB GPU, MiB RAM
LOCK = threading.Lock()
ADMIT = threading.Lock()  # held ~150 s after each admission, until the new job has allocated
LOGDIR = ROOT / "runs" / "ext_queue"


def log(msg):
    line = f"{datetime.now():%m-%d %H:%M:%S} {msg}"
    with LOCK:
        print(line, flush=True)
        with open(LOGDIR / "queue.log", "a") as f:
            f.write(line + "\n")


def resources():
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                   "--format=csv,noheader,nounits"], text=True).split(",")
    used, total = int(gpu[0]), int(gpu[1])
    avail = 0
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            avail = int(line.split()[1]) // 1024
    return total - used, avail


def wait_for(lane):
    gneed, rneed = NEED[lane]
    while True:
        ADMIT.acquire()  # one admission at a time, so two jobs never count the same free memory
        gfree, ravail = resources()
        if gfree >= gneed and ravail >= rneed:
            threading.Timer(150, ADMIT.release).start()
            return
        ADMIT.release()
        time.sleep(30)


def paths(cfg_path, seed):
    cfg = load_config(cfg_path)
    rel = Path(cfg["exp"]) / cfg["method"] / f"seed{seed}"
    return cfg, ROOT / "runs" / rel, ROOT / "results" / rel


def run(cmd, tag):
    out = LOGDIR / f"{tag}.log"
    with open(out, "a") as f:
        f.write(f"\n=== {datetime.now():%m-%d %H:%M:%S} {' '.join(cmd)}\n")
        f.flush()
        return subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extend_train(cfg_path, seed, prev_cfg, tag):
    """Continue a finished run from prev_cfg's budget to cfg_path's budget (see module doc)."""
    cfg, run_dir, res_dir = paths(cfg_path, seed)
    pcfg, prun, _ = paths(prev_cfg, seed)
    assert prun == run_dir, (prun, run_dir)
    state_path = res_dir / "execution.json"
    state = json.loads(state_path.read_text())
    if state.get("extension", {}).get("training_status") == "completed":
        log(f"SKIP {tag}: extension already trained")
        return True
    if "extension" not in state:
        assert state["training_status"] == "completed", state["training_status"]
        assert state["config_sha256"] == file_sha(ROOT / prev_cfg), "first part used another config"
        for name in ("meta.json", "execution.json"):
            part1 = res_dir / name.replace(".json", "_part1.json")
            if not part1.exists():
                shutil.copy2(res_dir / name, part1)
        ckpt = run_dir / "logdir" / "ckpt"
        restart = pickle.load(open(ckpt / (ckpt / "latest").read_text().strip() / "step.pkl", "rb"))
        state["extension"] = {
            "from_config": prev_cfg, "from_config_sha256": state["config_sha256"],
            "from_budget": int(pcfg["dreamer_flags"]["run.steps"]),
            "restart_upstream_checkpoint_step": int(restart),
            "part1_files": ["meta_part1.json", "execution_part1.json"],
            "training_status": "running", "started": datetime.now().isoformat(timespec="seconds")}
        state_path.write_text(json.dumps(state, indent=2) + "\n")
    for attempt in range(3):
        if attempt:
            log(f"RESUME {tag} attempt {attempt}")
            wait_for("big")
        if run([PY, "scripts/train_dreamer.py", "--config", cfg_path, "--seed", str(seed)], tag) == 0:
            break
        log(f"FAIL {tag} extension attempt {attempt}")
    else:
        return False
    grid = int(cfg["ckpt_every_steps"])
    for p in (run_dir / "ckpt_steps").glob("step_*"):
        if int(p.name.removeprefix("step_")) % grid:
            shutil.rmtree(p)  # off-grid save made at the restart step
    budget = int(cfg["dreamer_flags"]["run.steps"])
    done = sorted(int(p.name.removeprefix("step_")) for p in (run_dir / "ckpt_steps").glob("step_*")
                  if (p / "done").is_file())
    missing = sorted(set(range(0, budget + 1, grid)) - set(done))
    if missing:
        raise RuntimeError(f"missing step checkpoints after extension: {missing}")
    state = json.loads(state_path.read_text())
    state.update(config=cfg, config_sha256=file_sha(ROOT / cfg_path), training_status="completed",
                 evaluation_status="not_started", complete_checkpoints=done)
    state["extension"].update(training_status="completed",
                              finished=datetime.now().isoformat(timespec="seconds"), attempts=attempt + 1)
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    return True


def extend_eval(cfg_path, seed, tag):
    """Shared evaluation of every step checkpoint of an extended run, with a part-1 check."""
    cfg, run_dir, res_dir = paths(cfg_path, seed)
    state_path = res_dir / "execution.json"
    old = res_dir / "eval_episodes.csv"
    keep = LOGDIR / f"{tag}_eval_episodes_part1.csv"
    if old.exists() and not keep.exists():
        shutil.copy2(old, keep)
    if run([PY, "scripts/eval_dreamer.py", "--config", cfg_path, "--seed", str(seed)], tag + "_eval"):
        return False
    budget1 = json.loads(state_path.read_text())["extension"]["from_budget"]
    def rows(path):
        return sorted(tuple(r.values()) for r in csv.DictReader(open(path))
                      if int(r["ckpt_env_steps"]) <= budget1)
    before, after = rows(keep), rows(old)
    state = json.loads(state_path.read_text())
    state["evaluation_status"] = "completed"
    state["extension"]["part1_eval_check"] = {
        "episodes_before": len(before), "episodes_after": len(after), "identical": before == after}
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    if before != after:
        log(f"WARN {tag}: re-evaluated part-1 rows differ from the earlier evaluation")
    return True


def mark_completed(cfg, run_dir, res_dir, resumes):
    grid = int(cfg["ckpt_every_steps"])
    for p in (run_dir / "ckpt_steps").glob("step_*"):
        if int(p.name.removeprefix("step_")) % grid:
            shutil.rmtree(p)  # off-grid save made when a resumed run restarted
    budget = int(cfg["dreamer_flags"]["run.steps"])
    done = sorted(int(p.name.removeprefix("step_")) for p in (run_dir / "ckpt_steps").glob("step_*")
                  if (p / "done").is_file())
    missing = sorted(set(range(0, budget + 1, grid)) - set(done))
    if missing:
        raise RuntimeError(f"missing step checkpoints after resume: {missing}")
    state_path = res_dir / "execution.json"
    state = json.loads(state_path.read_text())
    state.update(training_status="completed", complete_checkpoints=done,
                 resumed_from_upstream_checkpoint=resumes)
    state.setdefault("previous_errors", []).append(state.pop("error", None))
    state_path.write_text(json.dumps(state, indent=2) + "\n")


def train(cfg_path, seed, tag, phase):
    cfg, run_dir, res_dir = paths(cfg_path, seed)
    code = run([PY, "scripts/run_dreamer_experiment.py", "--config", cfg_path, "--seed", str(seed),
                "--phase", phase], tag)
    if code == 0:
        return True
    log(f"FAIL {tag} exit {code}")
    if (run_dir / "logdir" / "ckpt" / "latest").is_file():
        for attempt in (1, 2):
            log(f"RESUME {tag} attempt {attempt} from upstream checkpoint")
            wait_for("big" if "size12m" in cfg_path else "small")
            if run([PY, "scripts/train_dreamer.py", "--config", cfg_path, "--seed", str(seed)], tag) == 0:
                mark_completed(cfg, run_dir, res_dir, attempt)
                if phase == "all":
                    return run([PY, "scripts/run_dreamer_experiment.py", "--config", cfg_path,
                                "--seed", str(seed), "--phase", "evaluate"], tag) == 0
                return True
            log(f"FAIL {tag} resume attempt {attempt}")
        return False
    if not tag.endswith("_retry"):
        log(f"RESTART {tag} fresh (no checkpoint yet)")
        shutil.rmtree(run_dir, ignore_errors=True)
        shutil.rmtree(res_dir, ignore_errors=True)
        return train(cfg_path, seed, tag + "_retry", phase)
    return False


def lane_worker(lane, plan_path, eval_jobs):
    done = set()
    while True:
        plan = json.loads(Path(plan_path).read_text())
        pending = [j for j in plan.get(lane, []) if f"{j[0]}#{j[1]}" not in done]
        if lane == "eval":
            with LOCK:
                pending = [j for j in eval_jobs if f"{j[0]}#{j[1]}" not in done]
            if not pending:
                if plan.get("_stop_eval_when_idle") and all_trains_done(plan):
                    return
                time.sleep(60)
                continue
        elif not pending:
            log(f"lane {lane}: plan exhausted")
            return
        cfg_path, seed = pending[0][:2]
        extend = pending[0][2]["extend_from"] if len(pending[0]) > 2 else None
        key = f"{cfg_path}#{seed}"
        done.add(key)
        tag = f"{Path(cfg_path).stem}_s{seed}"
        _, run_dir, res_dir = paths(cfg_path, seed)
        state = res_dir / "execution.json"
        if lane != "eval" and not extend and state.is_file() and json.loads(state.read_text()).get("training_status") == "completed":
            log(f"SKIP {tag}: training already completed")
            if lane == "big":
                with LOCK:
                    eval_jobs.append(pending[0])
            continue
        wait_for(lane)
        phase = {"big": "train", "small": "all", "eval": "evaluate"}[lane]
        log(f"START {lane} {tag} phase={phase} (gpu free/ram avail MiB: {resources()})")
        t0 = time.time()
        if extend:
            tag += "_extend"
            ok = extend_train(cfg_path, seed, extend, tag) if lane != "eval" else extend_eval(cfg_path, seed, tag)
        else:
            ok = train(cfg_path, seed, tag, phase) if lane != "eval" else run(
                [PY, "scripts/run_dreamer_experiment.py", "--config", cfg_path, "--seed", str(seed),
                 "--phase", "evaluate"], tag + "_eval") == 0
        log(f"{'DONE' if ok else 'GAVE UP'} {lane} {tag} in {(time.time() - t0) / 3600:.2f} h")
        if ok and lane == "big":
            with LOCK:
                eval_jobs.append(pending[0])


def all_trains_done(plan):
    return False


def watchdog():
    while True:
        gfree, ravail = resources()
        level = "ALERT" if gfree < 600 or ravail < 3000 else "res"
        with open(LOGDIR / "resources.log", "a") as f:
            f.write(f"{datetime.now():%m-%d %H:%M:%S} {level} gpu_free={gfree}MiB ram_avail={ravail}MiB\n")
        if level == "ALERT":
            log(f"ALERT low resources: gpu_free={gfree}MiB ram_avail={ravail}MiB")
        time.sleep(60)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True)
    args = p.parse_args()
    LOGDIR.mkdir(parents=True, exist_ok=True)
    eval_jobs = []
    threading.Thread(target=watchdog, daemon=True).start()
    lanes = [threading.Thread(target=lane_worker, args=(lane, args.plan, eval_jobs))
             for lane in ("big", "small")]
    ev = threading.Thread(target=lane_worker, args=("eval", args.plan, eval_jobs), daemon=True)
    for t in lanes:
        t.start()
    ev.start()
    for t in lanes:
        t.join()
    # Keep evaluating until every finished big run has been evaluated.
    while True:
        with LOCK:
            remaining = len(eval_jobs)
        time.sleep(60)
        if not ev.is_alive():
            break
        if (LOGDIR / "stop").exists():
            break
        with open(LOGDIR / "queue.log") as f:
            text = f.read()
        if text.count("DONE eval") + text.count("GAVE UP eval") >= remaining:
            break
    log("queue finished")


if __name__ == "__main__":
    main()
