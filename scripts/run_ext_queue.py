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
"""

import argparse
import json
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
        cfg_path, seed = pending[0]
        key = f"{cfg_path}#{seed}"
        done.add(key)
        tag = f"{Path(cfg_path).stem}_s{seed}"
        _, run_dir, res_dir = paths(cfg_path, seed)
        state = res_dir / "execution.json"
        if lane != "eval" and state.is_file() and json.loads(state.read_text()).get("training_status") == "completed":
            log(f"SKIP {tag}: training already completed")
            if lane == "big":
                with LOCK:
                    eval_jobs.append(pending[0])
            continue
        wait_for(lane)
        phase = {"big": "train", "small": "all", "eval": "evaluate"}[lane]
        log(f"START {lane} {tag} phase={phase} (gpu free/ram avail MiB: {resources()})")
        t0 = time.time()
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
