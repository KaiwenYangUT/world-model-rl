"""Run or recover one teammate's DoorKey queue from configs/doorkey_overnight.yaml."""

import argparse
import datetime as dt
import fcntl
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ruamel.yaml import YAML

from rlproj.adapters import RandomAdapter
from rlproj.envs.tasks import make_env
from rlproj.eval.checkpoints import CheckpointResults, read_rows
from rlproj.eval.harness import evaluate, summarize
from rlproj.utils.config import load_config
from rlproj.utils.meta import RunMeta


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def deadline(value):
    stamp = dt.datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Include an offset in --until, for example 2026-12-16T18:00:00-05:00")
    return stamp


def methods_for(plan, role, with_scale, with_residual):
    methods = list(plan["queues"][role])
    if with_scale:
        methods.append("dreamerv3_size1m")
    if with_residual:
        methods.append("ppo_residual_cnn")
    return methods


def job_config(plan, method, device, smoke=False):
    cfg = {key: plan[key] for key in ("exp", "env", "total_steps")}
    cfg.update(method=method, checkpoint_progress=True, eval=dict(plan["eval"]))
    spec = plan["methods"].get(method, {})
    if "dreamer_flags" in spec:
        flags = dict(spec["dreamer_flags"])
        cfg["dreamer_flags"] = flags
        flags["jax.platform"] = device
        if smoke:
            flags["run.train_ratio"] = 4
            cfg["total_steps"] = 1200
            cfg["eval"]["every"] = 600
            if device == "cpu":
                flags.update(configs=["size1m"], batch_size=1, batch_length=16, report_length=16)
                cfg["total_steps"] = 400
                cfg["eval"]["every"] = 200
        flags["run.steps"] = cfg["total_steps"]
        cfg["ckpt_every_steps"] = cfg["eval"]["every"]
    elif method != "random":
        cfg.update(plan["sb3"], **spec)
        cfg["device"] = device
        if smoke:
            cfg["total_steps"] = 1024
            cfg["eval"]["every"] = 512
    if smoke:
        cfg["exp"] += "_smoke"
        cfg["eval"].update(n_episodes=2, n_envs=2)
    return cfg


def freeze_config(path, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if cfg != load_config(path):
            raise RuntimeError(f"Queue config changed for existing job {path}; use its original settings")
        return
    pending = path.with_suffix(".tmp")
    with pending.open("w") as file:
        YAML(typ="safe").dump(cfg, file)
    pending.replace(path)


def random_eval(cfg, path, seed, results_path):
    results = CheckpointResults(results_path)
    if 0 in results.steps:
        return
    env = make_env(cfg["env"])
    n_actions = env.action_space.n
    env.close()
    adapter = RandomAdapter(n_actions)
    ev = cfg["eval"]
    meta = RunMeta(cfg, config_path=str(path))
    meta.data["seed"] = seed
    rows, episodes = [], []
    for split in ev["splits"]:
        batch = evaluate(adapter, cfg["env"], split, ev["n_episodes"], ev["rng_seed"],
                         n_envs=ev["n_envs"])
        rows += summarize(batch, cfg["env"], exp=cfg["exp"], method=cfg["method"], seed=seed,
                          ckpt_env_steps=0, wall_clock_s=0)
        episodes += [dict(row, ckpt_env_steps=0) for row in batch]
    results.add(0, rows, episodes)
    meta.finish(results_path / "meta.json")
    print("[eval] wrote the random reference", flush=True)


def stop_process(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_stage(script, config_path, seed, log, journal, cutoff):
    remaining = None if cutoff is None else (cutoff - utc_now()).total_seconds()
    if remaining is not None and remaining <= 0:
        return False
    command = [sys.executable, "-u", str(ROOT / "scripts" / script),
               "--config", str(config_path), "--seed", str(seed)]
    if script == "train_sb3.py":
        command.append("--no-eval")
    journal("start", stage=script, seed=seed, log=str(log.relative_to(ROOT)))
    with log.open("a") as file:
        file.write(f"\n[{utc_now().isoformat()}] {script} seed {seed}\n")
        file.flush()
        process = subprocess.Popen(command, cwd=ROOT, stdout=file, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            remaining = None if cutoff is None else max(0, (cutoff - utc_now()).total_seconds())
            status = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            stop_process(process)
            journal("cutoff", stage=script, seed=seed)
            return False
        except KeyboardInterrupt:
            stop_process(process)
            journal("interrupted", stage=script, seed=seed)
            raise
    journal("finish", stage=script, seed=seed, exit_code=status)
    return status == 0


def checkpoint_exists(run_dir, dreamer):
    if dreamer:
        return any((path.parent / "done").is_file()
                   for path in run_dir.glob("ckpt_steps/step_*/info.json"))
    return any(path.with_suffix(".zip").is_file()
               for path in run_dir.glob("ckpt/step_*.json"))


def complete(cfg, summary):
    steps = {int(row["ckpt_env_steps"]) for row in read_rows(summary)}
    target = 0 if cfg["method"] == "random" else cfg["total_steps"]
    return target in steps


def run_job(cfg, seed, queue_dir, cutoff, journal, collect=False):
    method = cfg["method"]
    run_dir = ROOT / "runs" / cfg["exp"] / method / f"seed{seed}"
    results_dir = ROOT / "results" / cfg["exp"] / method / f"seed{seed}"
    config_path = queue_dir / f"{cfg['exp']}_{method}.yaml"
    freeze_config(config_path, cfg)
    evaluated = results_dir / "eval.csv"
    dreamer = "dreamer_flags" in cfg
    if complete(cfg, evaluated):
        if (collect and dreamer and not (results_dir / "train_episodes.csv").is_file()
                and any(run_dir.glob("episodes/train*.jsonl"))):
            run_stage("dreamer_results.py", config_path, seed, run_dir / "episodes.log",
                      journal, cutoff)
        journal("already_complete", exp=cfg["exp"], method=method, seed=seed)
        return True
    if method == "random":
        random_eval(cfg, config_path, seed, results_dir)
        return True

    run_dir.mkdir(parents=True, exist_ok=True)
    def stage(script, log, until):
        return run_stage(script, config_path, seed, run_dir / log, journal, until)
    marker = run_dir / "train.started"
    if not collect and not marker.exists():
        reserve = dt.timedelta(minutes=12 if dreamer else 4)
        train_cutoff = cutoff - reserve
        if utc_now() >= train_cutoff:
            journal("training_window_closed", exp=cfg["exp"], method=method, seed=seed)
        else:
            marker.touch(exist_ok=False)
            stage("train_dreamer.py" if dreamer else "train_sb3.py", "train.log", train_cutoff)
    if checkpoint_exists(run_dir, dreamer):
        stage("eval_dreamer.py" if dreamer else "eval.py", "eval.log", cutoff)
    if dreamer and any(run_dir.glob("episodes/train*.jsonl")):
        stage("dreamer_results.py", "episodes.log", cutoff)
    finished = complete(cfg, evaluated)
    journal("complete" if finished else "partial", exp=cfg["exp"], method=method, seed=seed,
            eval_steps=sorted({int(row["ckpt_env_steps"]) for row in read_rows(evaluated)}))
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/doorkey_overnight.yaml")
    parser.add_argument("--role", choices=("cosmo", "haozhe"), required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--until", help="Override the results freeze. ISO 8601 with UTC offset.")
    parser.add_argument("--with-scale", action="store_true",
                        help="After the primary Dreamer queue, add matched size1m runs")
    parser.add_argument("--with-residual", action="store_true",
                        help="After the main SB3 queue, add the PPO encoder ablation")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--collect", action="store_true",
                      help="Score saved checkpoints without launching training or applying a deadline")
    args = parser.parse_args()
    if args.role == "haozhe" and args.device == "mps":
        parser.error("Dreamer uses CUDA or CPU on the team machines")
    if args.with_scale and args.role != "haozhe":
        parser.error("--with-scale is for Haozhe's Dreamer queue")
    if args.with_residual and args.role != "cosmo":
        parser.error("--with-residual is for Cosmo's SB3 queue")
    plan = load_config(args.config)
    cutoff = deadline(args.until or plan["cutoff"])
    methods = methods_for(plan, args.role, args.with_scale, args.with_residual)
    print(f"{args.role}: {' -> '.join(methods)}, seeds {plan['seeds']}, cutoff {cutoff.isoformat()}",
          flush=True)
    if args.inspect:
        return

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)

    queue_dir = ROOT / "runs" / plan["exp"] / "queue" / args.role
    queue_dir.mkdir(parents=True, exist_ok=True)

    def journal(event, **details):
        record = dict(time=utc_now().isoformat(timespec="seconds"), event=event, **details)
        with (queue_dir / "events.jsonl").open("a") as file:
            file.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    with (queue_dir / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{args.role}'s queue is already active") from None
        primary_complete = True
        ppo_complete = True
        for method in methods:
            if method == "dreamerv3_size1m" and not primary_complete and not args.collect:
                journal("skip_scale", reason="primary Dreamer queue incomplete")
                break
            if method == "ppo_residual_cnn" and not ppo_complete and not args.collect:
                journal("skip_residual", reason="PPO control queue incomplete")
                break
            if not args.collect:
                if method == "dreamerv3_size1m" and cutoff - utc_now() < dt.timedelta(minutes=25):
                    journal("skip_scale", reason="less than 25 minutes to the freeze")
                    break
                if method != "random" and not run_job(
                    job_config(plan, method, args.device, smoke=True), 0, queue_dir, cutoff, journal
                ):
                    if method in ("ppo_lstm", "ppo_residual_cnn"):
                        journal("skip_failed_smoke", method=method)
                        continue
                    raise SystemExit(f"{method} smoke did not complete. See the stage logs.")
                if args.smoke:
                    continue
            cfg = job_config(plan, method, args.device)
            for seed in ([0] if method == "random" else plan["seeds"]):
                if not args.collect and utc_now() >= cutoff:
                    journal("freeze", cutoff=cutoff.isoformat())
                    return
                done = run_job(cfg, seed, queue_dir, None if args.collect else cutoff, journal,
                               collect=args.collect)
                if method == "dreamerv3_size12m":
                    primary_complete = primary_complete and done
                if method == "ppo_cnn":
                    ppo_complete = ppo_complete and done


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
