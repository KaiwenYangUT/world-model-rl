"""Publish one shared-harness checkpoint at a time without losing older evaluations."""

import csv
from pathlib import Path

from rlproj.utils.csvlog import write_rows


def atomic_rows(path, rows, columns):
    pending = path.with_suffix(".tmp")
    write_rows(pending, rows, columns)
    pending.replace(path)


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


class CheckpointResults:
    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.summary_path = directory / "eval.csv"
        self.episodes_path = directory / "eval_episodes.csv"
        self.summaries = read_rows(self.summary_path)
        self.steps = {int(row["ckpt_env_steps"]) for row in self.summaries}
        # The summary is the commit marker. An interruption between the two renames can
        # leave extra episode rows, which are replaced on the next successful evaluation.
        self.episodes = [row for row in read_rows(self.episodes_path)
                         if int(row["ckpt_env_steps"]) in self.steps]
        if {int(row["ckpt_env_steps"]) for row in self.episodes} != self.steps:
            raise ValueError(f"Missing episode records for committed evaluations in {directory}")

    def add(self, step, summaries, episodes):
        if step in self.steps:
            return
        key = lambda row: int(row["ckpt_env_steps"])
        episode_rows = sorted(self.episodes + episodes, key=key)
        summary_rows = sorted(self.summaries + summaries, key=key)
        fields = ["ckpt_env_steps"] + [key for key in episodes[0] if key != "ckpt_env_steps"]
        atomic_rows(self.episodes_path, episode_rows, fields)
        atomic_rows(self.summary_path, summary_rows, "eval")
        self.episodes, self.summaries = episode_rows, summary_rows
        self.steps.add(step)
