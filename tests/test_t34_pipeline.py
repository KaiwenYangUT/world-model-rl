"""Run the unattended queue with tiny subprocess fixtures, never actual models."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.run_dreamer_experiment import execute
from scripts.run_t34 import pipeline
from tests.test_dreamer_experiment import CONVERT, EVAL, TRAIN


class TestT34Pipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "project"
        self.drive = Path(self.temp.name) / "drive"
        (self.root / "scripts").mkdir(parents=True)
        (self.root / "configs").mkdir()
        (self.root / "plots").mkdir()
        for name, source in (("train_dreamer.py", TRAIN), ("dreamer_results.py", CONVERT),
                             ("eval_dreamer.py", EVAL)):
            (self.root / "scripts" / name).write_text(source)
        summary = '''import argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--exp');a=p.parse_args()
out=Path(__file__).resolve().parents[1]/'results'/a.exp
(out/'summary.csv').write_text('test fixture only\\n')
(out/'summary.md').write_text('test fixture only\\n')
'''
        (self.root / "plots/summarize_results.py").write_text(summary)
        formal = dict(exp="experiment", method="model", env={}, ckpt_every_steps=1000,
                      dreamer_flags={"run.steps": 2000})
        self.config = self.root / "configs/formal.yaml"
        self.config.write_text(json.dumps(formal))
        (self.root / "configs/smoke.yaml").write_text(json.dumps({**formal, "exp": "smoke"}))
        self.workflow = self.root / "configs/pipeline.yaml"
        self.workflow.write_text(json.dumps(dict(
            experiment_config="configs/formal.yaml", smoke_config="configs/smoke.yaml",
            seeds=[0, 1, 2], backup_interval_seconds=1, evaluation_retries=1,
        )))

    def tearDown(self):
        self.temp.cleanup()

    def run_queue(self):
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline(self.root, self.workflow, self.drive)

    def calls(self):
        p = self.root / "calls"
        return p.read_text().splitlines() if p.exists() else []

    def test_entire_queue_and_same_workspace_restart_skip_completed_models(self):
        self.run_queue()
        self.assertEqual(self.calls(), ["train", "convert", "eval"] * 4)
        self.assertEqual(json.loads((self.drive / "progress.json").read_text())["status"], "completed")
        for seed in range(3):
            self.assertTrue((self.drive / f"experiment/model/seed{seed}/complete.json").is_file())
        self.run_queue()
        self.assertEqual(self.calls().count("train"), 4)

    def test_new_runtime_restores_only_completed_results_without_retraining(self):
        self.run_queue()
        old_root = self.root
        new_root = Path(self.temp.name) / "new_runtime"
        for folder in ("scripts", "configs", "plots"):
            shutil.copytree(old_root / folder, new_root / folder)
        self.root = new_root
        self.workflow = new_root / "configs/pipeline.yaml"
        self.run_queue()
        self.assertFalse((new_root / "calls").exists())
        self.assertFalse((new_root / "runs/experiment").exists())
        self.assertTrue((new_root / "results/experiment/model/seed2/eval.csv").exists())

    def test_completed_training_is_restored_and_evaluated_without_training_again(self):
        with contextlib.redirect_stdout(io.StringIO()):
            execute(self.root, self.config, 0, phase="train", backup_dir=self.drive)
        shutil.rmtree(self.root / "runs/experiment")
        shutil.rmtree(self.root / "results/experiment")
        self.run_queue()
        # Original seed0 training + smoke + seeds1/2. Restored seed0 only runs evaluation.
        self.assertEqual(self.calls().count("train"), 4)
        self.assertTrue((self.drive / "experiment/model/seed0/complete.json").exists())

    def test_interrupted_attempt_is_preserved_and_restarted_fresh(self):
        with contextlib.redirect_stdout(io.StringIO()):
            execute(self.root, self.config, 0, phase="train", backup_dir=self.drive)
        state_file = self.root / "results/experiment/model/seed0/execution.json"
        state = json.loads(state_file.read_text())
        old_launch = state["launch_id"]
        state["training_status"] = "interrupted"
        state_file.write_text(json.dumps(state))
        self.run_queue()
        self.assertEqual(self.calls().count("train"), 5)
        self.assertTrue(list((self.drive / "incomplete_attempts").rglob("agent.pkl")))
        new_state = json.loads(state_file.read_text())
        self.assertNotEqual(old_launch, new_state["launch_id"])
        self.assertEqual(new_state["training_status"], "completed")

    def test_transient_evaluation_failure_retries_without_retraining(self):
        text = EVAL.replace("if (root/'FAIL_EVAL').exists():sys.exit(7)",
            "if cfg['exp']=='experiment' and (root/'FAIL_ONCE').exists():\n"
            " (root/'FAIL_ONCE').unlink();sys.exit(7)")
        (self.root / "scripts/eval_dreamer.py").write_text(text)
        (self.root / "FAIL_ONCE").touch()
        self.run_queue()
        self.assertEqual(self.calls().count("train"), 4)
        self.assertEqual(self.calls().count("eval"), 5)

    def test_corrupted_completed_results_stop_instead_of_silently_retraining(self):
        self.run_queue()
        (self.drive / "experiment/model/seed0/results/eval.csv").write_text("corrupted")
        with self.assertRaisesRegex(ValueError, "checksum failed"):
            self.run_queue()
        self.assertEqual(self.calls().count("train"), 4)
        self.assertEqual(json.loads((self.drive / "progress.json").read_text())["status"], "failed")

    def test_smoke_failure_prevents_all_formal_training(self):
        train = TRAIN.replace("import argparse,json", "import argparse,json,sys")
        train = train.replace("run=root/'runs'/rel", "run=root/'runs'/rel\nif cfg['exp']=='smoke':sys.exit(3)")
        (self.root / "scripts/train_dreamer.py").write_text(train)
        with self.assertRaises(Exception):
            self.run_queue()
        self.assertFalse((self.root / "runs/experiment").exists())
        progress = json.loads((self.drive / "progress.json").read_text())
        self.assertEqual(progress["status"], "failed")
        self.assertEqual(progress["stage"], "smoke")


if __name__ == "__main__":
    unittest.main()
