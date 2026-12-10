"""Exercise launch isolation, failed evaluation retries, and cloud backup publication.

Tiny subprocess fixtures stand in for Dreamer; these tests never load a model or train.
"""

import contextlib
import io
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts.package_colab import ROOT_FILES, build_bundle
from scripts.run_dreamer_experiment import Backup, execute, paths


TRAIN = '''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--seed');a=p.parse_args()
root=Path(__file__).resolve().parents[1];cfg=json.loads(Path(a.config).read_text())
rel=Path(cfg['exp'])/cfg['method']/('seed'+a.seed)
run=root/'runs'/rel
with (root/'calls').open('a') as f:f.write('train\\n')
for step in range(0,cfg['dreamer_flags']['run.steps']+1,cfg['ckpt_every_steps']):
 d=run/'ckpt_steps'/('step_'+str(step));d.mkdir(parents=True)
 (d/'agent.pkl').write_bytes(b'fake model fixture, not a real checkpoint')
 (d/'info.json').write_text(json.dumps({'env_steps':step}))
 (d/'done').touch()
(run/'logdir').mkdir();(run/'logdir'/'fixture.txt').write_text('stopped fixture')
'''
EVAL = '''import argparse,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--seed');a=p.parse_args()
root=Path(__file__).resolve().parents[1];cfg=json.loads(Path(a.config).read_text())
with (root/'calls').open('a') as f:f.write('eval\\n')
if (root/'FAIL_EVAL').exists():sys.exit(7)
out=root/'results'/cfg['exp']/cfg['method']/('seed'+a.seed)
(out/'eval.csv').write_text('fixture only\\n')
'''
CONVERT = '''from pathlib import Path
with (Path(__file__).resolve().parents[1]/'calls').open('a') as f:f.write('convert\\n')
'''


class TestDreamerExperiment(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "project"
        self.root.mkdir()
        (self.root / "scripts").mkdir()
        for name, text in (("train_dreamer.py", TRAIN), ("eval_dreamer.py", EVAL),
                           ("dreamer_results.py", CONVERT)):
            (self.root / "scripts" / name).write_text(text)
        self.cfg = dict(exp="experiment", method="model", env={}, ckpt_every_steps=1000,
                        dreamer_flags={"run.steps": 2000})
        self.config = self.root / "config.yaml"
        self.config.write_text(json.dumps(self.cfg))
        self.run, self.result, self.rel = paths(self.root, self.cfg, 0)

    def tearDown(self):
        self.temp.cleanup()

    def launch(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            execute(self.root, self.config, 0, **kwargs)

    def test_fresh_pipeline_then_refuses_duplicate_training(self):
        self.launch()
        self.assertEqual((self.root / "calls").read_text().splitlines(), ["train", "convert", "eval"])
        state = json.loads((self.result / "execution.json").read_text())
        self.assertEqual(state["training_status"], "completed")
        self.assertEqual(state["evaluation_status"], "completed")
        self.assertEqual(state["complete_checkpoints"], [0, 1000, 2000])
        with self.assertRaises(FileExistsError):
            self.launch()
        self.assertEqual((self.root / "calls").read_text().count("train"), 1)

    def test_failed_evaluation_can_retry_without_training_again(self):
        (self.root / "FAIL_EVAL").touch()
        with self.assertRaises(Exception):
            self.launch()
        state = json.loads((self.result / "execution.json").read_text())
        self.assertEqual(state["training_status"], "completed")
        self.assertEqual(state["evaluation_status"], "failed")
        (self.root / "FAIL_EVAL").unlink()
        self.launch(phase="evaluate")
        self.assertEqual((self.root / "calls").read_text().count("train"), 1)
        self.assertEqual(json.loads((self.result / "execution.json").read_text())["evaluation_status"], "completed")

    def test_missing_checkpoints_are_not_marked_completed(self):
        train = self.root / "scripts/train_dreamer.py"
        train.write_text(TRAIN.replace("+1,cfg['ckpt_every_steps']", ",cfg['ckpt_every_steps']"))
        with self.assertRaisesRegex(ValueError, "complete step-checkpoint grid"):
            self.launch()
        state = json.loads((self.result / "execution.json").read_text())
        self.assertEqual(state["training_status"], "failed")
        self.assertFalse((self.result / "eval.csv").exists())

    def test_dry_run_writes_nothing_and_starts_no_process(self):
        before = sorted(p.relative_to(self.root) for p in self.root.rglob("*"))
        with patch("scripts.run_dreamer_experiment.subprocess.Popen") as child:
            self.launch(dry_run=True)
            child.assert_not_called()
        self.assertEqual(before, sorted(p.relative_to(self.root) for p in self.root.rglob("*")))

    def test_config_change_rejected_for_evaluation_retry(self):
        self.launch(phase="train")
        self.config.write_text(self.config.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "unchanged config"):
            self.launch(phase="evaluate")

    def test_backup_is_owned_and_archives_stopped_run_with_state(self):
        destination = Path(self.temp.name) / "drive"
        self.launch(backup_dir=destination)
        archive = destination / self.rel / "run_and_results.tar.gz"
        with tarfile.open(archive) as tar:
            state = json.load(tar.extractfile(f"results/{self.rel}/execution.json"))
            self.assertEqual(state["evaluation_status"], "completed")
            self.assertIn(f"runs/{self.rel}/ckpt_steps/step_2000/agent.pkl", tar.getnames())
        with self.assertRaises(FileExistsError):
            Backup(self.root, destination, self.rel, "a different launch")

    def test_incomplete_or_failed_checkpoint_copy_is_not_published(self):
        complete = self.run / "ckpt_steps/step_0"
        complete.mkdir(parents=True)
        (complete / "done").touch()  # info.json not yet written
        backup = Backup(self.root, Path(self.temp.name) / "drive", self.rel, "fixture")
        backup.checkpoints()
        self.assertFalse((backup.target / "ckpt_steps/step_0").exists())
        (complete / "info.json").write_text('{"env_steps":')
        backup.checkpoints()
        self.assertFalse((backup.target / "ckpt_steps/step_0").exists())
        (complete / "info.json").write_text('{"env_steps":0}')
        with patch("scripts.run_dreamer_experiment.shutil.copytree", side_effect=OSError("Drive failure")):
            with self.assertRaises(OSError):
                backup.checkpoints()
        self.assertFalse((backup.target / "ckpt_steps/step_0").exists())
        backup.checkpoints()
        self.assertTrue((backup.target / "ckpt_steps/step_0/done").is_file())

    def test_path_traversal_and_checkpoint_initialization_rejected(self):
        self.cfg["exp"] = "../other"
        self.config.write_text(json.dumps(self.cfg))
        with self.assertRaises(ValueError):
            self.launch(dry_run=True)
        self.cfg["exp"] = "experiment"
        self.cfg["dreamer_flags"]["run.from_checkpoint"] = "old-model"
        self.config.write_text(json.dumps(self.cfg))
        with self.assertRaises(ValueError):
            self.launch(dry_run=True)


class TestColabBundle(unittest.TestCase):
    def test_archive_includes_uncommitted_sources_but_not_private_or_model_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            for rel in (*ROOT_FILES, "notebooks/train_t34_colab.ipynb", "scripts/new_uncommitted.py",
                        "third_party/dreamerv3/dreamerv3/agent.py", "runs/model.pkl",
                        "world-model-rl-haozhe/private.py", ".git/config", "scripts/.env",
                        "scripts/__pycache__/private.py"):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("fixture")
            with contextlib.redirect_stdout(io.StringIO()):
                archive = build_bundle(root, Path(tmp) / "output")
            with zipfile.ZipFile(archive) as z:
                names = z.namelist()
                self.assertIn("world-model-rl/scripts/new_uncommitted.py", names)
                self.assertFalse(any(s in name for name in names for s in
                                     ("/runs/", "/.git/", "/world-model-rl-haozhe/", "/.env", "__pycache__")))
                manifest = json.loads(z.read("world-model-rl/COLAB_SOURCE.json"))
                import hashlib
                for rel, expected in manifest["files"].items():
                    self.assertEqual(hashlib.sha256(z.read("world-model-rl/" + rel)).hexdigest(), expected)


if __name__ == "__main__":
    unittest.main()
