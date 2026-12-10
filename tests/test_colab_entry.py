"""Mock Colab authorization, upload and process APIs; never install or train."""

import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch


class TestColabAutomaticEntry(unittest.TestCase):
    def test_one_run_then_restart_reuses_source_and_releases_only_on_success(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "notebooks/train_t34_colab.ipynb").read_text())
        code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code), 1)
        source = "".join(code[0]["source"])
        files = {
            "scripts/run_t34.py": b"# fixture",
            "requirements-dreamer-nvidia.lock": b"# fixture",
            "third_party/dreamerv3/dreamerv3/agent.py": b"# _wm_horizon_metrics fixture",
        }
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as z:
            for rel, data in files.items():
                z.writestr("world-model-rl/" + rel, data)
            z.writestr("world-model-rl/COLAB_SOURCE.json", json.dumps({
                "files": {rel: hashlib.sha256(data).hexdigest() for rel, data in files.items()}}))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = source.replace("/content/drive", str(base / "drive"))
            source = source.replace("/content/t34_workspace_auto", str(base / "workspace"))
            colab = types.ModuleType("google.colab")
            colab.files = types.SimpleNamespace(upload=Mock(return_value={"source.zip": payload.getvalue()}))
            colab.drive = types.SimpleNamespace(mount=lambda p: Path(p).mkdir(parents=True, exist_ok=True))
            colab.runtime = types.SimpleNamespace(unassign=Mock())
            google = types.ModuleType("google")
            google.__path__ = []
            google.colab = colab
            fail = False

            def process(cmd, **kwargs):
                if "venv" in cmd:
                    py = Path(cmd[-1]) / "bin/python"
                    py.parent.mkdir(parents=True, exist_ok=True)
                    py.touch()
                if any(str(x).endswith("scripts/run_t34.py") for x in cmd):
                    backup = Path(cmd[-1])
                    (backup / "progress.json").write_text(json.dumps({"status": "failed" if fail else "completed"}))
                    if fail:
                        raise subprocess.CalledProcessError(1, cmd)
                return subprocess.CompletedProcess(cmd, 0)

            with patch.dict(sys.modules, {"google": google, "google.colab": colab}), \
                    patch("subprocess.run", side_effect=process), \
                    patch("shutil.which", return_value="uv"), \
                    contextlib.redirect_stdout(io.StringIO()):
                exec(compile(source, "colab automatic entry", "exec"), {})
                exec(compile(source, "colab automatic entry", "exec"), {})
                self.assertEqual(colab.files.upload.call_count, 1)
                self.assertEqual(colab.runtime.unassign.call_count, 2)
                fail = True
                with self.assertRaises(subprocess.CalledProcessError):
                    exec(compile(source, "colab automatic entry", "exec"), {})
                self.assertEqual(colab.runtime.unassign.call_count, 2)


if __name__ == "__main__":
    unittest.main()
