"""Build a small local source snapshot for Colab, including uncommitted code.

    python scripts/package_colab.py

Only explicitly selected project source files are included. No .git, runs, models,
virtual environments or private experiment directories are scanned or uploaded.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("rlproj", "scripts", "configs", "plots", "third_party/dreamerv3",
               "third_party/patches", "notebooks")
SOURCE_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".md", ".txt", ".lock", ".patch", ".ipynb"}
ROOT_FILES = ("README.md", "PLAN.md", "CONTRIBUTING.md", ".gitmodules",
              "third_party/PATCHES.md", "results/stage0/random_episodes.csv")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_output(root, *args):
    try:
        return subprocess.check_output(["git", "-C", str(root), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_files(root):
    files = {root / name for name in ROOT_FILES}
    files.update(root.glob("requirements*.txt"))
    files.update(root.glob("requirements*.lock"))
    for folder in SOURCE_DIRS:
        for p in (root / folder).rglob("*"):
            if any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts):
                continue
            if p.is_file() and p.suffix in SOURCE_SUFFIXES:
                files.add(p)
    for p in sorted(files):
        if p.is_symlink() or not p.is_file():
            raise ValueError(f"Missing source file or unexpected symlink: {p}")
        yield p


def build_bundle(root, output):
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "t34_colab_source.zip"
    manifest = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        git_commit=git_output(root, "rev-parse", "HEAD"),
        git_status=git_output(root, "status", "--porcelain", "--untracked-files=no"),
        dreamerv3_commit=git_output(root / "third_party/dreamerv3", "rev-parse", "HEAD"),
        note="Working-tree source bytes, including the already-applied Dreamer report patch; no Git history.",
        files={},
    )
    temporary = archive.with_suffix(".zip.part")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in source_files(root):
                rel = p.relative_to(root).as_posix()
                data = p.read_bytes()
                manifest["files"][rel] = hashlib.sha256(data).hexdigest()
                z.writestr("world-model-rl/" + rel, data)
            z.writestr("world-model-rl/COLAB_SOURCE.json", json.dumps(manifest, indent=2) + "\n")
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    shutil.copy2(root / "notebooks/train_t34_colab.ipynb", output / "train_t34_colab.ipynb")
    print(f"Source: {archive} ({archive.stat().st_size / 1024**2:.1f} MiB)")
    print(f"Upload notebook: {output / 'train_t34_colab.ipynb'}")
    print(f"Snapshot: {len(manifest['files'])} files; SHA-256 {sha256(archive)}")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/colab_t34")
    args = parser.parse_args()
    build_bundle(ROOT, args.output_dir.resolve())


if __name__ == "__main__":
    main()
