"""Package the repo into a zip to upload as a Kaggle Dataset.

The Phase 4 arms run for far longer than a laptop session, so they are run on
Kaggle instead: a committed notebook ("Save & Run All") executes on Kaggle's
servers with the local machine off. This script builds the single artifact that
has to travel.

What goes in, and why:

- ``src/``, ``scripts/`` -- the code the arms run.
- ``data/`` -- the OpenML and Fashion-MNIST caches. Shipping these means the
  notebook needs **no internet**, which matters because the alternative is
  re-fetching 20-odd OpenML datasets inside every session and failing halfway
  through one.
- ``outputs/`` -- only the small result CSVs, so a hosted run resumes from work
  already done locally rather than repeating it.

Everything else (``.git``, notebooks, docs, caches, the paper) is excluded: it
is either large, irrelevant to the arms, or both.

    python kaggle/make_kaggle_bundle.py

Then upload ``dist/quantum2_kaggle_bundle.zip`` at kaggle.com/datasets/new as a
**private** dataset named ``quantum2-a2`` (the notebook expects that slug; pass
``--name`` here and edit the notebook if you want another).
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

INCLUDE_TREES = ("src", "scripts", "data")
INCLUDE_GLOBS = (
    "outputs/a2_angle/*.csv",
    "outputs/a2_phase4/*.csv",
    "outputs/a2_phase4/*.json",
    "outputs/a2_phase3/*.csv",
    "outputs/a1_suite/**/*.csv",
    "outputs/a1_expanded/**/*.csv",
    "requirements.txt",
)
EXCLUDE_PARTS = ("__pycache__", ".pytest_cache", ".git", ".ipynb_checkpoints")


def _keep(path: Path) -> bool:
    return not any(part in EXCLUDE_PARTS for part in path.parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="quantum2_kaggle_bundle")
    args = parser.parse_args()

    dist = _REPO_ROOT / "dist"
    dist.mkdir(exist_ok=True)
    target = dist / f"{args.name}.zip"

    members: list[Path] = []
    for tree in INCLUDE_TREES:
        root = _REPO_ROOT / tree
        if not root.is_dir():
            print(f"  [warn] missing {tree}/ -- skipping")
            continue
        members += [p for p in root.rglob("*") if p.is_file() and _keep(p)]
    for pattern in INCLUDE_GLOBS:
        members += [p for p in _REPO_ROOT.glob(pattern) if p.is_file() and _keep(p)]

    seen, unique = set(), []
    for path in members:
        if path not in seen:
            seen.add(path)
            unique.append(path)

    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in unique:
            archive.write(path, path.relative_to(_REPO_ROOT).as_posix())

    size_mb = target.stat().st_size / 1e6
    print(f"wrote {target} ({len(unique)} files, {size_mb:.1f} MB)")
    print("\nNext: upload it as a PRIVATE Kaggle Dataset named 'quantum2-a2',")
    print("then create a notebook from kaggle/a2_phase4_runner.ipynb.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
