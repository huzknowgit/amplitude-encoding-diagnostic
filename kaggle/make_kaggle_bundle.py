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

# NOTE: ``data`` is deliberately NOT a plain tree here. When Kaggle creates a
# dataset from an uploaded zip it recursively extracts nested archives AND
# auto-decompresses ``.gz`` files. The data cache is full of same-named ``.gz``
# files (the OpenML tree alone has 1046.gz in three folders; Fashion-MNIST ships
# both ``train-images-idx3-ubyte`` and its ``.gz``), which collide on
# decompression and fail the upload with "File already exists: ...". A nested
# ``.zip`` does NOT help -- Kaggle recurses into it. So the cache is packed into
# a single blob with a NON-archive extension (``data_cache.bin``); Kaggle does
# not recognize it as an archive and stores it verbatim. It is really a zip, and
# the notebook opens it with ``zipfile`` (which reads by content, not name) at
# runtime.
INCLUDE_TREES = ("src", "scripts")
# Only these data subtrees are shipped. The OpenML HTTP cache (``data/openml``)
# is deliberately NOT included: it is keyed by a URL scheme that changes across
# scikit-learn versions, so a cache built here is a miss on Kaggle's sklearn and
# triggers a download (which fails with Internet off). ``data/offline_raw`` is a
# version-independent NumPy cache the loaders prefer; ``data/FashionMNIST`` is a
# torchvision cache that sklearn version has no bearing on. Build offline_raw
# first with ``python scripts/build_offline_cache.py``.
DATA_SUBTREES = ("data/offline_raw", "data/FashionMNIST")
DATA_INNER_ZIP = "data_cache.bin"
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

    # Pack the data caches into an inner blob so Kaggle never sees the raw .gz
    # files (see the DATA_SUBTREES note above). It is stored uncompressed inside
    # the outer archive because its contents are already compressed.
    inner_zip = dist / DATA_INNER_ZIP
    data_files = 0
    with zipfile.ZipFile(inner_zip, "w", zipfile.ZIP_DEFLATED) as inner:
        for subtree in DATA_SUBTREES:
            root = _REPO_ROOT / subtree
            if not root.is_dir():
                print(f"  [warn] missing {subtree}/ -- skipping")
                continue
            for path in root.rglob("*"):
                if path.is_file() and _keep(path):
                    inner.write(path, path.relative_to(_REPO_ROOT).as_posix())
                    data_files += 1
    if data_files == 0:
        print("  [warn] no data cache packed -- did you run build_offline_cache.py?")

    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in unique:
            archive.write(path, path.relative_to(_REPO_ROOT).as_posix())
        if data_files:
            archive.write(inner_zip, DATA_INNER_ZIP, compress_type=zipfile.ZIP_STORED)

    if inner_zip.exists():
        inner_zip.unlink()

    size_mb = target.stat().st_size / 1e6
    print(
        f"wrote {target} ({len(unique)} files + {data_files} in {DATA_INNER_ZIP}, "
        f"{size_mb:.1f} MB)"
    )
    print("\nNext: upload it as a PRIVATE Kaggle Dataset named 'quantum2-a2',")
    print("then create a notebook from kaggle/a2_phase4_runner.ipynb.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
