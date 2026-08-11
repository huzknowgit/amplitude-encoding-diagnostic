"""Populate the version-independent offline raw cache (A2 Phase 4 / Kaggle).

Runs each network-backed dataset loader once so it materializes its raw arrays
into ``data/offline_raw/<name>.npz`` (see ``datasets/offline_raw.py``). Run this
locally, where the OpenML data is reachable (either over the network or via an
existing scikit-learn cache); afterwards the bundle can ship the ``.npz`` files
and the Kaggle runner needs no OpenML access and no matching sklearn version.

Datasets sourced from scikit-learn builtins (digits, breast_cancer) or a
torchvision cache (fashion_mnist) are skipped -- they need no network.

    python scripts/build_offline_cache.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

warnings.filterwarnings("ignore")

from qnn_vs_classical.datasets import ALL_DATASETS, load_dataset  # noqa: E402
from qnn_vs_classical.datasets.offline_raw import load_raw, raw_path  # noqa: E402

# Sourced without network; no offline cache entry is expected or needed.
NO_NETWORK = {"digits", "fashion_mnist", "breast_cancer"}


def main() -> int:
    built, skipped, failed = [], [], []
    for name in ALL_DATASETS:
        if name in NO_NETWORK:
            skipped.append(name)
            continue
        try:
            # Force a rebuild so the cache reflects the current loader exactly.
            path = raw_path(name)
            if path.exists():
                path.unlink()
            load_dataset(name)  # miss -> fetch -> save_raw
            cached = load_raw(name)
            if cached is None:
                failed.append((name, "loader did not write a cache entry"))
                continue
            raw_X, labels = cached
            built.append((name, raw_X.shape, len(set(labels.tolist()))))
            print(f"  [ok] {name}: raw_X {raw_X.shape}, {built[-1][2]} classes", flush=True)
        except Exception as exc:  # noqa: BLE001 - report and continue
            failed.append((name, str(exc)))
            print(f"  [FAIL] {name}: {exc}", flush=True)

    print(f"\nbuilt {len(built)} | skipped (no network) {len(skipped)} | failed {len(failed)}")
    if failed:
        print("FAILED:")
        for name, why in failed:
            print(f"  {name}: {why}")
        return 1
    total = sum(p.stat().st_size for p in (_REPO_ROOT / "data" / "offline_raw").glob("*.npz"))
    print(f"offline cache size: {total / 1e6:.1f} MB in data/offline_raw/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
