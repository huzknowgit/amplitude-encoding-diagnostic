# Running the A2 Phase 4 arms on Kaggle

The Phase 4 arms need far more wall clock than a laptop session. Kaggle runs them on its own
servers: **Save Version → Save & Run All (Commit)** executes the notebook headless, so the
local machine can be off.

Why Kaggle rather than Colab: a Colab session ends when the browser disconnects unless you
pay for Pro, and even then it is not a batch runner. A Kaggle commit is genuinely detached.

## One-time setup

1. Build the offline data cache, then the upload bundle:

```bash
python scripts/build_offline_cache.py
python kaggle/make_kaggle_bundle.py
```

   `build_offline_cache.py` materializes each OpenML dataset into a
   version-independent NumPy cache (`data/offline_raw/*.npz`) that the loaders
   prefer over `fetch_openml`. This matters because the sklearn OpenML HTTP cache
   is keyed by a URL scheme that changed across scikit-learn versions, so a cache
   built locally is a *miss* on Kaggle's sklearn and triggers a download — which
   fails with Internet off (`Temporary failure in name resolution`). The `.npz`
   cache depends only on NumPy, so it loads under any sklearn version. Run the
   build step once (and again only if you add datasets).

   This writes `dist/quantum2_kaggle_bundle.zip` (~81 MB): `src/`, `scripts/`, the result CSVs
   completed so far, and the OpenML and Fashion-MNIST **data caches** packed into
   `data_cache.bin`. That blob is really a zip, but with a non-archive extension on purpose:
   when Kaggle creates a dataset it recursively extracts nested archives *and* auto-decompresses
   `.gz` files, and the caches contain many same-named `.gz` files that collide when expanded
   (the `File already exists: train-images-idx3-ubyte` error). A nested `.zip` does not help —
   Kaggle recurses into it. Naming the blob `.bin` makes Kaggle store it verbatim; the notebook
   opens it with `zipfile` (which reads by content, not name) and unpacks it at runtime.

2. Upload it at <https://www.kaggle.com/datasets/new> as a **private** dataset named
   `quantum2-a2`.

3. Create a new notebook, **File → Import Notebook**, and upload
   `kaggle/a2_phase4_runner.ipynb`.

4. Attach the dataset: **+ Add Input** → your `quantum2-a2` dataset.

5. Notebook settings: **Accelerator = None** (these arms are CPU-bound — a GPU wastes quota
   and does not speed them up) and **Internet = Off**. The data caches ship in the bundle
   specifically so nothing is fetched at runtime; a cache miss with internet off fails at
   startup, in the environment-check cell, rather than hours in.

6. **Save Version → Save & Run All (Commit)**, then close the tab.

## Each subsequent run

A commit is capped at 12 hours and the 33-dataset arm is longer than that, so this takes a
few sessions. The arms write their CSV after every completed cell and skip finished work on
restart — but only if the previous results are attached:

> **+ Add Input → Notebook Output → this notebook's previous version**, then commit again.

Skip that and the run silently starts from zero each time. The notebook prints
`restored N result file(s)` at the top and warns when N is 0, so check the log.

Repeat until the final cell prints `ALL ARMS COMPLETE`.

## Getting results back

Download `a2_outputs.zip` from the version's **Output** tab and unzip it over `outputs/`.
Then locally:

```bash
python scripts/group_indexed_diagnostic.py --components 8 --probe
```

and redo the three-part dissociation at n = 33. Per `docs/A2_STATUS.md`: if the n = 12
result (+0.816 / −0.203 / +0.641) does not replicate, that is the finding and gets reported.

## What the notebook runs

| arm | script | roughly |
|---|---|---|
| `angle33` | `run_angle_encoding_arm.py` | 18 new datasets × 2 encodings × 10 seeds — the long pole |
| `shotnoise` | `run_shot_noise_arm.py` | 30 datasets × 2 encodings × 3 noise conditions × 5 seeds |
| `multiclass` | `run_multiclass_arm.py` | 4 tasks × 2 encodings × 5 seeds — shortest |

They share one wall-clock budget (`TOTAL_BUDGET_SECONDS`, default 11h) and run in the listed
order; edit `ARMS` in the config cell to prioritise differently. Each script also accepts
`--max-seconds` directly, so the same chunking works on any host with a session cap.

## Known rough edge

`run_angle_encoding_arm.py` loads all 33 datasets at startup just to filter by feature width,
which costs a few minutes of every session before any training begins. It is wasteful but
harmless, and fixing it would change a script that has already produced committed results.
