# Release guide

How to build a release, what it contains, and where each file is uploaded.
The plan for *when* to do each upload is in [`ROADMAP.md`](ROADMAP.md) §1.

## Build

From a clean, committed tree:

```bash
python scripts/package_release.py
```

The script refuses to run with uncommitted changes to tracked files, because the code
archive is `git archive HEAD` and would silently omit them. It compiles each paper twice
with `pdflatex` from a flat temporary copy of its bundle and stops on any undefined
reference, undefined citation or missing figure. Use `--skip-compile` only on a machine
without TeX.

Output: `dist/release-<version>/` (git-ignored; the version comes from `pyproject.toml`).

| File | What it is | Where it goes |
|---|---|---|
| `A1_v2.pdf` | A1 v2, compiled from the bundle below | journal portal; Zenodo v2.0.0 |
| `A1_v2_source.zip` | `A1_v2.tex` + `figures/` (3 PNG, 300 dpi) | arXiv (source upload); journals that take LaTeX |
| `A2.pdf` | A2, compiled from the bundle below | journal portal; Zenodo / arXiv |
| `A2_source.zip` | `A2.tex` + `figures/` (5 vector PDF) | arXiv; npj accepts LaTeX |
| `quantum2-code-<version>.zip` | `git archive` of HEAD: code, tests, committed outputs, docs | **Zenodo**, as a new version of the existing record |
| `SHA256SUMS.txt` | checksums, commit hash, dirty flag, whether papers compiled | keep with the release; paste into the Zenodo description |

Each source zip compiles as-is: `pdflatex <paper>.tex` twice inside the unzipped folder.
Neither paper uses BibTeX (references are typeset inline), so there is no `.bbl` to ship.

## Zenodo: add a version, do not create a new record

A1 v1 is record 22323358 under the **concept DOI `10.5281/zenodo.22323357`**. Both papers'
*Code availability* statements cite the concept DOI, which always resolves to the latest
version. So the code goes up as a **new version of that record**, not a new record:

1. Open the existing record on Zenodo → **New version**.
2. Upload `quantum2-code-<version>.zip`, `A1_v2.pdf` and (optionally) `A2.pdf`.
3. Set version to `<version>`, resource type *Software* (or keep *Preprint* and add the
   code as a supplementary file), and set the code's license once one is chosen
   (see ROADMAP §1). The v1 paper is CC-BY-4.0.
4. Paste `SHA256SUMS.txt` into the description so readers can check the archive.
5. Publish. The concept DOI then points at this version.

This is an outward, permanent action: a Zenodo version cannot be deleted once published.
Check the PDFs first.

## Bumping the version

1. Edit `version` in `pyproject.toml` and in `CITATION.cff`.
2. Add a `CHANGELOG.md` entry.
3. Commit, then run `package_release.py`. Tag the commit if you want:
   `git tag -a v<version> -m "Release <version>"`.

## Verifying a release from the archive alone

Anyone can check the deposit without this repository:

```bash
unzip quantum2-code-<version>.zip && cd quantum2-<version>
pip install -r requirements-lock.txt
python -m pytest tests/ -q
python scripts/verify_manuscript_claims.py
```

The OpenML and Fashion-MNIST data are not in the archive (licenses and size); loaders
download them on first use, or `scripts/build_offline_cache.py` builds the offline cache
that the Kaggle runner uses.
