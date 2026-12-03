"""Build the release: submission bundles for both papers plus the code archive.

Writes ``dist/release-<version>/`` (git-ignored):

    A1_v2.pdf, A1_v2_source.zip   A1 v2 manuscript and its arXiv/journal source bundle
    A2.pdf, A2_source.zip         A2 manuscript and its source bundle
    quantum2-code-<version>.zip   ``git archive`` of HEAD, the Zenodo code deposit
    SHA256SUMS.txt                checksums, the commit, and whether the tree was dirty

Each source bundle is flat: ``<paper>.tex`` plus ``figures/``, with exactly the
figures the source includes. Both ``.tex`` files list ``figures/`` first in their
``\\graphicspath``, so the bundle compiles unmodified. Every bundle is compiled from a
clean temporary copy with ``pdflatex`` (twice) and rejected if the log reports an
undefined reference or citation, a missing file, or no output, so a bundle that
cannot build is never written.

The code archive is ``git archive HEAD``: committed files only. Uncommitted edits
are NOT in it, so the script refuses to run on a dirty tree unless ``--allow-dirty``
is given, and records the state in the manifest either way.

    python scripts/package_release.py
    python scripts/package_release.py --skip-compile    # no TeX installed
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LATEX_DIR = ROOT / "docs" / "latex"

# Where each paper's \includegraphics targets live in the repository. Searched in
# order; the first hit wins. Mirrors the in-repo half of each \graphicspath.
FIGURE_SEARCH = {
    "A1_v2": [ROOT / "outputs" / "a1_expanded", ROOT / "outputs" / "a1_suite" / "analysis"],
    "A2": [ROOT / "docs" / "figures"],
}

INCLUDE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
LOG_FAILURES = (
    re.compile(r"LaTeX Warning: (Reference|Citation) .* undefined"),
    re.compile(r"LaTeX Error: File .* not found"),
    re.compile(r"There were undefined references"),
)


@dataclass(frozen=True)
class Paper:
    stem: str

    @property
    def tex(self) -> Path:
        return LATEX_DIR / f"{self.stem}.tex"


PAPERS = (Paper("A1_v2"), Paper("A2"))


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _version() -> str:
    # A regex rather than tomllib, which only exists from Python 3.11 (project: 3.10+).
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    if match is None:
        raise SystemExit("pyproject.toml: no version")
    return match.group(1)


def _figures_for(paper: Paper) -> list[Path]:
    """Resolve every \\includegraphics target of ``paper`` to a file in the repo."""

    names = INCLUDE.findall(paper.tex.read_text(encoding="utf-8"))
    if not names:
        raise SystemExit(f"{paper.tex.name}: no \\includegraphics found")
    resolved = []
    for name in names:
        hits = [d / name for d in FIGURE_SEARCH[paper.stem] if (d / name).is_file()]
        if not hits:
            raise SystemExit(f"{paper.tex.name}: figure {name!r} not found in the repo")
        resolved.append(hits[0])
    return resolved


def _stage(paper: Paper, figures: list[Path], dest: Path) -> None:
    (dest / "figures").mkdir(parents=True)
    shutil.copy2(paper.tex, dest / paper.tex.name)
    for figure in figures:
        shutil.copy2(figure, dest / "figures" / figure.name)


def _compile(paper: Paper, staged: Path) -> Path:
    """Compile a staged bundle twice; fail loudly on any unresolved reference."""

    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        raise SystemExit("pdflatex not found; install TeX or pass --skip-compile")
    for _ in range(2):
        result = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", paper.tex.name],
            cwd=staged,
            capture_output=True,
            text=True,
            errors="replace",
        )
    log = (staged / f"{paper.stem}.log").read_text(encoding="latin-1")
    pdf = staged / f"{paper.stem}.pdf"
    problems = [m.group(0) for pattern in LOG_FAILURES for m in pattern.finditer(log)]
    if result.returncode != 0 or not pdf.is_file() or problems:
        tail = "\n".join(log.splitlines()[-25:])
        raise SystemExit(
            f"{paper.tex.name} did not build cleanly (exit {result.returncode}):\n"
            + "\n".join(problems)
            + f"\n--- log tail ---\n{tail}"
        )
    pages = re.search(r"Output written on .*?\((\d+) pages", log)
    print(f"  compiled {paper.stem}.pdf ({pages.group(1) if pages else '?'} pages, clean log)")
    return pdf


def _zip_dir(source: Path, target: Path) -> None:
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(source).as_posix())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--skip-compile", action="store_true", help="bundle without pdflatex")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="package even with uncommitted changes (they are NOT in the code archive)",
    )
    args = parser.parse_args()

    version = _version()
    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    if dirty and not args.allow_dirty:
        print(
            "Working tree has uncommitted changes to tracked files; the code archive is\n"
            "built from HEAD and would not contain them. Commit first, or pass --allow-dirty.",
            file=sys.stderr,
        )
        return 1

    out = ROOT / "dist" / f"release-{version}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    print(f"Release {version} at {commit[:10]}{' (DIRTY)' if dirty else ''} -> {out}")

    for paper in PAPERS:
        figures = _figures_for(paper)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            _stage(paper, figures, source)
            _zip_dir(source, out / f"{paper.stem}_source.zip")
            print(f"  {paper.stem}_source.zip: {paper.tex.name} + {len(figures)} figures")
            if not args.skip_compile:
                build = Path(tmp) / "build"
                shutil.copytree(source, build)
                shutil.copy2(_compile(paper, build), out / f"{paper.stem}.pdf")

    code_zip = out / f"quantum2-code-{version}.zip"
    _git("archive", "--format=zip", f"--prefix=quantum2-{version}/", "-o", str(code_zip), "HEAD")
    print(f"  {code_zip.name}: git archive of HEAD")

    lines = [
        f"# quantum2 release {version}",
        f"# commit {commit}{'  (working tree was DIRTY: archive = HEAD only)' if dirty else ''}",
        f"# papers compiled: {'no (--skip-compile)' if args.skip_compile else 'yes, clean logs'}",
    ]
    for path in sorted(out.iterdir()):
        if path.name != "SHA256SUMS.txt":
            lines.append(f"{_sha256(path)}  {path.name}  ({path.stat().st_size:,} bytes)")
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
