"""Cross-check A2's citations against A2_REFERENCES.md.

Two directions, both of which matter:

  * every author-year citation in the manuscript and the related-work note must
    resolve to an entry in the reference list (a dangling citation is a desk
    reject);
  * every entry in the reference list should be cited somewhere (an orphan entry
    is padding, and referees notice).

Run after any edit that adds or removes a citation:

    python scripts/verify_references.py

Exits non-zero if either check fails, so it can gate a commit.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "docs" / "A2_REFERENCES.md"
CITING = [ROOT / "docs" / "A2_MANUSCRIPT.md", ROOT / "docs" / "A2_RELATED_WORK.md"]

# A citation looks like "[Schuld, 2021]", "[Larocca et al., 2022; Meyer et al., 2023]",
# or "[Zajac et al., 2026, Thm 4.1]". Split on ';' and take the leading surname.
CITATION_BLOCK = re.compile(r"\[([^\[\]]*?\b(?:19|20)\d{2}[^\[\]]*?)\]")
SURNAME_YEAR = re.compile(r"^\s*([^,]+?)(?:\s+et al\.?)?\s*,\s*((?:19|20)\d{2})")

# Entries whose absence from the citing documents is intentional. The reference
# list is deliberately self-contained for the reader, so a work cited only by the
# companion paper may still be listed here.
ALLOWED_UNCITED: dict[str, str] = {}

# Author-year keys that legitimately carry two entries. Under author-year style a
# differing author list already disambiguates, so no 2021a/2021b suffix is needed;
# recorded here so the collision is a checked decision rather than an oversight.
ACCEPTED_AMBIGUITY: dict[tuple[str, str], str] = {
    ("Schuld", "2021"): (
        "Schuld (2021) kernel methods vs Schuld, Sweke & Meyer (2021) data encoding — "
        "cited in text with distinct author lists, so they do not collide"
    ),
}


def parse_entries(text: str) -> dict[tuple[str, str], list[str]]:
    """Map (surname, year) -> entry lines. A key with two entries is an ambiguity:
    author-year citations cannot distinguish them without a 2021a/2021b suffix."""
    entries: dict[tuple[str, str], list[str]] = {}
    # Entries wrap over several lines, so parse blank-line-separated blocks rather
    # than lines: the year usually sits on a continuation line, not the first one.
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(block.split())
        m = re.match(r"^([A-ZÀ-Ž][^,]*?),\s+[A-Z]\.", block)
        if not m:
            continue
        year = re.search(r"\((\d{4})\)", block)
        if year:
            entries.setdefault((m.group(1).strip(), year.group(1)), []).append(block)
    return entries


def parse_citations(text: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for block in CITATION_BLOCK.findall(text):
        for piece in block.split(";"):
            m = SURNAME_YEAR.match(piece)
            if m:
                surname = m.group(1).strip()
                # "Schuld, Sweke & Meyer, 2021" -> key on the first surname.
                surname = re.split(r",| & ", surname)[0].strip()
                found.add((surname, m.group(2)))
    return found


def main() -> int:
    # The reference list carries accented surnames; a cp1252 console would die on them.
    sys.stdout.reconfigure(encoding="utf-8")

    entries = parse_entries(REFS.read_text(encoding="utf-8"))
    n_entries = sum(len(v) for v in entries.values())
    print(f"{n_entries} reference entries parsed from {REFS.name}")

    cited: set[tuple[str, str]] = set()
    for path in CITING:
        hits = parse_citations(path.read_text(encoding="utf-8"))
        print(f"  {path.name}: {len(hits)} distinct citations")
        cited |= hits

    dangling = sorted(c for c in cited if c not in entries)
    orphans = sorted(
        e for e in entries if e not in cited and e[0] not in ALLOWED_UNCITED
    )

    ambiguous = sorted(
        k for k, v in entries.items() if len(v) > 1 and k not in ACCEPTED_AMBIGUITY
    )
    for key in sorted(set(entries) & set(ACCEPTED_AMBIGUITY)):
        print(f"  accepted collision: {ACCEPTED_AMBIGUITY[key]}")

    print()
    for surname, year in dangling:
        print(f"DANGLING  {surname} {year}: cited but not in {REFS.name}")
    for surname, year in orphans:
        print(f"ORPHAN    {surname} {year}: listed but never cited")
    for surname, year in ambiguous:
        print(f"AMBIGUOUS {surname} {year}: {len(entries[(surname, year)])} entries "
              f"share this author-year key")
        for line in entries[(surname, year)]:
            print(f"            {line[:88]}")

    if not dangling and not orphans and not ambiguous:
        print(f"OK — {len(cited)} citations all resolve, no orphans, no ambiguity")
        return 0
    print(f"\n{len(dangling)} dangling, {len(orphans)} orphan, {len(ambiguous)} ambiguous")
    return 1


if __name__ == "__main__":
    sys.exit(main())
