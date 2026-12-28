# Roadmap

_Written 2026-12-02, at release 2.0.0. Present state: [`HANDOFF.md`](../HANDOFF.md).
Replaces the July list in `FUTURE_WORK.md`, most of which is now done._

## Where things stand

| | State | Next gate |
|---|---|---|
| **A1** (amplitude-encoding diagnostic) | v1 public as a Zenodo preprint (2026-09-05). v2 restructured, figures embedded, declarations complete, GitHub public with full history. | Journal submission |
| **A2** (encoding as hypothesis class) | Complete draft at n = 30 plus a 4-cell hardware run; declarations and A1 citation added. | A1 public in its final form, then npj submission |
| **Code** | 192 tests, lint/type clean, every A2 number machine-verified, release script builds both papers. | License; optional Zenodo v2.0.0 refresh |

Nothing is compute-blocked. The critical path runs through a few decisions only the author
can make (§1). Everything after that is optional strengthening (§2–§3) or the next
project (§4).

---

## 1. Submit (now → ~3 weeks). Author actions, in this order

Each step unblocks the next. Rough effort in brackets.

1. **Read the three release changes** (30 min). A1 v2 now embeds three figures, and A2 has
   a new Statements and Declarations section whose funding, competing-interests,
   contributions and AI wording was mirrored from A1. Confirm it applies to A2 as written.
2. **Choose a code license** (10 min). The repo has none, so the code deposit can't be
   reused by anyone. MIT or BSD-3-Clause is typical for research code; Apache-2.0 if patent
   language matters. The papers themselves are already CC-BY-4.0 on Zenodo. Add `LICENSE`
   and a `license:` line in `CITATION.cff`. In the same pass, **check the data licenses.**
   The code archive includes `data/offline_raw/` (30 OpenML datasets as NumPy arrays), so a
   Zenodo upload redistributes them. Confirm each one's OpenML license allows that, or drop
   the folder from the deposit (`docs/RELEASE.md`).
3. **Optional: refresh Zenodo to v2.0.0** (20 min, permanent). The v1.0.0 archive under
   DOI 10.5281/zenodo.22323357 already contains code, tables and figures, and the public
   GitHub repository now carries the latest artifacts and full Git history. If a frozen
   final code deposit is wanted, run `python scripts/package_release.py`, then follow
   `docs/RELEASE.md`: add a *new version* of the existing record with the code archive
   and the A1 v2 PDF.
4. **Optional: ORCID** (5 min, free). It's the one empty author field. Add it to both title
   blocks and the Zenodo creator, then rebuild.
5. **Submit A1 v2.** Venue is still open. The July decision was **MLST preferred, QMI
   second**. MLST takes the LaTeX bundle directly. QMI wants Word, so choosing it means a
   Markdown → `.docx` conversion first (one session). `docs/A1_COVER_LETTER.md` is addressed
   to QMI; retarget the first lines if MLST. Suggested reviewers and conflict notes are
   already in that file.
6. **arXiv.** If A1 isn't on arXiv yet, post v2 (quant-ph, cross-list cs.LG) from
   `A1_v2_source.zip`. First-time submitters need an endorsement, so ask a QML researcher
   early. arXiv visibility matters more than Zenodo for this field.
7. **Submit A2 to npj Quantum Information** once A1 has its final public form, since A2
   builds on it. Post to arXiv at the same time. Then update A2's `[Farooq, 2026]` entry to the
   arXiv or journal reference. Fallbacks, decided in July: *Quantum*, then MLST.
8. **GitHub repo public** — done 2026-12-28:
   `https://github.com/huzknowgit/amplitude-encoding-diagnostic`. The A1 v2 code-availability
   statement and forecast provenance now point to it.

## 2. Strengthen A2 during review (optional, ~2–6 weeks)

These target the objections a referee is most likely to raise, in priority order.

1. **More hardware, same backend** (1 day, ~350 s of QPU). §5.5 is n = 2, one seed, which
   is the paper's softest spot. The first run cost ~43 s per cell, so the remaining
   ~420 s (check the account; plan terms may have changed) covers **seeds 1 and 2 on the
   same two datasets × two encodings: 8 cells, ~344 s**, with margin. Pin
   `--backend ibm_marrakesh`, calibrate first, re-run
   `add_hardware_subsample_classical.py`, and extend `verify_manuscript_claims.py`. Success
   criterion: the encoding ranking holds in ≥ 5 of 6 seed × dataset pairs. Report it either
   way.
2. **Parameter-shift check for the shot-noise arm** (2–3 days, CPU). Shot-noise training
   uses a straight-through gradient estimator, disclosed as optimistic. Retrain 3 datasets
   with parameter-shift gradients at 8192 shots and show the §5.5 conclusions don't move.
   This turns a disclosed caveat into a tested one.
3. **Prospective replication on fresh datasets** (1–2 weeks). Phase 3B is retrospective;
   only the synthetic 3C test was pre-registered. OSF-register `probe_advantage` predictions
   for 10 OpenML datasets **not** among the 30, run the existing probe script
   (`scripts/probe_openml_candidates.py` already validates candidates), then train. This is
   the strongest single answer to "post-hoc".
4. **Bring musk back** (≈1 week). It is excluded from the re-uploading arm because the dense
   simulator builds 256 × 256 unitaries per sample. A gate-by-gate simulator,
   `O(L·n·2ⁿ)` and re-validated against the dense reference and Qiskit, restores n = 15
   there. It is also a prerequisite for option C in §4.

## 3. Engineering hygiene (small, ongoing)

1. **Machine-check A1's numbers** (1 day). Every A2 claim is re-derived by
   `verify_manuscript_claims.py`; A1's were checked by hand when v2 was written. A1 is
   going out first, so it deserves the same: `scripts/verify_a1_claims.py` over
   `outputs/a1_suite` and `outputs/a1_expanded`.
2. **Markdown ↔ LaTeX consistency check** (half a day). Each paper exists twice. Extract
   every number from both forms of each paper and diff them, so an edit to one can't
   silently diverge from the other. Run it from `package_release.py`.
3. **CI** (half a day). A GitHub Actions job on push: tests, ruff, mypy, both verifiers.
   About 2 minutes on CPU; the free private-repo minutes cover it.
4. **A1 figures as vector PDF**, and fix the overlapping labels (digits / fashion_mnist /
   ionosphere) in the n = 15 scatter. Cosmetic; do it before final proofs.
5. **Prune the 16 Traycer worktrees** once that tool's sessions are finished.

## 4. Next research (3–6 months). Pick one

| Option | Idea | Why it's attractive | Risk |
|---|---|---|---|
| **A. Diagnostic as a tool** | Package the cosine score, `probe_advantage` and the ceiling probe as a small library: `diagnose(X, y, encodings=[...])` returns a per-encoding risk table before training. Paper: *JOSS* or a software track. | Turns two papers into something practitioners run, and every user is a citation. Most of the code exists. | Low scientific risk; it's mostly API and docs work. |
| **B. Shot-budget-honest benchmarking** | Re-run published QML-vs-classical comparisons under realistic finite-shot budgets instead of exact expectation values. | Cheap, no hardware, and it reuses the noisy models and the paired, Holm-corrected pipeline. Few papers report shot budgets at all. | Needs faithful re-implementations of others' setups. |
| **C. More encodings in the group framework** | Extend the group-indexed diagnostic to IQP/ZZ feature maps and complex-amplitude (phase) encodings. Each has a different invariance group, so each gives a falsifiable reversal prediction like A2's P2. | The natural A3. It deepens the theory where A2 is thinnest, and the multiclass generalization of `T_E` is open. | Larger circuits need the faster simulator from §2 item 4. |

**Recommendation: A first, then C.** A is a few weeks and compounds the value of both
papers. C is the stronger science but depends on the faster simulator. B is a good
parallel side project if collaborators appear.

## Decision points

- **If A1 is rejected:** go to the other of MLST / QMI, then *Quantum*. Address any
  methodological objection in v3 before resubmitting; don't venue-shop with an unchanged
  manuscript.
- **If more hardware (§2.1) reverses the ranking:** report it. The paper already frames
  hardware as one data point, so a reversal weakens §5.5, not the n = 30 results.
- **If the prospective replication (§2.3) fails:** that is a publishable negative result
  about `probe_advantage`, and A2's honest framing already allows it. Don't drop it.
- **Honest odds** from the July assessments: A1 ~70–80% at the QMI/MLST tier. A2 ~25–35%
  at npj, with *Quantum* and MLST as good fallbacks. The main npj risk is "ML
  methodology, not quantum information", which §2.1 and §4C address most directly.

## Standing rules (carry forward)

- Verify any "still owed" note against the file before acting. This repo has been wrong
  about it three times.
- Figures are generated, never hand-edited. Numbers change only through artifacts plus
  verifiers.
- Report failed predictions plainly. Don't restrict a sample back down when a result fails to
  replicate at scale.
- No quantum-advantage claims.
