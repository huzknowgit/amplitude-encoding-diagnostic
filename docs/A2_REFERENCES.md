# A2 — References

Verification date for the four A2-specific entries: **2026-08-12**. Inherited
entries carry their original A1 verification date (2026-07-05) and are reproduced
here unchanged from `A1_REFERENCES.md` so A2 is self-contained; consult that file
for the full A1 bibliography and its citation alerts.

Every work cited in `A2_RELATED_WORK.md` appears below. New entries carry a tag
`[verified: <source>, 2026-08-12]`; inherited entries carry
`[inherited: A1_REFERENCES, verified 2026-07-05]`.

## Coverage pass — 2026-08-17

`scripts/verify_references.py` checks both directions and exits non-zero on a
failure, so it can gate a commit:

```bash
python scripts/verify_references.py
```

Result (re-run 2026-12-02, after adding the A1 self-citation): **11 entries,
10 distinct citations, 0 dangling, 0 orphan.** Every author-year citation in
`A2_MANUSCRIPT.md` and `A2_RELATED_WORK.md` resolves to an entry here, and every
entry is cited somewhere. The manuscript cites nine works — Farooq 2026 (A1),
Schuld 2021, Havlíček 2019, Larocca 2022, Meyer 2023, Nguyen 2024, Zając 2026,
Bowles 2024, Gil-Fuster 2024; the related-work note adds Wang 2025 and Schuld,
Sweke & Meyer 2021.

**One checked collision, deliberately not "fixed".** Two 2021 entries lead with
Schuld. Under author-year style the differing author lists already disambiguate
them — `[Schuld, 2021]` and `[Schuld, Sweke & Meyer, 2021]` — so no `2021a` /
`2021b` suffix is added. The decision is recorded in the checker's
`ACCEPTED_AMBIGUITY` table so it reads as a judgement rather than an oversight.
**If A2 is submitted to a venue using numbered references this is moot; if it
goes somewhere using bare `Author (year)`, revisit it.**

**What this pass did not do.** It is a completeness and consistency check, not a
re-verification of bibliographic metadata. The four A2-specific entries were
checked against the live journal record on 2026-08-12; the inherited entries
still carry their 2026-07-05 A1 verification and A1's two standing alerts.

**Schuld (2021) — checked 2026-08-17, no change needed.** The open question was
whether *Supervised quantum machine learning models are kernel methods*
(arXiv:2101.11020) had acquired a journal version. It has not, and the arXiv
preprint remains the correct citation: the material was adapted as a book
chapter, "Quantum Models as Kernel Methods", in Schuld & Petruccione,
*Machine Learning with Quantum Computers* (Springer, 2021), pp. 217–245 —
already present in `A1_REFERENCES.md`. The preprint is the more complete and
more citable form (it explicitly "summarises and extends" the argument), so it
stays. Cite the chapter instead only if a venue forbids preprint citations.

---

## New in A2 — geometric / equivariant QML and encoding expressivity

These four were flagged as "NEW citation keys required" in `A2_RELATED_WORK.md`
and are verified against the live journal record here (author lists checked, not
taken from memory — the same discipline A1's citation alerts enforce).

Larocca, M., Sauvage, F., Sbahi, F. M., Verdon, G., Coles, P. J., & Cerezo, M.
(2022). Group-invariant quantum machine learning. *PRX Quantum*, 3(3), 030341.
arXiv:2205.02261. https://doi.org/10.1103/PRXQuantum.3.030341
`[verified: journals.aps.org / DOI 10.1103/PRXQuantum.3.030341 — author list confirmed 2026-08-12]`

Meyer, J. J., Mularski, M., Gil-Fuster, E., Mele, A. A., Arzani, F., Wilms, A., &
Eisert, J. (2023). Exploiting symmetry in variational quantum machine learning.
*PRX Quantum*, 4(1), 010328. https://doi.org/10.1103/PRXQuantum.4.010328
`[verified: journals.aps.org / DOI 10.1103/PRXQuantum.4.010328 — author list confirmed 2026-08-12]`

Nguyen, Q. T., Schatzki, L., Braccia, P., Ragone, M., Coles, P. J., Sauvage, F.,
Larocca, M., & Cerezo, M. (2024). Theory for equivariant quantum neural networks.
*PRX Quantum*, 5(2), 020328. arXiv:2210.08566.
https://doi.org/10.1103/PRXQuantum.5.020328
`[verified: journals.aps.org / DOI 10.1103/PRXQuantum.5.020328 — author list confirmed 2026-08-12]`

Schuld, M., Sweke, R., & Meyer, J. J. (2021). Effect of data encoding on the
expressive power of variational quantum-machine-learning models. *Physical Review
A*, 103(3), 032430. https://doi.org/10.1103/PhysRevA.103.032430
`[verified: journals.aps.org / DOI 10.1103/PhysRevA.103.032430 — title/authors/venue confirmed 2026-08-12]`

---

## Companion study (self-citation)

A1 has no journal venue yet; its citable form is the Zenodo preprint. Replace
this entry with the journal reference once A1 is accepted, keeping the DOI as
the preprint pointer.

Farooq, M. H. (2026). A pre-training diagnostic for amplitude-encoding failure in
quantum classifiers, with validated symmetry-breaking remedies [Preprint, v1.0.0].
Zenodo. https://doi.org/10.5281/zenodo.22323357
`[verified: zenodo.org API, record 22323358 under concept DOI 10.5281/zenodo.22323357 — title, author, preprint type and 2026-09-05 publication date confirmed 2026-12-02]`

---

## Inherited from A1 (cited by A2's related work)

Reproduced verbatim from `A1_REFERENCES.md`; see that file for the content
checks and, for Wang and Zając, the two citation alerts.

Bowles, J., Ahmed, S., & Schuld, M. (2024). Better than classical? The subtle art
of benchmarking quantum machine learning models. arXiv:2403.07059.
`[inherited: A1_REFERENCES, verified 2026-07-05]`

Gil-Fuster, E., Eisert, J., & Bravo-Prieto, C. (2024). Understanding quantum
machine learning also requires rethinking generalization. *Nature Communications*,
15, 2277. https://doi.org/10.1038/s41467-024-45882-z
`[inherited: A1_REFERENCES, verified 2026-07-05]`

Havlíček, V., Córcoles, A. D., Temme, K., Harrow, A. W., Kandala, A., Chow, J. M.,
& Gambetta, J. M. (2019). Supervised learning with quantum-enhanced feature
spaces. *Nature*, 567(7747), 209–212. https://doi.org/10.1038/s41586-019-0980-2
`[inherited: A1_REFERENCES, verified 2026-07-05]`

Schuld, M. (2021). Supervised quantum machine learning models are kernel methods.
arXiv:2101.11020.
`[inherited: A1_REFERENCES, verified 2026-07-05]`

Wang, X., Wang, Y., Qi, B., & Wu, R. (2025). Limitations of amplitude encoding on
quantum classification. arXiv:2503.01545.
`[inherited: A1_REFERENCES, verified 2026-07-05 — see A1 ALERT 2 on the Prop 3 sign typo]`

Zając, S., Cybulski, J. L., Dziewit, B., & Kulpa, T. (2026). The inverse Born rule
equivalence: On the informational limits of real-valued amplitude encodings and
the measurement of quantum advantage in data embeddings. arXiv:2602.21350.
`[inherited: A1_REFERENCES, verified 2026-07-05 — see A1 ALERT 1 on the metadata correction]`

---

## Not yet cited but likely needed as A2 is written

Placeholders for sections still being drafted; verify before first use, do not
treat as confirmed:

- Pérez-Salinas et al. (2020), *Data re-uploading for a universal quantum
  classifier*, already verified in `A1_REFERENCES` — will be needed if the A2
  manuscript discusses the re-uploading arm in its own methods rather than by
  reference to A1.
