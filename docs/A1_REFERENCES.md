# A1 — References

Verification date for all tags: **2026-07-05**. Each entry carries a tag
`[verified: <source>]` or `[UNVERIFIED — see alert]`. Every work cited in
`A1_RELATED_WORK.md` appears below.

---

## CITATION ALERTS

Read these before using any citation. The two anchor preprints came from the
coordinator's notes as bare arXiv IDs; verifying them (rather than trusting the
notes) is the explicit purpose of this unit.

### ALERT 1 — Anchor 2 metadata correction (arXiv:2602.21350)

The ID **resolves to a real, relevant paper**, but the **title and author
framing in the notes were wrong**. Do NOT cite it as the notes describe.

- **Notes said:** "Zając et al., *Equivalence Theorem for encodings*" (implied short title).
- **Actual paper:** Zając, S., Cybulski, J. L., Dziewit, B., & Kulpa, T. (2026).
  *The Inverse Born Rule Equivalence: On the Informational Limits of Real-Valued
  Amplitude Encodings and the Measurement of Quantum Advantage in Data
  Embeddings.* arXiv:2602.21350 (v1 24 Feb 2026; v2 14 Jun 2026).
- **Content check (PASSED):** the paper does contain (i) an equivalence theorem
  — real-valued amplitude encoding + data-independent unitary + measurement
  reduces to a classically realisable quadratic form; (ii) a Berry-connection
  diagnostic — restricting amplitudes to ℝ forces the Berry connection to vanish
  and collapses the Fubini–Study metric to the classical Fisher–Rao metric;
  (iii) phase-complexity and mode-mutual-information diagnostics; (iv) the claim
  that data re-uploading escapes the equivalence by violating the
  data-independent-ansatz premise (L>1 strictly exceeds the Theorem-4.1
  hypothesis class). This matches the mechanism the notes attributed to it.
- **Action taken:** cited with the CORRECT title/authors below. The mechanism
  attribution in `A1_RELATED_WORK.md` stands; only the bibliographic metadata was
  corrected. **Author order and diacritics (Zając) verified from the arXiv record.**

### ALERT 2 — Anchor 1 proposition typo confirmed (arXiv:2503.01545)

The suspected typo in the notes is **real and present in the paper.**

- **Paper:** Wang, X., Wang, Y., Qi, B., & Wu, R. (2025). *Limitations of
  Amplitude Encoding on Quantum Classification.* arXiv:2503.01545 (3 Mar 2025).
- **Proposition 3 as printed** states the antipodal-class condition as
  `p_{1,j}(x) = −p_{2,j}(x)`. This is almost certainly a **typo**: a probability
  density cannot be negative, so `−p_{2,j}(x)` is ill-defined. The intended
  relation is a **reflection through the origin**, i.e. `p_{1,j}(x) = p_{2,j}(−x)`
  (the class-1 density is the class-2 density reflected about zero). Under that
  reading Prop 3 correctly yields
  `E_{x∼D_1}[ρ(x)] = E_{x∼D_2}[ρ(x)]` (encoded class means coincide ⇒ collapse).
- **Action taken:** when citing Prop 3 in `A1_RELATED_WORK.md`, describe it as a
  *reflection / antipodal* condition and note the printed sign as a typo. Do not
  reproduce `−p_{2,j}(x)` as if it were correct.
- **Prop 2 (verified):** i.i.d. zero-mean symmetric features (`p(x_j)=p(−x_j)`)
  give `E[ρ(x)] = I/2^n` (maximally mixed); standard z-scoring maps symmetric
  data into this regime. Theorem 1 then gives a loss lower bound near `ln K`
  (random-guess floor) — the loss-barrier phenomenon.

### ALERT 3 — "Pointing 2024" NOT FOUND — do not cite

- **Notes requested:** "Pointing 2024 parity/symmetry result for amplitude
  encoding (verify existence; alert if not found)."
- **Result:** **No such paper could be located.** Searches on the author name
  "Pointing" combined with quantum classifier / amplitude encoding / parity /
  symmetry returned nothing attributable to an author by that name. The only
  parity/symmetry-for-amplitude-encoding result surfaced is Wang et al.
  (2503.01545) itself; other "parity" hits are parity-constraint quantum
  *optimization* (Lechner-style), which is unrelated to encoding-induced
  classifier failure.
- **Action taken:** **omitted from the reference list and from the related-work
  text.** The parity/symmetry failure claim is attributed to Wang et al. (2025),
  which is the verifiable source for it. If the coordinator has a real citation
  in mind (e.g. a mis-remembered author name), supply the correct ID and it can
  be reinstated. **No placeholder or fabricated entry was inserted.**

---

## References (alphabetical by first author)

Abbas, A., Sutter, D., Zoufal, C., Lucchi, A., Figalli, A., & Woerner, S.
(2021). The power of quantum neural networks. *Nature Computational Science*,
1(6), 403–409. https://doi.org/10.1038/s43588-021-00084-1
`[verified: nature.com / DOI 10.1038/s43588-021-00084-1]`

Bowles, J., Ahmed, S., & Schuld, M. (2024). Better than classical? The subtle
art of benchmarking quantum machine learning models. arXiv:2403.07059.
`[verified: arxiv.org/abs/2403.07059]`

Cerezo, M., Arrasmith, A., Babbush, R., Benjamin, S. C., Endo, S., Fujii, K.,
McClean, J. R., Mitarai, K., Yuan, X., Cincio, L., & Coles, P. J. (2021).
Variational quantum algorithms. *Nature Reviews Physics*, 3(9), 625–644.
https://doi.org/10.1038/s42254-021-00348-9
`[verified: nature.com / DOI 10.1038/s42254-021-00348-9]`

Farhi, E., & Neven, H. (2018). Classification with quantum neural networks on
near term processors. arXiv:1802.06002.
`[verified: arxiv.org/abs/1802.06002]`

Gil-Fuster, E., Eisert, J., & Bravo-Prieto, C. (2024). Understanding quantum
machine learning also requires rethinking generalization. *Nature
Communications*, 15, 2277. https://doi.org/10.1038/s41467-024-45882-z
`[verified: nature.com / DOI 10.1038/s41467-024-45882-z]`

Han, S., Jia, L., & Guo, L. (2025). Multiple embeddings for quantum machine
learning. arXiv:2503.22758.
`[verified: arxiv.org/abs/2503.22758]`

Havlíček, V., Córcoles, A. D., Temme, K., Harrow, A. W., Kandala, A., Chow,
J. M., & Gambetta, J. M. (2019). Supervised learning with quantum-enhanced
feature spaces. *Nature*, 567(7747), 209–212.
https://doi.org/10.1038/s41586-019-0980-2
`[verified: nature.com / DOI 10.1038/s41586-019-0980-2]`

Helstrom, C. W. (1969). Quantum detection and estimation theory. *Journal of
Statistical Physics*, 1(2), 231–252. https://doi.org/10.1007/BF01007479
`[verified: link.springer.com / DOI 10.1007/BF01007479]`

Holevo, A. S. (1973). Statistical decision theory for quantum systems. *Journal
of Multivariate Analysis*, 3(4), 337–394.
https://doi.org/10.1016/0047-259X(73)90028-6
`[verified: search corroboration, Journal of Multivariate Analysis 3(4):337-394]`

LaRose, R., & Coyle, B. (2020). Robust data encodings for quantum classifiers.
*Physical Review A*, 102(3), 032420. arXiv:2003.01695.
https://doi.org/10.1103/PhysRevA.102.032420
`[verified: journals.aps.org / DOI 10.1103/PhysRevA.102.032420]`

McClean, J. R., Boixo, S., Smelyanskiy, V. N., Babbush, R., & Neven, H. (2018).
Barren plateaus in quantum neural network training landscapes. *Nature
Communications*, 9, 4812. https://doi.org/10.1038/s41467-018-07090-4
`[verified: nature.com / DOI 10.1038/s41467-018-07090-4]`

Möttönen, M., Vartiainen, J. J., Bergholm, V., & Salomaa, M. M. (2005).
Transformation of quantum states using uniformly controlled rotations. *Quantum
Information and Computation*, 5(6), 467–473. arXiv:quant-ph/0407010.
`[verified: arxiv.org/abs/quant-ph/0407010]`

Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020).
Data re-uploading for a universal quantum classifier. *Quantum*, 4, 226.
arXiv:1907.02085. https://doi.org/10.22331/q-2020-02-06-226
`[verified: quantum-journal.org / DOI 10.22331/q-2020-02-06-226]`

Schuld, M. (2021). Supervised quantum machine learning models are kernel
methods. arXiv:2101.11020.
`[verified: arxiv.org/abs/2101.11020]`

Schuld, M., & Petruccione, F. (2018). *Supervised Learning with Quantum
Computers*. Springer. https://doi.org/10.1007/978-3-319-96424-9
`[verified: link.springer.com / DOI 10.1007/978-3-319-96424-9]`

Wang, X., Wang, Y., & Wu, R. (2026). Towards ultimate accuracy in quantum
multi-class classification: A trace-distance binary tree AdaBoost classifier.
arXiv:2602.02120.
`[verified: arxiv.org/abs/2602.02120 — title/authors confirmed 2026-07-23. Uses
trace distance between average (class-mean) quantum states as the bipartition
criterion INSIDE the training algorithm; note same author group as Wang et al.
2503.01545. Cited only to distinguish from our pre-training screening use.]`

Wang, X., Wang, Y., Qi, B., & Wu, R. (2025). Limitations of amplitude encoding
on quantum classification. arXiv:2503.01545.
`[verified: arxiv.org/abs/2503.01545 — abstract + Prop 2/3 + Thm 1 checked; see ALERT 2]`

Zając, S., Cybulski, J. L., Dziewit, B., & Kulpa, T. (2026). The inverse Born
rule equivalence: On the informational limits of real-valued amplitude encodings
and the measurement of quantum advantage in data embeddings. arXiv:2602.21350.
`[verified: arxiv.org/abs/2602.21350 — title/authors corrected; see ALERT 1]`
