# Cover letter & submission notes — A1

*(Draft for the submission portal; not part of the manuscript. Fill bracketed fields.)*

---

**To:** The Editors, *Quantum Machine Intelligence*
**Re:** Submission of *"A Pre-Training Diagnostic for Amplitude-Encoding Failure in Quantum Classifiers, with Evaluated Symmetry-Breaking Remedies"*

Dear Editors,

Please consider our manuscript for publication as a Research Article in *Quantum Machine Intelligence*.

Amplitude encoding is one of the most widely used data-loading strategies for variational quantum classifiers, yet it suffers a structural failure mode — the ρ(x) = ρ(−x) symmetry that collapses antipodal class means — whose *existence* has recently been established theoretically, but which practitioners still have no way to anticipate before committing training compute. Our contribution is the missing practitioner workflow: a one-pass, pre-training **risk score** that predicts this failure, together with symmetry-breaking remedies evaluated under a rigorous paired statistical protocol.

We believe the work is a good fit for QMI for three reasons:

1. **A predictor tested on held-out data.** The class-mean cosine predicts the classical-QNN accuracy gap across fifteen public binary datasets (pooled dataset-level Spearman ρ = −0.72, permutation p = 0.003), with ten of those datasets held out from the calibration of the decision rule. Restricted to those ten held-out datasets, the association points in the same direction but is not conclusive (ρ = −0.64, p = 0.055), and we report it as suggestive. We are candid that the *absolute binary thresholds* do not transfer across encoding dimensions; we recommend using the cosine as a tentative ranking and confirming it against a classical baseline before choosing or fixing an encoding.

2. **Rigorous, honest statistics.** Remedies are A/B-tested with paired t- and Wilcoxon tests, Holm–Bonferroni correction, bootstrap CIs, and Cohen's d_z; the diagnostic↔outcome correlation uses a dataset-level permutation test that avoids pseudo-replication. A controlled synthetic sweep isolates the mechanism.

3. **We do not claim the mechanism.** We cite the recent theory that established it and position our contribution strictly as operationalization, evaluation, and remediation — the workflow those analyses leave open.

The study is simulator-only (exact statevector, verified against an independent dense-NumPy reference to ~10⁻⁷). All data are public, the v1.0.0 archive on Zenodo (DOI 10.5281/zenodo.22323357) contains the code, tables and figures, and the public GitHub repository (https://github.com/huzknowgit/amplitude-encoding-diagnostic) makes the latest artifacts and the Git history of the forecast checkable. The manuscript has not been published elsewhere and is not under consideration by another journal. AI-tool assistance is disclosed in the manuscript's Statements and Declarations.

Thank you for your consideration.

Sincerely,
Muhammad Huzaifa Farooq
Independent Researcher
huzaifa.farook@gmail.com

---

## Suggested reviewers

Candidates active in QML encodings/benchmarking. **Conflict note:** the authors of the two anchor theory papers (Wang et al., arXiv:2503.01545; Zając et al., arXiv:2602.21350) — and Wang et al. again for arXiv:2602.02120 — are the work we build directly upon; they are the most expert readers but should be treated as conflicted/closely-related rather than independent, and we flag them as such rather than proposing them.

Independent suggestions (verify current affiliations/emails before entering):
- **Maria Schuld** — QML foundations, encodings, benchmarking (co-author of the benchmarking-skepticism work our framing engages).
- **Elies Gil-Fuster** — QML generalization and encoding expressivity.
- **Ryan LaRose** — robust data encodings for quantum classifiers.
- **Adrián Pérez-Salinas** — data re-uploading (our escape-the-regime remedy).

*(Suggest 3–5; the portal may also ask for non-preferred reviewers.)*

---

## Pre-submission checklist (QMI)

- [ ] Abstract ≤ 250 words, no citations — **done (~250)**
- [x] Title page: authors + affiliations + 4–6 keywords — **done in v2**; ORCID optional, still empty
- [x] Statements and Declarations block — **complete in v2**
- [x] Data & code availability — statement cites the Zenodo DOI (v1.0.0 archive contains code, tables and figures) and the public GitHub repository with Git history; both live. A v2 Zenodo upload is optional for a final code refresh.
- [x] Figures at ≥300 dpi — three figures embedded in v2 (release 2.0.0), all 300 dpi PNG; vector versions optional
- [ ] References in author–year (Harvard) with DOIs — reconcile inline list fully against A1_REFERENCES.md
- [ ] Convert Markdown → QMI Word template
- [ ] Cover letter (this file) finalized
