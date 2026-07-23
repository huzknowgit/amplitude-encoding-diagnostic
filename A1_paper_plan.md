# A1 — Paper Outline & Plan

**Working title:** *A Pre-Training Diagnostic for Amplitude-Encoding Failure in Quantum Classifiers, with Validated Symmetry-Breaking Remedies*

**One-line pitch:** Reframe the (now-scooped) "amplitude encoding fails" mechanism as a practitioner tool — a cheap, pre-training test that predicts the loss barrier before you train, plus tested remedies that fix it.

**Target venue:** *Quantum Machine Intelligence* (primary) or *Machine Learning: Science and Technology* (secondary).
**Scope:** Simulator-only; reuses existing verified statevector + statistics pipeline. ~3–4 months.

---

## 1. The core reframe

Do **not** claim the mechanism as a discovery — Wang et al. (arXiv:2503.01545) and Zając et al. (arXiv:2602.21350) got there. Instead:

- **Motivation section cites them as established theory.** The mechanism (even quadratic form ρ(x)=ρ(−x); z-scored antipodal class means → identical/maximally-mixed encoded states → loss barrier) is the *problem statement*, not the contribution.
- **Contribution = the workflow neither paper provides:** a turnkey (a) *predict* before training, and (b) *fix* with a preprocessing/encoding change, both validated empirically with rigorous statistics.

The referee objection to defend against ("obvious given Wang et al.") is answered by: Wang/Zając give theory and post-hoc diagnostics; nobody has (i) packaged a pre-training go/no-go test a practitioner runs in seconds, (ii) empirically mapped where it correctly predicts failure across real datasets, and (iii) A/B-tested remedies against it. That empirical validation is the paper.

---

## 2. The diagnostic (the math)

**Setup.** Real amplitude encoding maps normalized x ∈ ℝ^d to |ψ(x)⟩ = x/‖x‖, density ρ(x)=|ψ(x)⟩⟨ψ(x)|. Standardization (z-score) centers features, so classes with mirror/antipodal means map near-identically because ρ(x)=ρ(−x).

**Diagnostic quantity — class-mean trace distance.**

For a binary problem with class-conditional data, form the *class-mean encoded states*:

  ρ̄_c = E_{x∈class c}[ ρ(x) ]  (average density matrix per class, c ∈ {0,1})

Compute the trace distance:

  T(ρ̄_0, ρ̄_1) = ½ ‖ρ̄_0 − ρ̄_1‖_1  =  ½ Σ_i |λ_i|   (λ_i = eigenvalues of ρ̄_0 − ρ̄_1)

**Interpretation / decision rule.**
- T small (→0): encoded class means collapse together ⇒ **loss barrier predicted**, amplitude encoding will fail. Flag NO-GO.
- T large (→1): classes are distinguishable in encoded space ⇒ amplitude encoding is viable.
- Report T *before any training*. Cost: one pass over the data to build two d×d (or 2^n×2^n) averaged densities — cheap.

**Why this is the right quantity.** It is exactly the T(ρ₁,ρ₂) that Wang et al. tie to the loss lower bound, but computed at the *class-mean* level as an a-priori screen rather than a post-hoc explanation. Optionally add a second, cheaper scalar: the cosine/inner-product between raw class means after standardization (near −1 ⇒ antipodal ⇒ danger), as a "poor man's" version that needs no density construction.

**Validation of the diagnostic itself.** Show correlation between predicted T and observed converged loss / test accuracy across datasets and train/val splits — i.e., the diagnostic actually predicts outcomes, not just re-describes them.

---

## 3. The remedies (symmetry-breaking)

Each breaks the x → −x symmetry that causes the collapse. Test as an A/B against the amplitude-encoding baseline on the flagged datasets.

1. **Constant-bias feature / pad-with-1.** Append a fixed component (e.g., a 1) before normalization so no two points are antipodal. Cheapest possible fix; strong "first thing to try" candidate.
2. **Non-standardizing / positive-orthant preprocessing.** Shift-and-scale into a strictly positive orthant (e.g., min-max to [ε, 1]) instead of z-scoring, so mirror means can't arise. Isolates *standardization* as the trigger (matches Wang Prop. 2).
3. **Data re-uploading** (Pérez-Salinas et al.). Restores expressivity / non-vanishing Berry connection that Zając et al. identify as necessary. Higher lift but the "principled" remedy.
4. **(Optional) complex-phase encoding.** Same Berry-connection argument; include if time permits.

**Prediction to test (mechanistic, not just empirical):** the remedies should recover performance *specifically and only* on the datasets the diagnostic flagged as antipodal/collapsed — not uniformly. That selective recovery is the mechanism-confirming result.

---

## 4. Section-by-section outline

1. **Introduction** — QML benchmarking skepticism (Bowles, Ahmed & Schuld 2024); amplitude encoding is popular yet fragile; practitioners lack a way to know in advance. Contribution bullets: diagnostic, remedies, empirical validation.
2. **Background & related work** — Amplitude encoding; the quadratic-form/symmetry mechanism as *established* (Wang et al. 2025 Props 2–3; Zając et al. 2026 Equivalence Theorem + phase-complexity/Berry-connection/mutual-info diagnostics). [Note: "Pointing 2024" was investigated and CONFIRMED NOT TO EXIST — do not reintroduce; the parity/symmetry claim is attributed to Wang et al. 2025. See A1_REFERENCES.md ALERT 3.] Position clearly: *we operationalize, we don't rediscover.*
3. **The diagnostic** — Definitions (§2), decision rule, computational cost, the "poor-man's" scalar variant.
4. **Remedies** — The four symmetry-breaking strategies (§3), each with the mechanism it targets.
5. **Experimental protocol** — 5 datasets; verified statevector simulator; fairness protocol; statistics (Holm–Bonferroni, bootstrap CIs, effect sizes, gradient/loss-barrier diagnostics); pre-registered decision thresholds for T.
6. **Results** — (a) T predicts converged loss/accuracy across datasets; (b) baseline hits loss barrier exactly where T is small; (c) remedies recover performance selectively on flagged datasets; (d) ablations (which remedy, how much bias needed).
7. **Discussion** — When to use amplitude encoding at all; limits (real symmetry vs artifact of standardization); relation to dequantization skepticism.
8. **Conclusion** — Turnkey test-and-fix workflow; release code.
9. **Appendices** — Proof sketch that class-mean collapse ⇒ loss lower bound (cite/re-derive Wang); full stats tables; reproducibility.

---

## 5. Experiment plan (reusing your pipeline)

**Phase 0 (Weeks 1–2):** Implement T(ρ̄_0, ρ̄_1) and the cosine variant as a standalone pre-training function in the existing pipeline. Unit-test on synthetic antipodal vs non-antipodal data (ground truth known).

**Phase 1 (Weeks 2–5):** Run baseline amplitude-encoding classifier on all 5 datasets; record T alongside converged loss/accuracy. Establish the T↔outcome correlation. This alone validates the diagnostic.

**Phase 2 (Weeks 5–9):** Implement remedies 1–3 (4 optional). A/B each against baseline on flagged datasets. Full statistics: paired tests, Holm–Bonferroni across the remedy family, bootstrap CIs, effect sizes.

**Phase 3 (Weeks 9–12):** Ablations (bias-feature magnitude; standardization vs positive-orthant in isolation); mechanism check (selective recovery). Write-up.

**Phase 4 (Weeks 12–16):** Verification pass (re-run seeds, sanity-check stats independently), polish, submit.

**Verification step (build into the plan):** independently re-derive the loss-lower-bound claim; re-run all reported numbers from clean seeds; have the T↔outcome correlation checked with a held-out split so it isn't an artifact of the datasets used to set the threshold.

---

## 6. Risk pivots

- **"Diagnostic is obvious given Wang et al."** → shift emphasis to the multi-encoding head-to-head (Direction A2): the controlled amplitude-vs-angle-vs-re-uploading protocol becomes the contribution, with T as the mechanistic predictor of *which* encoding wins. Same experiments, repackaged.
- **Remedies don't recover selectively (recover everywhere or nowhere)** → still publishable as a negative-but-informative result *if* paired with the working diagnostic; lean on the diagnostic as the anchor.
- **T doesn't predict outcomes cleanly** → the whole anchor weakens; fall back to B1 (foundations pedagogy) as the primary submission and treat this as exploratory.

---

## 7. Citation notes (from your brief)

- Frame Wang (arXiv:2503.01545) and Zając (arXiv:2602.21350) as **preprints with arXiv priority** — priority counts even without journal acceptance; say "as shown by" not "as published in."
- Flag the likely typo in Wang Prop. 3: "p₁,ⱼ(x) = −p₂,ⱼ(x)" almost certainly means p₁,ⱼ(x) = p₂,ⱼ(−x) (reflection/antipodal). Cite the intended relation.
- Re-verify any very recent arXiv IDs immediately before submission.
