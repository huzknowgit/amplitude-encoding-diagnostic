# Suggested Future Research Directions

> **Historical (2026-07-02).** Written after the companion study. Most of this list has since been done: #1 became A1's bias_pad remedy, #2 became A2's angle and re-uploading arms, #7 the IBM Quantum hardware run, #8 A2's multiclass arm. The live plan is [`ROADMAP.md`](ROADMAP.md).

Ranked by expected scientific value given the findings of the 2026-07-02 final
suite (see docs/DISSERTATION.md Sections 10-12 for full context).

1. **Break the sign invariance and re-test (highest value, falsifiable).**
   The study's central mechanistic finding is that the amplitude-encoded Pauli-Z
   QNN computes an even function (f(x) = f(−x)) and therefore cannot separate the
   near-antipodal class means that standardization produces. Append a constant
   bias feature before normalization (confining data to a half-space), or use
   phase-sensitive observables, and rerun the identical protocol. Prediction: the
   breast-cancer/heart gaps (−13.5 to −39.0 pp) shrink substantially. The
   pipeline can test this with a one-flag change to the loaders.
2. **Encoding ablation at fixed budget.** Angle encoding and data re-uploading
   (Pérez-Salinas et al., 2020) under the same paired protocol, isolating the
   encoding as the experimental factor while holding parameter counts matched.
3. **Learning-rate sensitivity bound.** Per-model learning-rate sweeps at 2-3
   fractions to empirically bound the shared-learning-rate threat (dissertation
   Section 11.2). Cheap: the near-tie datasets need only ~60 extra runs each.
4. **Qubit/layer scaling study.** n = 8-10 qubits remains cheaply simulable with
   the fused implementation; track (a) whether near-tie conditions separate, and
   (b) the decay of initial gradient magnitudes toward the barren-plateau regime.
5. **Kernel-view completion.** Compare the trained QNN against its induced
   quantum kernel (Schuld, 2021) and against a classical SVM on outer-product
   features, completing the function-class analysis of Section 10.2.
6. **More seeds on near-ties.** ≥30 seeds on digits/Fashion-MNIST/ionosphere to
   resolve or bound the ≤1.4 pp differences that 10 seeds cannot detect.
7. **Hardware confirmation subset.** One dataset, two fractions, 3 seeds on IBM
   Quantum hardware with error mitigation, benchmarked against this simulator
   baseline; quantifies the additional cost of shot noise and preparation depth.
8. **Multiclass extension.** Multiple Z-readout heads with softmax, preserving
   the paired design and parameter matching.
9. **Threshold calibration study.** The ionosphere AUC inversion (QNN 0.932 vs
   classical 0.886 with equal accuracy) suggests post-hoc threshold calibration
   (e.g., on a validation fold) could convert ranking quality into accuracy;
   quantify this without breaking test-set hygiene.
10. **Fairness-protocol reuse.** The paired pipeline (identical subsets, seeds,
    optimization; Holm-corrected paired tests) is model-agnostic — reuse it for
    other small-model comparisons (e.g., classical kernel vs neural baselines).
