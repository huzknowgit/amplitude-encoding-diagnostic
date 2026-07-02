# Statistical Analysis

All differences are QNN minus classical (positive favors the quantum model).
The design is paired (identical subsets, seeds, and procedure for both models),
so paired tests on per-seed accuracy differences are used. p-values are
Holm-Bonferroni corrected across the fractions within each dataset. With 10
seeds the tests have limited power; absence of significance is not evidence of
equivalence.

## heart

- fraction 100%: mean difference -15.7 pp (bootstrap 95% CI [-17.6, -13.7] pp, d_z = -4.73) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 50%: mean difference -22.6 pp (bootstrap 95% CI [-25.7, -19.4] pp, d_z = -4.08) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 25%: mean difference -14.0 pp (bootstrap 95% CI [-19.7, -7.9] pp, d_z = -1.40) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 10%: mean difference -13.5 pp (bootstrap 95% CI [-17.6, -9.4] pp, d_z = -1.93) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 5%: mean difference -13.5 pp (bootstrap 95% CI [-18.1, -9.7] pp, d_z = -1.88) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.

Mean ROC AUC across all fractions and seeds:
- AmplitudeQNN: 0.588 +- 0.062
- ClassicalTinyNN: 0.807 +- 0.046

## Overall

5 of 5 (dataset, fraction) conditions show a Holm-corrected Wilcoxon p < 0.05. Conditions not listed as significant should be described as 'no detectable difference at this sample size', not as ties.