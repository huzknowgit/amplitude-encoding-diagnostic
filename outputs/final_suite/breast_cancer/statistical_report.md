# Statistical Analysis

All differences are QNN minus classical (positive favors the quantum model).
The design is paired (identical subsets, seeds, and procedure for both models),
so paired tests on per-seed accuracy differences are used. p-values are
Holm-Bonferroni corrected across the fractions within each dataset. With 10
seeds the tests have limited power; absence of significance is not evidence of
equivalence.

## breast_cancer

- fraction 100%: mean difference -20.9 pp (bootstrap 95% CI [-22.7, -19.3] pp, d_z = -7.30) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 50%: mean difference -23.4 pp (bootstrap 95% CI [-25.0, -21.9] pp, d_z = -8.94) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 25%: mean difference -26.4 pp (bootstrap 95% CI [-28.8, -23.8] pp, d_z = -6.13) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 10%: mean difference -30.1 pp (bootstrap 95% CI [-33.0, -26.5] pp, d_z = -5.53) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 5%: mean difference -39.0 pp (bootstrap 95% CI [-43.1, -35.2] pp, d_z = -5.68) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.

Mean ROC AUC across all fractions and seeds:
- AmplitudeQNN: 0.734 +- 0.098
- ClassicalTinyNN: 0.998 +- 0.005

## Overall

5 of 5 (dataset, fraction) conditions show a Holm-corrected Wilcoxon p < 0.05. Conditions not listed as significant should be described as 'no detectable difference at this sample size', not as ties.