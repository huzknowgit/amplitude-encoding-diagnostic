"""Re-derive every headline number in the manuscript from the committed artifacts."""

import json

import pandas as pd
from scipy.stats import spearmanr, wilcoxon

arm = pd.read_csv("outputs/a2_angle/angle_vs_amplitude_svd8.csv")
diag = pd.read_csv("outputs/a2_phase3/group_indexed_diagnostic_svd8.csv")
shot = pd.read_csv("outputs/a2_phase4/shot_noise_svd8.csv")
multi = pd.read_csv("outputs/a2_phase4/multiclass_arm.csv")
with open("outputs/a2_phase4/correlation_difference_test.json", encoding="utf-8") as _fh:
    cdt = json.load(_fh)
hw = pd.read_csv("outputs/a2_hardware/hardware_arm.csv")

m = arm.merge(diag, on="dataset")
m["pa"] = m.probe_cv_angle - m.probe_cv_amplitude
m["recovery"] = m.gap_amplitude - m.gap_angle

rows = []


def chk(label, claimed, actual, tol=0.0015):
    ok = abs(claimed - actual) <= tol
    rows.append((label, claimed, round(actual, 4), "OK" if ok else "MISMATCH"))


# 5.3 main table
chk("5.3 pa vs amplitude gap", 0.786, spearmanr(m.pa, m.gap_amplitude).statistic)
chk("5.3 pa vs angle gap", -0.363, spearmanr(m.pa, m.gap_angle).statistic)
chk("5.3 pa vs recovery", 0.680, spearmanr(m.pa, m.recovery).statistic)
chk("5.3 angle-leg p", 0.0487, spearmanr(m.pa, m.gap_angle).pvalue)

# 5.3 difference test
chk("5.3 difference", 1.148, cdt["observed_difference"])
chk("5.3 CI low", 0.661, cdt["bootstrap"]["ci95"][0], tol=0.02)
chk("5.3 CI high", 1.501, cdt["bootstrap"]["ci95"][1], tol=0.02)
chk("5.3 Williams t", 6.243, cdt["williams"]["t"], tol=0.01)

# 5.3 instrument ranking
chk("5.3 collision_z2", 0.499, spearmanr(m.collision_z2, m.gap_amplitude).statistic)
chk("5.3 raw cosine", -0.481, spearmanr(m.cos_class_means, m.gap_amplitude).statistic)
chk("5.3 T_amplitude", -0.018, spearmanr(m.T_amplitude, m.gap_amplitude).statistic)

# 5.2
chk("5.2 cosine vs amp gap", -0.481, spearmanr(arm.cos_class_means, arm.gap_amplitude).statistic)
chk("5.2 cosine p", 0.007, spearmanr(arm.cos_class_means, arm.gap_amplitude).pvalue, tol=0.001)
chk("5.2 paired Wilcoxon p", 0.164, wilcoxon(arm.gap_amplitude, arm.gap_angle).pvalue, tol=0.002)
chk("5.2 mean amp gap", 0.094, arm.gap_amplitude.mean())
chk("5.2 mean angle gap", 0.056, arm.gap_angle.mean())
rows.append(("5.2 datasets recovering", "15/30",
             f"{int((arm.gap_amplitude > arm.gap_angle).sum())}/{len(arm)}",
             "OK" if int((arm.gap_amplitude > arm.gap_angle).sum()) == 15 else "MISMATCH"))

# 3.x structural
chk("3.2 reduction max err", 0.0, diag.reduction_abs_error.max())
chk("3.3 sign flip amp max", 0.0, diag.delta_sign_flip_amplitude.max())
chk("3.3 sign flip ang max", 0.419, diag.delta_sign_flip_angle.max())
chk("3.3 sign flip ang median", 0.166, diag.delta_sign_flip_angle.median())

# 3.4 ceiling
viol = pd.concat([m[f"balacc_qnn_{e}"] - m[f"probe_{e}"] for e in ("amplitude", "angle")])
rows.append(("3.4 cells", 60, len(viol), "OK" if len(viol) == 60 else "MISMATCH"))
rows.append(("3.4 exceed >1pp", 9, int((viol > 0.01).sum()),
             "OK" if int((viol > 0.01).sum()) == 9 else "MISMATCH"))
chk("3.4 max excess", 0.029, viol.max(), tol=0.001)

# 5.5 noise
for cond, claimed_amp in [("exact", 0.096), ("shots8192", 0.097), ("shots1024", 0.096)]:
    chk(f"5.5 amp gap {cond}", claimed_amp,
        shot[shot.encoding == "amplitude"][f"gap_{cond}"].mean(), tol=0.0006)
chk("5.5 delta 8192", 0.0008, (shot.balacc_qnn_shots8192 - shot.balacc_qnn_exact).mean(), tol=0.0002)
chk("5.5 delta 1024", -0.0026, (shot.balacc_qnn_shots1024 - shot.balacc_qnn_exact).mean(), tol=0.0002)

# 5.5 multiclass ceiling
worst = multi.ceiling_violation.max()
chk("5.5 multiclass max violation", -0.024, worst, tol=0.001)
rows.append(("5.5 multiclass exceedances", 0, int((multi.ceiling_violation > 0).sum()),
             "OK" if int((multi.ceiling_violation > 0).sum()) == 0 else "MISMATCH"))

# 5.5 hardware
_hw = hw.set_index(["dataset", "encoding"])
chk("5.5 hw bc/amp classical", 0.989, _hw.loc[("breast_cancer", "amplitude"), "balacc_classical_subsample"])
chk("5.5 hw bc/amp sim", 0.681, _hw.loc[("breast_cancer", "amplitude"), "balacc_qnn_sim_subsample"])
chk("5.5 hw bc/amp hardware", 0.564, _hw.loc[("breast_cancer", "amplitude"), "balacc_qnn_hardware"], tol=0.001)
chk("5.5 hw bc/amp sign agree", 0.818, _hw.loc[("breast_cancer", "amplitude"), "sign_agreement"], tol=0.001)
chk("5.5 hw bc/ang classical", 0.985, _hw.loc[("breast_cancer", "angle"), "balacc_classical_subsample"])
chk("5.5 hw bc/ang sim", 1.000, _hw.loc[("breast_cancer", "angle"), "balacc_qnn_sim_subsample"])
chk("5.5 hw bc/ang hardware", 0.923, _hw.loc[("breast_cancer", "angle"), "balacc_qnn_hardware"], tol=0.001)
chk("5.5 hw bc/ang sign agree", 0.937, _hw.loc[("breast_cancer", "angle"), "sign_agreement"], tol=0.001)
chk("5.5 hw churn/amp classical", 0.793, _hw.loc[("churn", "amplitude"), "balacc_classical_subsample"], tol=0.001)
chk("5.5 hw churn/amp sim", 0.741, _hw.loc[("churn", "amplitude"), "balacc_qnn_sim_subsample"])
chk("5.5 hw churn/amp hardware", 0.699, _hw.loc[("churn", "amplitude"), "balacc_qnn_hardware"], tol=0.001)
chk("5.5 hw churn/amp sign agree", 0.940, _hw.loc[("churn", "amplitude"), "sign_agreement"], tol=0.001)
chk("5.5 hw churn/ang classical", 0.829, _hw.loc[("churn", "angle"), "balacc_classical_subsample"], tol=0.001)
chk("5.5 hw churn/ang sim", 0.726, _hw.loc[("churn", "angle"), "balacc_qnn_sim_subsample"])
chk("5.5 hw churn/ang hardware", 0.563, _hw.loc[("churn", "angle"), "balacc_qnn_hardware"], tol=0.001)
chk("5.5 hw churn/ang sign agree", 0.846, _hw.loc[("churn", "angle"), "sign_agreement"], tol=0.001)
chk("5.5 hw bc/amp 2q gates", 41, _hw.loc[("breast_cancer", "amplitude"), "transpiled_twoq_gates"])
chk("5.5 hw bc/ang 2q gates", 102, _hw.loc[("breast_cancer", "angle"), "transpiled_twoq_gates"])
hw_seconds = hw["qpu_seconds"].sum()
rows.append(("5.5 hw total QPU seconds < 180", "< 180", round(float(hw_seconds), 1),
             "OK" if hw_seconds < 180 else "MISMATCH"))

print(f"{'claim':34s} {'manuscript':>12s} {'artifact':>12s}  status")
print("-" * 76)
bad = 0
for label, claimed, actual, status in rows:
    if status != "OK":
        bad += 1
    print(f"{label:34s} {str(claimed):>12s} {str(actual):>12s}  {status}")
print("-" * 76)
print(f"{len(rows)} claims checked, {bad} mismatches")
