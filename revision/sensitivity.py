"""Supplementary Table S2: sensitivity of the corona radiata age correlations.

Rows (sex-adjusted partial r of each gap with age, corona radiata, both shells):
  1. main analysis (first-visit cohort, N = 1,354)
  2. the 42 participants recorded as "90 or older" given ages drawn from an
     exponential tail above 90 (mean +2.5 y), averaged over 200 draws
  3. site, mean framewise head motion and eddy outlier fraction as covariates
  4. the 16 sessions with a non-standard acquisition included (N = 1,370)
  5. ln SNR as a covariate, SNR being the b = 0 signal over the noise SD from the order-6
     spherical-harmonic residual at b = 1500 (native_pass.py, the SNR column of the b = 1500 row)
  6. ln sigma, that noise SD alone, as a covariate (floor_null.csv, sigma_sh6, the 1,351
     sessions with a ventricle mask)
The simulated-noise row was removed on 2026-10-31. The noise analysis moved to a separate paper.
Rows 5 and 6 were added on 2026-11-28, to report how the age correlations depend on the
signal-to-noise ratio (checks run under hashed plans d4f831fb, 2026-11-20, and dd7b00e5,
2026-11-26). The same section prints the other SNR numbers quoted in the text (Sections 4.2
and 4.4, Supplementary Section S3): FA and MD with ln SNR, the age correlation of ln SNR, ln S0
and ln sigma, the shell difference of J_ln with ln SNR, and the correlation of its excess over
the four primary noise-floor nulls with ln SNR at a fixed age.

Inputs:  config.HCP tables (cr_gaps_long.csv, AABC2 demographics),
         out/v1_cohort_sessions.csv (v1_roi_stats.py), out/motion.csv
         (motion_covariates.py), out/native_pass.csv (native_pass.py),
         out/floor_null.csv (floor_null_pass.py)
Outputs: tables_supp/tab_sens.tex, out/sensitivity.csv
Usage:   python sensitivity.py
"""
import glob

import numpy as np
import pandas as pd

from config import HCP, OUT, TABLES


def clean_age(s):
    return pd.to_numeric(s.astype(str).str.replace("90 or older", "90", regex=False),
                         errors="coerce")


def partial_r(y, age, covs):
    X = np.column_stack([np.ones(len(y))] + covs)
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    ra = age - X @ np.linalg.lstsq(X, age, rcond=None)[0]
    return np.corrcoef(ry, ra)[0, 1]


dem = pd.read_csv(glob.glob(str(HCP / "AABC2_subjects_*.csv"))[0], low_memory=False)
dem = dem.dropna(subset=["id_event"]).copy()
dem["Subject_ID"] = dem.id_event.str.rsplit("_", n=1).str[0]
dem["Visit"] = dem.id_event.str.rsplit("_", n=1).str[1]
dem["age"] = clean_age(dem.age_open)
dem["top90"] = dem.age_open.astype(str).str.contains("90 or older")

g = pd.read_csv(HCP / "cr_gaps_long.csv", low_memory=False,
                usecols=["Subject_ID", "Visit", "Session_ID", "ROI", "shell_bval",
                         "J_ln_D_mean", "J_ln_S_mean"])
g = g[g.ROI == "CR_all"]
sess = (g[["Subject_ID", "Visit", "Session_ID"]].drop_duplicates()
        .sort_values("Session_ID").groupby(["Subject_ID", "Visit"]).tail(1))
g = g.merge(sess).query("Visit == 'V1'").merge(
    dem[["Subject_ID", "Visit", "age", "top90", "sex", "site"]], on=["Subject_ID", "Visit"])
g = g.dropna(subset=["age", "sex", "J_ln_D_mean", "J_ln_S_mean"])
cohort = set(pd.read_csv(OUT / "v1_cohort_sessions.csv").Session_ID)
mot = pd.read_csv(OUT / "motion.csv")   # the same for both shells

rows = {k: {} for k in ("main", "top", "cov", "all")}
n = {}
for b in (1500, 3000):
    s_all = g[g.shell_bval == b]
    s = s_all[s_all.Session_ID.isin(cohort)]
    male = (s.sex == "M").astype(float).values
    for gap, col in (("J_ln", "J_ln_D_mean"), ("J_lnS", "J_ln_S_mean")):
        y = s[col].values
        rows["main"][(b, gap)] = partial_r(y, s.age.values, [male])
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(200):
            a = s.age.values.copy()
            top = s.top90.values.astype(bool)
            a[top] = 90 + rng.exponential(2.5, top.sum())
            draws.append(partial_r(y, a, [male]))
        rows["top"][(b, gap)] = np.mean(draws)
        q = s.merge(mot, on="Subject_ID").dropna(
            subset=["motion_rel", "outlier_frac", "site"])
        Z = pd.get_dummies(q[["sex", "site"]], drop_first=True).astype(float)
        rows["cov"][(b, gap)] = partial_r(q[col].values, q.age.values,
                                          [Z.values, q.motion_rel.values,
                                           q.outlier_frac.values])
        rows["all"][(b, gap)] = partial_r(s_all[col].values, s_all.age.values,
                                          [(s_all.sex == "M").astype(float).values])
    n.update(main=len(s), top=len(s), cov=len(q), all=len(s_all))

# Signal-to-noise ratio (rows 5 and 6, and the numbers quoted in the text) ---------------------
nat = pd.read_csv(OUT / "native_pass.csv")
nat = nat[nat.Session_ID.isin(cohort)]
x = nat[(nat.shell_bval == 1500)][["Session_ID", "ROI", "SNR"]].assign(lnSNR=lambda t: np.log(t.SNR))
fl = pd.read_csv(OUT / "floor_null.csv")
fl = fl[fl.Session_ID.isin(cohort)].copy().assign(lnS0=lambda t: np.log(t.S0),
                                            lnsig=lambda t: np.log(t.sigma_sh6))
demo = g[g.shell_bval == 1500][["Session_ID", "age", "sex"]]
rows["snr"], rows["sigma"] = {}, {}
for b in (1500, 3000):
    s = g[(g.shell_bval == b) & g.Session_ID.isin(cohort)]
    s = s.merge(x[x.ROI == "CR_all"][["Session_ID", "lnSNR"]], on="Session_ID")
    t = s.merge(fl[fl.ROI == "CR_all"][["Session_ID", "lnsig"]], on="Session_ID")
    for gap, col in (("J_ln", "J_ln_D_mean"), ("J_lnS", "J_ln_S_mean")):
        rows["snr"][(b, gap)] = partial_r(s[col].values, s.age.values,
                                          [(s.sex == "M").astype(float).values, s.lnSNR.values])
        rows["sigma"][(b, gap)] = partial_r(t[col].values, t.age.values,
                                            [(t.sex == "M").astype(float).values, t.lnsig.values])
n.update(snr=len(s), sigma=len(t))

snr_lines = ["", "Signal-to-noise ratio, corona radiata. x = ln SNR (b = 0 signal over the SH-residual noise "
             "SD at b = 1500). Partial r with age, sex-adjusted, then also adjusted for x."]
cr = nat[nat.ROI == "CR_all"].merge(demo, on="Session_ID").merge(
    x[x.ROI == "CR_all"][["Session_ID", "lnSNR"]], on="Session_ID")
cr["male"] = (cr.sex == "M").astype(float)
for b in (1500, 3000):
    q = cr[cr.shell_bval == b]
    snr_lines.append(f"  b={b}: " + ", ".join(
        f"{m} {partial_r(q[m].values, q.age.values, [q.male.values]):+.3f} -> "
        f"{partial_r(q[m].values, q.age.values, [q.male.values, q.lnSNR.values]):+.3f}"
        for m in ("J_ln", "J_lnS", "FA", "MD")))
f1 = fl[fl.ROI == "CR_all"].merge(demo, on="Session_ID").merge(
    x[x.ROI == "CR_all"][["Session_ID", "lnSNR"]], on="Session_ID").copy()
f1["male"] = (f1.sex == "M").astype(float)
snr_lines.append(f"  r with age, sex-adjusted ({len(f1)} sessions with S0 and sigma): " + ", ".join(
    f"{k} {partial_r(f1[c].values, f1.age.values, [f1.male.values]):+.3f}"
    for k, c in (("ln SNR", "lnSNR"), ("ln S0", "lnS0"), ("ln sigma", "lnsig"))))
snr_lines.append("  ln sigma alone as a covariate, change from the same sessions without it: " + ", ".join(
    f"{gap} b{b} {rows['sigma'][(b, gap)] - partial_r(*_pair):+.3f}"
    for b in (1500, 3000) for gap, col in (("J_ln", "J_ln_D_mean"), ("J_lnS", "J_ln_S_mean"))
    for _pair in [(lambda t_: (t_[col].values, t_.age.values, [(t_.sex == "M").astype(float).values]))(
        g[(g.shell_bval == b) & g.Session_ID.isin(set(f1.Session_ID))])]))
piv = cr.pivot_table(index="Session_ID", columns="shell_bval", values="J_ln")
dB = (piv[3000] - piv[1500]).rename("dB").reset_index().merge(
    cr[cr.shell_bval == 1500][["Session_ID", "age", "male", "lnSNR"]], on="Session_ID")
snr_lines.append(f"  shell difference of J_ln (b3000 - b1500), r with age: "
                 f"{partial_r(dB.dB.values, dB.age.values, [dB.male.values]):+.3f}, with ln SNR "
                 f"{partial_r(dB.dB.values, dB.age.values, [dB.male.values, dB.lnSNR.values]):+.3f} "
                 f"(n = {len(dB)})")
ex = []
for nul in ("TaNc", "TaNvc", "DaNc", "DaNvc"):
    e = (f1.Jln3000_exact - f1.Jln1500_exact) - (f1[f"{nul}_Jln3000_exact"] - f1[f"{nul}_Jln1500_exact"])
    k = np.isfinite(e.values)
    ex.append(f"{nul} {partial_r(f1.lnSNR.values[k], e.values[k], [f1.male.values[k], f1.age.values[k]]):+.3f}")
snr_lines.append("  excess over each primary noise-floor null, r with ln SNR adjusted for sex and age: "
                 + ", ".join(ex))
print("\n".join(snr_lines))

labels = {"main": "Main analysis", "top": "Top-coded ages drawn above 90",
          "cov": "Site, motion and outliers as covariates",
          "all": "Non-standard acquisitions included",
          "snr": "Signal-to-noise ratio (log) as a covariate",
          "sigma": "Noise SD (log) as a covariate"}


def f(r):
    return f"${r:+.3f}$".replace("$-", "$-")


lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{$b=1500\,\mathrm{s/mm^2}$} & "
         r"\multicolumn{2}{c}{$b=3000\,\mathrm{s/mm^2}$}\\",
         r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
         r"Analysis & $N$ & $J_{\ln}$ & $J_{\ln}^{S}$ & $J_{\ln}$ & $J_{\ln}^{S}$\\", r"\midrule"]
out = []
for k, lab in labels.items():
    r = rows[k]
    lines.append(f"{lab} & {n[k]:,} & {f(r[(1500, 'J_ln')])} & {f(r[(1500, 'J_lnS')])} & "
                 f"{f(r[(3000, 'J_ln')])} & {f(r[(3000, 'J_lnS')])}" + r"\\")
    out.append(dict(analysis=k, N=n[k], **{f"{gap}_{b}": v for (b, gap), v in r.items()}))
lines += [r"\bottomrule", r"\end{tabular}"]
(TABLES / "tab_sens.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
pd.DataFrame(out).to_csv(OUT / "sensitivity.csv", index=False)
print(pd.DataFrame(out).round(3).to_string(index=False))
main = rows["main"]
lines = [f"{k}: N={n[k]}, " + ", ".join(f"{gap} b{b} {v:+.3f}" for (b, gap), v in r.items())
         for k, r in rows.items()]
lines.append("largest change from main: " + ", ".join(
    f"{k} {max(abs(r[key] - main[key]) for key in main):.3f}" for k, r in rows.items()
    if k != "main"))
m15 = g[(g.shell_bval == 1500) & g.Session_ID.isin(cohort)].merge(
    mot, on="Subject_ID").dropna(subset=["motion_rel"])
lines.append(f"head motion vs age (b=1500 sessions): r = "
             f"{np.corrcoef(m15.age, m15.motion_rel)[0, 1]:+.3f}, n = {len(m15)}")
print("\n".join(lines[-2:]))
(OUT / "sensitivity.txt").write_text("\n".join(lines + snr_lines) + "\n", encoding="utf-8")
