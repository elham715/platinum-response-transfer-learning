#!/usr/bin/env python3
"""
Aim 3: Tri-Omics Integration (RNA + 27K DNA Methylation + RPPA Proteomics, N=293) on 50 Conserved Biomarkers.
"""

# --- Section 1 ---
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

warnings.filterwarnings("ignore")

PROC = "../../processed_data"
TCGA = "../../data/tcga_ov"

# 1. Load Aim 1 (50-Gene Conserved Lasso) & Aim 2 (DANN) Patient Scores
aim1 = pd.read_csv(os.path.join(PROC, "gene_level_conserved_lasso_50_patient_predictions.csv"), index_col=0)
aim2 = pd.read_csv(os.path.join(PROC, "aim2_dann_50_conserved_ensemble_predictions.csv"), index_col=0)
df_50 = pd.read_csv(os.path.join(PROC, "gene_level_conserved_lasso_50_active_genes.csv"))
genes_50 = set(df_50["Gene"])

# 2. Load DNA Methylation 27K & map probes to the 50 Conserved Biomarkers
probe_map = pd.read_csv(os.path.join(TCGA, "illuminaMethyl27K_probeMap"), sep="\t")
pm_50 = probe_map[probe_map["gene"].isin(genes_50)].copy()
print(f"Methylation 27K probes mapped to our 50 Conserved Biomarkers: {len(pm_50)} probes across {pm_50["gene"].nunique()} / 50 genes")

meth_raw = pd.read_csv(os.path.join(TCGA, "HumanMethylation27.gz"), sep="\t", index_col=0)
# Keep primary tumor samples (-01) and trim to 12-char patient ID
meth_prim = [c for c in meth_raw.columns if c.endswith("-01")]
meth_sub = meth_raw.loc[meth_raw.index.intersection(pm_50["#id"]), meth_prim].copy()
meth_sub.columns = [c[:12] for c in meth_sub.columns]
meth_sub = meth_sub.T.groupby(level=0).mean()
# Impute any probe NaNs with column median
meth_sub = meth_sub.dropna(axis=1, thresh=int(0.8 * len(meth_sub)))
meth_sub = meth_sub.fillna(meth_sub.median())
print(f"Clean 50-Gene Methylation matrix: {meth_sub.shape}")

# 3. Load RPPA Proteomics
rppa_raw = pd.read_csv(os.path.join(TCGA, "RPPA.gz"), sep="\t", index_col=0)
rppa_prim = [c for c in rppa_raw.columns if c.endswith("-01")]
rppa_sub = rppa_raw[rppa_prim].copy()
rppa_sub.columns = [c[:12] for c in rppa_sub.columns]
rppa_sub = rppa_sub.T.groupby(level=0).mean()
rppa_sub = rppa_sub.dropna(axis=1, thresh=int(0.8 * len(rppa_sub)))
rppa_sub = rppa_sub.fillna(rppa_sub.median())
print(f"Clean RPPA Proteomics matrix: {rppa_sub.shape}")

# 4. Align Overlapping Tri-Omics Cohort
common_pts = sorted(list(set(aim1.index) & set(meth_sub.index) & set(rppa_sub.index)))
print(f"Overlapping Tri-Omics TCGA-OV Cohort: N = {len(common_pts)} patients")

cohort = aim1.loc[common_pts, ["PFI", "PFI_months", "age", "stage", "residual_disease", "Predicted_AUC"]].copy()
cohort.rename(columns={"Predicted_AUC": "RNA_50Gene_Score"}, inplace=True)
cohort["DANN_50Gene_Score"] = aim2.loc[common_pts, "dann_score"]
cohort["stage4"] = cohort["stage"].astype(str).str.contains("IV").astype(int)
cohort["subopt"] = (~cohort["residual_disease"].astype(str).str.contains("No Macroscopic")).astype(int)
cohort["age"] = cohort["age"].fillna(cohort["age"].median())

X_meth = meth_sub.loc[common_pts].values.astype(float)
X_rppa = rppa_sub.loc[common_pts].values.astype(float)
X_rna  = cohort[["RNA_50Gene_Score"]].values.astype(float)
X_clin = cohort[["age", "stage4", "subopt"]].values.astype(float)
time_m = cohort["PFI_months"].values
event  = cohort["PFI"].values.astype(int)

# --- Section 2 ---
# 5. Leak-Free 5-Fold Cross-Validated Multi-Omics Evaluation
def eval_cv_multiomics(blocks, label, n_pcs=5, penalizer=1.0, seed=42):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_score = np.zeros(len(common_pts))
    oof_high  = np.zeros(len(common_pts), dtype=int)

    for tr, te in skf.split(X_rna, event):
        feats_tr, feats_te = [], []
        for bname, mat in blocks:
            sc = StandardScaler()
            m_tr = sc.fit_transform(mat[tr])
            m_te = sc.transform(mat[te])
            if mat.shape[1] > n_pcs:
                pca = PCA(n_components=n_pcs, random_state=seed)
                m_tr = pca.fit_transform(m_tr)
                m_te = pca.transform(m_te)
            feats_tr.append(m_tr)
            feats_te.append(m_te)

        Z_tr = np.hstack(feats_tr)
        Z_te = np.hstack(feats_te)
        cols = [f"f{i}" for i in range(Z_tr.shape[1])]
        df_tr = pd.DataFrame(Z_tr, columns=cols)
        df_tr["T"] = time_m[tr]; df_tr["E"] = event[tr]
        df_te = pd.DataFrame(Z_te, columns=cols)

        cph = CoxPHFitter(penalizer=penalizer)
        cph.fit(df_tr, duration_col="T", event_col="E")
        lp_tr = cph.predict_log_partial_hazard(df_tr[cols]).values
        lp_te = cph.predict_log_partial_hazard(df_te[cols]).values

        oof_score[te] = lp_te
        oof_high[te]  = (lp_te >= np.median(lp_tr)).astype(int)

    lr = logrank_test(time_m[oof_high == 0], time_m[oof_high == 1],
                      event_observed_A=event[oof_high == 0], event_observed_B=event[oof_high == 1])

    df_eval = cohort[["PFI_months", "PFI", "age", "stage4", "subopt"]].copy()
    df_eval["is_sensitive"] = 1 - oof_high
    cph_u = CoxPHFitter().fit(df_eval[["PFI_months", "PFI", "is_sensitive"]], "PFI_months", "PFI")
    cph_m = CoxPHFitter().fit(df_eval[["PFI_months", "PFI", "is_sensitive", "age", "stage4", "subopt"]], "PFI_months", "PFI")
    u_hr, u_p = float(np.exp(cph_u.params_["is_sensitive"])), float(cph_u.summary.loc["is_sensitive", "p"])
    m_hr, m_p = float(np.exp(cph_m.params_["is_sensitive"])), float(cph_m.summary.loc["is_sensitive", "p"])
    c_idx = float(cph_m.concordance_index_)
    print(f"[{label:42s}] OOF KM p = {lr.p_value:.5f} | Uni HR = {u_hr:.3f} (p={u_p:.4f}) | MV HR = {m_hr:.3f} (p={m_p:.4f}) | C = {c_idx:.4f}")
    return dict(label=label, km_p=lr.p_value, uni_hr=u_hr, uni_p=u_p, mv_hr=m_hr, mv_p=m_p, c_index=c_idx, oof_score=oof_score, oof_high=oof_high)

# Also evaluate direct Aim 1 50-Gene RNA score on the exact same N=280/overlapping cohort (zero fitting!)
med_rna = np.median(cohort["RNA_50Gene_Score"])
high_rna = (cohort["RNA_50Gene_Score"] >= med_rna).astype(int).values
lr_rna = logrank_test(time_m[high_rna == 0], time_m[high_rna == 1],
                      event_observed_A=event[high_rna == 0], event_observed_B=event[high_rna == 1])
print(f"[Aim 1 Direct 50-Gene RNA (Tri-Omics N={len(common_pts)})] KM p = {lr_rna.p_value:.5f}")

res_list = []
res_list.append(eval_cv_multiomics([("RNA", X_rna)], "1. RNA Only (50-Gene Lasso Score)", n_pcs=5, penalizer=0.1))
res_list.append(eval_cv_multiomics([("Meth", X_meth)], "2. Methylation Only (50-Gene Probes)", n_pcs=5, penalizer=1.0))
res_list.append(eval_cv_multiomics([("RPPA", X_rppa)], "3. RPPA Proteomics Only", n_pcs=5, penalizer=1.0))
res_list.append(eval_cv_multiomics([("RNA", X_rna), ("Meth", X_meth)], "4. RNA + 50-Gene Methylation", n_pcs=5, penalizer=1.0))
res_list.append(eval_cv_multiomics([("RNA", X_rna), ("RPPA", X_rppa)], "5. RNA + RPPA Proteomics", n_pcs=5, penalizer=1.0))
res_list.append(eval_cv_multiomics([("RNA", X_rna), ("Meth", X_meth), ("RPPA", X_rppa)], "6. Full Tri-Omics (RNA+Meth+RPPA)", n_pcs=5, penalizer=1.0))
res_list.append(eval_cv_multiomics([("RNA", X_rna), ("Meth", X_meth), ("RPPA", X_rppa), ("Clin", X_clin)], "7. Tri-Omics + Clinical Covariates", n_pcs=5, penalizer=1.0))

# --- Section 3 ---
# 6. Save Results & Plot Kaplan-Meier Comparison
sum_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("oof_score", "oof_high")} for r in res_list])
sum_df.to_csv(os.path.join(PROC, "aim3_multiomics_50_conserved_summary.csv"), index=False)

tri = res_list[5]      # Full Tri-Omics (RNA+Meth+RPPA)
tri_clin = res_list[6] # Tri-Omics + Clinical

cohort["TriOmics_OOF_Score"] = tri["oof_score"]
cohort["TriOmics_Risk_Group"] = np.where(tri["oof_high"] == 1, "Resistant", "Sensitive")
cohort["TriOmics_Clin_OOF_Score"] = tri_clin["oof_score"]
cohort["TriOmics_Clin_Risk_Group"] = np.where(tri_clin["oof_high"] == 1, "Resistant", "Sensitive")
cohort.to_csv(os.path.join(PROC, "aim3_multiomics_50_conserved_predictions.csv"))

fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=300)

for ax, r_obj, title in [
    (axes[0], tri,      f"A. Tri-Omics Molecular Fusion (RNA+Meth+RPPA, N={len(common_pts)})"),
    (axes[1], tri_clin, f"B. Tri-Omics + Clinical Covariates (N={len(common_pts)})")
]:
    hi = r_obj["oof_high"]
    kmf_s, kmf_r = KaplanMeierFitter(), KaplanMeierFitter()
    kmf_s.fit(time_m[hi == 0], event[hi == 0], label=f"Predicted Sensitive (N={(hi==0).sum()})")
    kmf_r.fit(time_m[hi == 1], event[hi == 1], label=f"Predicted Resistant (N={(hi==1).sum()})")
    kmf_s.plot(ax=ax, color="#4DBBD5", linewidth=2.5)
    kmf_r.plot(ax=ax, color="#E64B35", linewidth=2.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Time (Months)"); ax.set_ylabel("Progression-Free Interval Probability")
    ax.set_ylim(0, 1.02); ax.grid(True, linestyle="--", alpha=0.4)
    ax.annotate(f"OOF Log-Rank p = {r_obj["km_p"]:.5f}\nUni HR = {r_obj["uni_hr"]:.3f} (p={r_obj["uni_p"]:.4f})\nC-index = {r_obj["c_index"]:.4f}",
                xy=(0.04, 0.14), xycoords="axes fraction", bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#888", alpha=0.92), fontsize=9.5)

plt.tight_layout()
fig_out = os.path.join(PROC, "Aim3_Figure_KM_Multiomics_50_Conserved.png")
plt.savefig(fig_out)
plt.close()
print(f"Saved Aim 3 figure: {fig_out}")
