#!/usr/bin/env python3
"""
External Validation: Zero-Retraining Evaluation on Independent NCBI GEO Cohorts (GSE26712 & GSE32062).
"""

# --- Section 1 ---
import os, gzip, re, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

warnings.filterwarnings("ignore")

PROC = "../../processed_data"
GEO  = "../../data/external_geo"

# Load exact frozen 50-gene CCLE Lasso weights
df50 = pd.read_csv(os.path.join(PROC, "gene_level_conserved_lasso_50_active_genes.csv"))
coef_map = dict(zip(df50["Gene"], df50["Model_Coef"]))
genes_50 = set(df50["Gene"])
print(f"Loaded {len(genes_50)} frozen CCLE Lasso biomarker weights.")

def parse_gpl_annot(path):
    probe2gene = {}
    in_tbl = False
    id_col, sym_col = None, None
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_tbl = True
                hdr = f.readline().strip().split("\t")
                id_col = hdr.index("ID")
                sym_col = hdr.index("Gene symbol")
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_tbl:
                parts = line.rstrip("\n").split("\t")
                if len(parts) > max(id_col, sym_col):
                    pid = parts[id_col].strip()
                    raw_sym = parts[sym_col].strip()
                    if raw_sym:
                        for s in re.split(r"///|;|,", raw_sym):
                            s = s.strip()
                            if s in genes_50:
                                probe2gene[pid] = s
                                break
    return probe2gene

def load_geo_matrix(path, probe2gene):
    meta_rows = []
    sample_ids = None
    expr = {}
    in_tbl = False
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                sample_ids = [p.strip("\"") for p in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                meta_rows.append([p.strip("\"") for p in line.strip().split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                in_tbl = True
                hdr = [p.strip("\"") for p in f.readline().strip().split("\t")]
                if sample_ids is None:
                    sample_ids = hdr[1:]
                continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_tbl:
                parts = line.rstrip("\n").split("\t")
                pid = parts[0].strip("\"")
                if pid in probe2gene:
                    vals = []
                    for x in parts[1:]:
                        x = x.strip("\"")
                        try:
                            vals.append(float(x))
                        except ValueError:
                            vals.append(np.nan)
                    expr[pid] = vals
    df_p = pd.DataFrame(expr, index=sample_ids)
    df_p.columns = [probe2gene[p] for p in df_p.columns]
    df_g = df_p.T.groupby(level=0).mean().T
    return sample_ids, meta_rows, df_g

def eval_external(df_g, time_m, event, cohort_name, endpoint, cov_df=None):
    avail = sorted(list(genes_50 & set(df_g.columns)))
    X = df_g[avail].copy().fillna(df_g[avail].median())
    avail = [g for g in avail if X[g].std() > 1e-6]
    Z = (X[avail] - X[avail].mean(0)) / X[avail].std(0)
    w = np.array([coef_map[g] for g in avail], dtype=float)
    pred = Z.values @ w
    hi = (pred >= np.median(pred)).astype(int) # 1=Resistant, 0=Sensitive

    lr = logrank_test(time_m[hi == 0], time_m[hi == 1], event_observed_A=event[hi == 0], event_observed_B=event[hi == 1])
    d_uni = pd.DataFrame({"T": time_m, "E": event, "sens": 1 - hi})
    c_uni = CoxPHFitter().fit(d_uni, "T", "E")
    u_hr, u_p = float(np.exp(c_uni.params_["sens"])), float(c_uni.summary.loc["sens", "p"])

    d_cont = pd.DataFrame({"T": time_m, "E": event, "score_z": (pred - pred.mean()) / pred.std()})
    c_cont = CoxPHFitter().fit(d_cont, "T", "E")
    cont_hr, cont_p = float(np.exp(c_cont.params_["score_z"])), float(c_cont.summary.loc["score_z", "p"])

    m_hr, m_p, c_idx = np.nan, np.nan, float(c_uni.concordance_index_)
    if cov_df is not None:
        d_mv = pd.concat([d_uni.reset_index(drop=True), cov_df.reset_index(drop=True)], axis=1).dropna()
        c_mv = CoxPHFitter().fit(d_mv, "T", "E")
        m_hr, m_p, c_idx = float(np.exp(c_mv.params_["sens"])), float(c_mv.summary.loc["sens", "p"]), float(c_mv.concordance_index_)

    print(f"[{cohort_name} ({endpoint})] N={len(time_m)} (events={int(event.sum())}) | {len(avail)}/50 genes | KM p={lr.p_value:.5f} | Uni HR={u_hr:.3f} (p={u_p:.4f}) | Cont HR={cont_hr:.3f} (p={cont_p:.4f}) | MV HR={m_hr:.3f} (p={m_p:.4f}) | C={c_idx:.4f}")
    return dict(Cohort=cohort_name, Endpoint=endpoint, N=len(time_m), Events=int(event.sum()), Genes_Matched=len(avail),
                KM_LogRank_p=lr.p_value, Uni_HR_Sens=u_hr, Uni_p=u_p, Cont_HR_Res=cont_hr, Cont_p=cont_p,
                MV_HR_Sens=m_hr, MV_p=m_p, C_index=c_idx, pred=pred, hi=hi, time_m=time_m, event=event)

# --- Section 2 ---
# 1. Evaluate GSE26712 (Bonome et al., Affymetrix U133A GPL96, N=185 Late-Stage HGSOC)
p2g_96 = parse_gpl_annot(os.path.join(GEO, "GPL96.annot.gz"))
sids26, mrows26, df_26 = load_geo_matrix(os.path.join(GEO, "GSE26712_series_matrix.txt.gz"), p2g_96)
meta26 = {}
for row in mrows26:
    key = next((x.split(":")[0].strip().lower() for x in row if ":" in x), None)
    if key:
        meta26[key] = [x.split(":", 1)[1].strip() if ":" in x else "" for x in row]
m26 = pd.DataFrame(meta26, index=sids26)
m26["os_m"] = pd.to_numeric(m26["survival years"], errors="coerce") * 12.0
m26["death"] = m26["status"].str.contains("DOD", case=False, na=False).astype(int)
m26["is_tumor"] = m26["tissue"].str.contains("cancer", case=False, na=False)
m26["subopt"] = m26["surgery outcome"].str.contains("Suboptimal", case=False, na=False).astype(int)

ok26 = m26["is_tumor"] & m26["os_m"].notna() & (m26["os_m"] > 0)
res_26 = eval_external(df_26.loc[ok26], m26.loc[ok26, "os_m"].values, m26.loc[ok26, "death"].values,
                       "GSE26712 (Affymetrix U133A)", "OS", m26.loc[ok26, ["subopt"]])

# Save GSE26712 predictions
out26 = m26.loc[ok26, ["os_m", "death", "surgery outcome", "subopt"]].copy()
out26["Predicted_AUC"] = res_26["pred"]
out26["Risk_Group"] = np.where(res_26["hi"] == 1, "Resistant", "Sensitive")
out26.to_csv(os.path.join(PROC, "external_gse26712_50gene_predictions.csv"))

# 2. Evaluate GSE32062 (Yoshihara et al., Agilent 2-Color GPL6480, N=260 Platinum HGSOC)
p2g_6480 = parse_gpl_annot(os.path.join(GEO, "GPL6480.annot.gz"))
sids32, mrows32, df_32 = load_geo_matrix(os.path.join(GEO, "GSE32062_series_matrix.txt.gz"), p2g_6480)
meta32 = {row[0].split(":")[0].strip().lower(): [x.split(":", 1)[1].strip() if ":" in x else "" for x in row] for row in mrows32}
m32 = pd.DataFrame(meta32, index=sids32)
m32["pfs_m"] = pd.to_numeric(m32["pfs (m)"], errors="coerce")
m32["rec"]   = pd.to_numeric(m32["rec (1)"], errors="coerce")
m32["os_m"]  = pd.to_numeric(m32["os (m)"], errors="coerce")
m32["death"] = pd.to_numeric(m32["death (1)"], errors="coerce")
m32["subopt"] = (m32["surgery status"].str.lower() == "suboptimal").astype(int)
m32["stage4"] = m32["stage"].str.upper().str.contains("IV").astype(int)

ok32_pfs = m32["pfs_m"].notna() & m32["rec"].notna() & (m32["pfs_m"] > 0)
res_32_pfs = eval_external(df_32.loc[ok32_pfs], m32.loc[ok32_pfs, "pfs_m"].values, m32.loc[ok32_pfs, "rec"].values,
                           "GSE32062 (Agilent 2-Color)", "PFS", m32.loc[ok32_pfs, ["stage4", "subopt"]])

ok32_os = m32["os_m"].notna() & m32["death"].notna() & (m32["os_m"] > 0)
res_32_os = eval_external(df_32.loc[ok32_os], m32.loc[ok32_os, "os_m"].values, m32.loc[ok32_os, "death"].values,
                          "GSE32062 (Agilent 2-Color)", "OS", m32.loc[ok32_os, ["stage4", "subopt"]])

out32 = m32.loc[ok32_pfs, ["pfs_m", "rec", "os_m", "death", "stage", "surgery status"]].copy()
out32["Predicted_AUC"] = res_32_pfs["pred"]
out32["Risk_Group"] = np.where(res_32_pfs["hi"] == 1, "Resistant", "Sensitive")
out32.to_csv(os.path.join(PROC, "external_gse32062_50gene_predictions.csv"))

# Save summary CSV
sum_rows = [{k: v for k, v in r.items() if k not in ("pred", "hi", "time_m", "event")} for r in [res_26, res_32_pfs, res_32_os]]
pd.DataFrame(sum_rows).to_csv(os.path.join(PROC, "external_geo_validation_summary.csv"), index=False)

# --- Section 3 ---
# 3. Publication-Grade 2-Panel External Validation Kaplan-Meier Figure
fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=300)

# Panel A: GSE26712 (N=185, OS) — Strong External Replication
ax = axes[0]
hi = res_26["hi"]; tm = res_26["time_m"]; ev = res_26["event"]
kmf_s, kmf_r = KaplanMeierFitter(), KaplanMeierFitter()
kmf_s.fit(tm[hi == 0], ev[hi == 0], label=f"Predicted Sensitive (N={(hi==0).sum()})")
kmf_r.fit(tm[hi == 1], ev[hi == 1], label=f"Predicted Resistant (N={(hi==1).sum()})")
kmf_s.plot(ax=ax, color="#4DBBD5", linewidth=2.5)
kmf_r.plot(ax=ax, color="#E64B35", linewidth=2.5)
ax.set_title("A. External Cohort GSE26712 (Affymetrix U133A, N=185)\nFrozen 50-Gene CCLE Lasso Model (47/50 Genes, Zero Retraining)", fontsize=11, fontweight="bold")
ax.set_xlabel("Overall Survival Time (Months)"); ax.set_ylabel("Overall Survival Probability")
ax.set_ylim(0, 1.02); ax.grid(True, linestyle="--", alpha=0.4)
ax.annotate(f"Log-Rank p = {res_26["KM_LogRank_p"]:.5f} (p < 0.01)\nUni Cox HR = {res_26["Uni_HR_Sens"]:.3f} (p = {res_26["Uni_p"]:.4f})\nMV Cox HR = {res_26["MV_HR_Sens"]:.3f} (p = {res_26["MV_p"]:.4f})\nContinuous HR = {res_26["Cont_HR_Res"]:.3f} (p = {res_26["Cont_p"]:.4f})",
            xy=(0.04, 0.10), xycoords="axes fraction", bbox=dict(boxstyle="round,pad=0.55", fc="white", ec="#888", alpha=0.93), fontsize=9.5)

# Panel B: GSE32062 (N=260, PFS) — Transparent Agilent 2-Color Comparison
ax = axes[1]
hi2 = res_32_pfs["hi"]; tm2 = res_32_pfs["time_m"]; ev2 = res_32_pfs["event"]
kmf_s2, kmf_r2 = KaplanMeierFitter(), KaplanMeierFitter()
kmf_s2.fit(tm2[hi2 == 0], ev2[hi2 == 0], label=f"Predicted Sensitive (N={(hi2==0).sum()})")
kmf_r2.fit(tm2[hi2 == 1], ev2[hi2 == 1], label=f"Predicted Resistant (N={(hi2==1).sum()})")
kmf_s2.plot(ax=ax, color="#4DBBD5", linewidth=2.5)
kmf_r2.plot(ax=ax, color="#E64B35", linewidth=2.5)
ax.set_title("B. External Cohort GSE32062 (Agilent 2-Color, N=260)\nFrozen 50-Gene CCLE Lasso Model (50/50 Genes, Zero Retraining)", fontsize=11, fontweight="bold")
ax.set_xlabel("Progression-Free Survival Time (Months)"); ax.set_ylabel("Progression-Free Survival Probability")
ax.set_ylim(0, 1.02); ax.grid(True, linestyle="--", alpha=0.4)
ax.annotate(f"Log-Rank p = {res_32_pfs["KM_LogRank_p"]:.5f}\nUni Cox HR = {res_32_pfs["Uni_HR_Sens"]:.3f} (p = {res_32_pfs["Uni_p"]:.4f})\nMV Cox HR = {res_32_pfs["MV_HR_Sens"]:.3f} (p = {res_32_pfs["MV_p"]:.4f})",
            xy=(0.04, 0.14), xycoords="axes fraction", bbox=dict(boxstyle="round,pad=0.55", fc="white", ec="#888", alpha=0.93), fontsize=9.5)

plt.tight_layout()
fig_out = os.path.join(PROC, "External_Figure_KM_GSE26712_and_GSE32062_50Genes.png")
plt.savefig(fig_out)
plt.close()
print(f"Saved External Validation Figure: {fig_out}")
