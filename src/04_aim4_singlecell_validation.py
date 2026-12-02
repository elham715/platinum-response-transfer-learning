#!/usr/bin/env python3
"""
Aim 4: Single-Cell RNA-seq Validation (GSE146026, 9,609 HGSOC Ascites Cells) of the Frozen 50-Gene Signature.
"""

# --- Section 1 ---
import os, gzip, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, kruskal

warnings.filterwarnings("ignore")

PROC = "../../processed_data"
SC_PATH = "../../data/single_cell/GSE146026_Izar_HGSOC_ascites_10x_log.tsv.gz"

# 1. Load 50 Conserved Lasso Biomarkers (frozen CCLE weights)
df_50 = pd.read_csv(os.path.join(PROC, "gene_level_conserved_lasso_50_active_genes.csv"))
coef_map = dict(zip(df_50["Gene"], df_50["Model_Coef"]))
genes_50 = set(df_50["Gene"])

# Canonical lineage markers for HGSOC ascites cell-type annotation
lineage_markers = {
    "EPCAM", "KRT19", "KRT8", "PAX8", "WFDC2",       # Malignant Epithelial
    "CD14", "CD68", "CSF1R", "C1QA", "TYROBP",       # Macrophage / Myeloid
    "DCN", "COL1A1", "COL1A2", "LUM", "CALB2",       # Fibroblast / Mesothelial
    "CD3D", "CD3E", "NKG7", "CD79A", "MS4A1"         # Lymphocytes (T/NK/B)
}
target_genes = genes_50 | lineage_markers

# 2. Stream single-cell matrix (metadata rows 0-7 + target genes only)
meta = {}
expr_rows = {}
with gzip.open(SC_PATH, "rt") as f:
    header = f.readline().strip().split("\t")
    cell_ids = header[1:]
    for _ in range(7):
        parts = f.readline().strip().split("\t")
        meta[parts[0]] = parts[1:]
    for line in f:
        tab_idx = line.find("\t")
        if tab_idx == -1:
            continue
        gname = line[:tab_idx]
        if gname in target_genes:
            vals = np.fromstring(line[tab_idx+1:], sep="\t", dtype=np.float32)
            expr_rows[gname] = vals

meta_df = pd.DataFrame(meta, index=cell_ids)
meta_df["TSNE_x"] = meta_df["TSNE_x"].astype(float)
meta_df["TSNE_y"] = meta_df["TSNE_y"].astype(float)
expr_df = pd.DataFrame(expr_rows, index=cell_ids)

found_50 = sorted(list(genes_50 & set(expr_df.columns)))
print(f"Loaded {len(meta_df)} single cells across {meta_df["patient"].nunique()} HGSOC patients and {meta_df["clst"].nunique()} clusters.")
print(f"Matched {len(found_50)} / 50 Conserved Lasso Biomarkers in GSE146026 single-cell RNA-seq.")

# --- Section 2 ---
# 3. Annotate Clusters into Major Cell Lineages using Canonical Markers
def mean_score(glist):
    avail = [g for g in glist if g in expr_df.columns]
    return expr_df[avail].mean(axis=1)

meta_df["Epithelial_Marker"] = mean_score(["EPCAM", "KRT19", "KRT8", "PAX8", "WFDC2"])
meta_df["Myeloid_Marker"]    = mean_score(["CD14", "CD68", "CSF1R", "C1QA", "TYROBP"])
meta_df["Fibroblast_Marker"] = mean_score(["DCN", "COL1A1", "COL1A2", "LUM", "CALB2"])
meta_df["Lymphocyte_Marker"] = mean_score(["CD3D", "CD3E", "NKG7", "CD79A", "MS4A1"])

# Assign cluster-level cell type by dominant canonical lineage marker
clst_means = meta_df.groupby("clst")[["Epithelial_Marker", "Myeloid_Marker", "Fibroblast_Marker", "Lymphocyte_Marker"]].mean()
label_map = {
    "Epithelial_Marker": "Malignant Epithelial",
    "Myeloid_Marker":    "Macrophage / Myeloid",
    "Fibroblast_Marker": "Fibroblast / Mesothelial",
    "Lymphocyte_Marker": "Lymphocyte (T/B/NK)"
}
clst_type = clst_means.idxmax(axis=1).map(label_map).to_dict()
meta_df["Cell_Type"] = meta_df["clst"].map(clst_type)

print("Cell Type Breakdown across 9,609 HGSOC Ascites Single Cells:")
print(meta_df["Cell_Type"].value_counts())

# 4. Project Frozen 50-Gene Conserved Lasso Signature onto Every Single Cell
X_sc_50 = expr_df[found_50].values.astype(float)
# Z-score per gene across cells (skip zero-variance genes if any)
stds = X_sc_50.std(axis=0)
valid_m = stds > 1e-6
valid_genes = [g for g, ok in zip(found_50, valid_m) if ok]
Z_sc = (X_sc_50[:, valid_m] - X_sc_50[:, valid_m].mean(axis=0)) / stds[valid_m]
weights = np.array([coef_map[g] for g in valid_genes], dtype=float)

# Higher score = Higher Predicted Cisplatin AUC = More Resistant; Lower score = More Sensitive
meta_df["Cisplatin_50Gene_Score"] = Z_sc @ weights

# Also compute Pro-Sensitivity vs Pro-Resistance sub-scores (unweighted expression activity)
sens_g = [g for g in valid_genes if coef_map[g] < 0]
res_g  = [g for g in valid_genes if coef_map[g] > 0]
meta_df["Pro_Sensitivity_Activity"] = expr_df[sens_g].mean(axis=1)
meta_df["Pro_Resistance_Activity"]  = expr_df[res_g].mean(axis=1)

print(f"\nActive genes projected (non-zero variance in scRNA-seq): {len(valid_genes)} / 50 (Sens={len(sens_g)}, Res={len(res_g)})")
print("\n=== 50-GENE CISPLATIN SCORE BY CELL TYPE ===")
ct_summary = meta_df.groupby("Cell_Type")[["Cisplatin_50Gene_Score", "Pro_Sensitivity_Activity", "Pro_Resistance_Activity"]].agg(["count", "mean", "median"])
print(ct_summary)

# Statistical test: Malignant Epithelial vs Non-Malignant Microenvironment
mal = meta_df[meta_df["Cell_Type"] == "Malignant Epithelial"]["Cisplatin_50Gene_Score"]
non_mal = meta_df[meta_df["Cell_Type"] != "Malignant Epithelial"]["Cisplatin_50Gene_Score"]
u_stat, u_p = mannwhitneyu(mal, non_mal, alternative="two-sided")
kw_stat, kw_p = kruskal(*[g["Cisplatin_50Gene_Score"].values for _, g in meta_df.groupby("Cell_Type")])
print(f"\nMalignant Epithelial vs Non-Malignant (Mann-Whitney U): p = {u_p:.3e}")
print(f"Across All 4 Cell Types (Kruskal-Wallis): H = {kw_stat:.2f}, p = {kw_p:.3e}")

# Donor-level heterogeneity inside Malignant Epithelial cells only
mal_df = meta_df[meta_df["Cell_Type"] == "Malignant Epithelial"].copy()
donor_counts = mal_df["patient"].value_counts()
valid_donors = donor_counts[donor_counts >= 20].index.tolist()
mal_valid = mal_df[mal_df["patient"].isin(valid_donors)].copy()

kw_d_stat, kw_d_p = kruskal(*[g["Cisplatin_50Gene_Score"].values for _, g in mal_valid.groupby("patient")])
donor_stats = mal_valid.groupby("patient")["Cisplatin_50Gene_Score"].agg(["count", "mean", "median", "std"]).sort_values("median")
donor_stats["Phenotype"] = np.where(donor_stats["median"] >= donor_stats["median"].median(), "Resistant-Enriched", "Sensitive-Enriched")
print(f"\n=== MALIGNANT EPITHELIAL INTER-PATIENT HETEROGENEITY (Kruskal-Wallis H={kw_d_stat:.2f}, p={kw_d_p:.3e}) ===")
print(donor_stats)

# --- Section 3 ---
# 5. Save Single-Cell Tables & Generate 3-Panel Publication Figure
meta_df.to_csv(os.path.join(PROC, "aim4_single_cell_50_conserved_scores.csv"))
donor_stats.to_csv(os.path.join(PROC, "aim4_donor_level_50_conserved_summary.csv"))

fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), dpi=300)

# Panel A: t-SNE by Cell Type
ax = axes[0]
palette = {
    "Malignant Epithelial":     "#E64B35",
    "Macrophage / Myeloid":     "#4DBBD5",
    "Fibroblast / Mesothelial": "#00A087",
    "Lymphocyte (T/B/NK)":      "#3C5488"
}
for ct, col in palette.items():
    sub = meta_df[meta_df["Cell_Type"] == ct]
    ax.scatter(sub["TSNE_x"], sub["TSNE_y"], s=3, alpha=0.65, c=col, label=f"{ct} (n={len(sub)})")
ax.set_title("A. HGSOC Ascites Landscape (GSE146026, N=9,609)", fontsize=11, fontweight="bold")
ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
ax.legend(markerscale=3.5, fontsize=8.5, loc="best", frameon=True)

# Panel B: t-SNE colored by 50-Gene Conserved Cisplatin Score
ax = axes[1]
vmin, vmax = np.percentile(meta_df["Cisplatin_50Gene_Score"], [2, 98])
sc = ax.scatter(meta_df["TSNE_x"], meta_df["TSNE_y"], c=meta_df["Cisplatin_50Gene_Score"],
                cmap="RdBu_r", vmin=vmin, vmax=vmax, s=3, alpha=0.75)
cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("50-Gene Cisplatin Score\n(Blue=Sensitive, Red=Resistant)", fontsize=8.5)
ax.set_title(f"B. 50-Gene Conserved Signature Projection\n(Epithelial vs TME p = {u_p:.1e})", fontsize=11, fontweight="bold")
ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")

# Panel C: Malignant Epithelial Inter-Patient Heterogeneity
ax = axes[2]
ordered_donors = donor_stats.index.tolist()
box_data = [mal_valid[mal_valid["patient"] == d]["Cisplatin_50Gene_Score"].values for d in ordered_donors]
bp = ax.boxplot(box_data, patch_artist=True, showfliers=False, widths=0.6)
for patch, d in zip(bp["boxes"], ordered_donors):
    patch.set_facecolor("#4DBBD5" if donor_stats.loc[d, "Phenotype"] == "Sensitive-Enriched" else "#E64B35")
    patch.set_alpha(0.75)
ax.axhline(0, color="#333333", linestyle="--", linewidth=1, alpha=0.7)
ax.set_xticks(range(1, len(ordered_donors) + 1))
ax.set_xticklabels([f"P{d}\n(n={int(donor_stats.loc[d, "count"])})" for d in ordered_donors], fontsize=8.5)
ax.set_title(f"C. Malignant Epithelial Resistance by Donor\n(Kruskal-Wallis p = {kw_d_p:.1e})", fontsize=11, fontweight="bold")
ax.set_ylabel("50-Gene Cisplatin Score (Higher = Resistant)")
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
fig_out = os.path.join(PROC, "Aim4_Figure_SingleCell_50_Conserved_Biomarkers.png")
plt.savefig(fig_out)
plt.close()
print(f"Saved Aim 4 figure: {fig_out}")
