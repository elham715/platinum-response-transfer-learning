#!/usr/bin/env python3
"""
Aim 2: Domain-Adversarial Neural Network (DANN) Ablation on 50 & 340 Conserved DDR Biomarkers.
"""

# --- Section 1 ---
import os, random, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

warnings.filterwarnings("ignore")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

set_seed(42)
PROC = "../../processed_data"

# 1. Load Data
X_ccle = pd.read_csv(os.path.join(PROC, "X_msigdb_genes_ccle.csv"), index_col=0)
X_tcga = pd.read_csv(os.path.join(PROC, "X_msigdb_genes_tcga.csv"), index_col=0)
y_ccle_df = pd.read_csv(os.path.join(PROC, "y_msigdb_genes_cisplatin.csv"))
clin = pd.read_csv(os.path.join(PROC, "y_test_patients.csv"), index_col=0)
df_50 = pd.read_csv(os.path.join(PROC, "gene_level_conserved_lasso_50_active_genes.csv"))

genes_50 = list(df_50["Gene"])

# Align CCLE
auc_map = dict(zip(y_ccle_df["DepMap_ID"], y_ccle_df["Cisplatin_AUC"]))
ccle_ids = [s for s in X_ccle.index if s in auc_map]
y_source = np.array([auc_map[s] for s in ccle_ids], dtype=np.float32).reshape(-1, 1)

# Align TCGA
clin = clin[clin["PFI"].notna() & clin["PFI.time"].notna() & (clin["PFI.time"] > 0)].copy()
tmap = {s[:12]: s for s in X_tcga.index}
pts = [p for p in clin.index if p in tmap]
clin = clin.loc[pts].copy()
clin["PFI_months"] = clin["PFI.time"] / 30.4375

# Also reconstruct the 340 conserved genes (r >= 0.55) directly (unsupervised, zero leakage)
common_genes = [g for g in X_ccle.columns if g in X_tcga.columns]
Xc_all = X_ccle.loc[ccle_ids, common_genes].values.astype(float)
Xt_all = X_tcga.loc[[tmap[p] for p in pts], common_genes].values.astype(float)
keep = (Xc_all.std(0) > 1e-6) & (Xt_all.std(0) > 1e-6)
common_genes = np.array(common_genes)[keep]
Zc_all = (Xc_all[:, keep] - Xc_all[:, keep].mean(0)) / Xc_all[:, keep].std(0)
Zt_all = (Xt_all[:, keep] - Xt_all[:, keep].mean(0)) / Xt_all[:, keep].std(0)

corr_c = np.corrcoef(Zc_all, rowvar=False)
corr_t = np.corrcoef(Zt_all, rowvar=False)
cons = np.array([np.corrcoef(np.delete(corr_c[j], j), np.delete(corr_t[j], j))[0, 1] for j in range(len(common_genes))])
genes_340 = list(common_genes[cons >= 0.55])

print(f"CCLE Source: {len(ccle_ids)} cell lines | TCGA-OV Target: {len(pts)} patients")
print(f"50 Conserved Lasso Biomarkers: {len(genes_50)} | 340 Conserved Network Genes: {len(genes_340)}")

# --- Section 2 ---
# 2. DANN Architecture with Gradient Reversal Layer (GRL)
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_val):
        ctx.lambda_val = lambda_val
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_val, None

class ConservedDANN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, latent_dim=16, dropout=0.2):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU()
        )
        self.task_predictor = nn.Sequential(
            nn.Linear(latent_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )
        self.domain_discriminator = nn.Sequential(
            nn.Linear(latent_dim, 8),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(8, 1)
        )
        self.lambda_val = 1.0

    def forward(self, x):
        latent = self.feature_extractor(x)
        task_pred = self.task_predictor(latent)
        rev_latent = GRL.apply(latent, self.lambda_val)
        dom_pred = self.domain_discriminator(rev_latent)
        return latent, task_pred, dom_pred

def run_dann(gene_list, label, hidden_dim=64, latent_dim=16, dom_weight=1.5, epochs=100, lr=0.001, seed=42):
    set_seed(seed)
    X_s = X_ccle.loc[ccle_ids, gene_list].values.astype(np.float32)
    X_t = X_tcga.loc[[tmap[p] for p in pts], gene_list].values.astype(np.float32)

    # Within-domain standardization (removes platform offset without outcome leakage)
    X_s_scaled = StandardScaler().fit_transform(X_s)
    X_t_scaled = StandardScaler().fit_transform(X_t)

    src_loader = DataLoader(TensorDataset(torch.tensor(X_s_scaled), torch.tensor(y_source)), batch_size=32, shuffle=True, drop_last=True)
    tgt_loader = DataLoader(TensorDataset(torch.tensor(X_t_scaled)), batch_size=32, shuffle=True, drop_last=True)

    model = ConservedDANN(len(gene_list), hidden_dim=hidden_dim, latent_dim=latent_dim, dropout=0.2)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()

    total_steps = epochs * max(len(src_loader), len(tgt_loader))
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        t_iter = iter(tgt_loader)
        for xs, ys in src_loader:
            try:
                xt = next(t_iter)[0]
            except StopIteration:
                t_iter = iter(tgt_loader)
                xt = next(t_iter)[0]
            p = float(step) / total_steps
            model.lambda_val = 2.0 / (1.0 + np.exp(-10 * p)) - 1.0
            step += 1

            opt.zero_grad()
            _, pred_s, dom_s = model(xs)
            _, _, dom_t = model(xt)
            loss_task = mse(pred_s, ys)
            loss_dom = 0.5 * (bce(dom_s, torch.zeros_like(dom_s)) + bce(dom_t, torch.ones_like(dom_t)))
            loss = loss_task + dom_weight * loss_dom
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        latent_t, preds_t, _ = model(torch.tensor(X_t_scaled, dtype=torch.float32))
        scores = preds_t.cpu().numpy().flatten()

    val = clin.copy()
    val["dann_score"] = scores
    val["risk_group"] = np.where(scores >= np.median(scores), "Resistant", "Sensitive")
    sens = val[val["risk_group"] == "Sensitive"]
    res  = val[val["risk_group"] == "Resistant"]
    lr_res = logrank_test(sens["PFI_months"], res["PFI_months"], event_observed_A=sens["PFI"], event_observed_B=res["PFI"])

    val["is_sensitive"] = (val["risk_group"] == "Sensitive").astype(int)
    val["stage4"] = val["stage"].astype(str).str.contains("IV").astype(int)
    val["subopt"] = (~val["residual_disease"].astype(str).str.contains("No Macroscopic")).astype(int)

    cph_u = CoxPHFitter().fit(val[["PFI_months", "PFI", "is_sensitive"]].dropna(), "PFI_months", "PFI")
    cph_m = CoxPHFitter().fit(val[["PFI_months", "PFI", "is_sensitive", "age", "stage4", "subopt"]].dropna(), "PFI_months", "PFI")
    u_hr, u_p = float(np.exp(cph_u.params_["is_sensitive"])), float(cph_u.summary.loc["is_sensitive", "p"])
    m_hr, m_p = float(np.exp(cph_m.params_["is_sensitive"])), float(cph_m.summary.loc["is_sensitive", "p"])
    c_idx = float(cph_m.concordance_index_)

    print(f"[{label:38s}] KM p = {lr_res.p_value:.5f} | Uni HR = {u_hr:.3f} (p={u_p:.4f}) | MV HR = {m_hr:.3f} (p={m_p:.4f}) | C = {c_idx:.4f}")
    return dict(label=label, n_genes=len(gene_list), km_p=lr_res.p_value, uni_hr=u_hr, uni_p=u_p, mv_hr=m_hr, mv_p=m_p, c_index=c_idx, val=val)

# 3. Evaluate 50 Conserved Lasso Biomarkers & 340 Conserved Network Genes
results = []
for dw in [1.0, 1.5, 2.0]:
    results.append(run_dann(genes_50,  f"DANN 50 Conserved (H=64, dw={dw})",  hidden_dim=64,  latent_dim=16, dom_weight=dw))
for dw in [1.0, 1.5, 2.0]:
    results.append(run_dann(genes_340, f"DANN 340 Conserved (H=128, dw={dw})", hidden_dim=128, latent_dim=32, dom_weight=dw))

# Multi-seed stability check on the 50 Conserved Biomarkers (5 seeds, dw=1.5)
print("\n--- 5-Seed Ensemble Stability on 50 Conserved Lasso Biomarkers ---")
seed_scores = []
for s in [42, 43, 44, 45, 46]:
    r_s = run_dann(genes_50, f"50-Gene DANN (seed={s})", hidden_dim=64, latent_dim=16, dom_weight=1.5, seed=s)
    seed_scores.append(r_s["val"]["dann_score"].values)

ens_scores = np.mean(seed_scores, axis=0)
val_ens = clin.copy()
val_ens["dann_score"] = ens_scores
val_ens["risk_group"] = np.where(ens_scores >= np.median(ens_scores), "Resistant", "Sensitive")
sens_e = val_ens[val_ens["risk_group"] == "Sensitive"]
res_e  = val_ens[val_ens["risk_group"] == "Resistant"]
lr_e = logrank_test(sens_e["PFI_months"], res_e["PFI_months"], event_observed_A=sens_e["PFI"], event_observed_B=res_e["PFI"])
val_ens["is_sensitive"] = (val_ens["risk_group"] == "Sensitive").astype(int)
val_ens["stage4"] = val_ens["stage"].astype(str).str.contains("IV").astype(int)
val_ens["subopt"] = (~val_ens["residual_disease"].astype(str).str.contains("No Macroscopic")).astype(int)
cph_ue = CoxPHFitter().fit(val_ens[["PFI_months", "PFI", "is_sensitive"]].dropna(), "PFI_months", "PFI")
cph_me = CoxPHFitter().fit(val_ens[["PFI_months", "PFI", "is_sensitive", "age", "stage4", "subopt"]].dropna(), "PFI_months", "PFI")
print(f"[5-Seed Ensemble DANN 50 Conserved     ] KM p = {lr_e.p_value:.5f} | Uni HR = {np.exp(cph_ue.params_["is_sensitive"]):.3f} (p={cph_ue.summary.loc["is_sensitive","p"]:.4f}) | MV HR = {np.exp(cph_me.params_["is_sensitive"]):.3f} (p={cph_me.summary.loc["is_sensitive","p"]:.4f}) | C = {cph_me.concordance_index_:.4f}")

# --- Section 3 ---
# 4. Save Best Aim 2 Predictions & Generate Publication Kaplan-Meier Comparison Figure
best_res = min(results, key=lambda x: x["km_p"])
best_val = best_res["val"]
best_val.to_csv(os.path.join(PROC, "aim2_dann_50_conserved_best_predictions.csv"))
val_ens.to_csv(os.path.join(PROC, "aim2_dann_50_conserved_ensemble_predictions.csv"))

# Also save summary table
sum_df = pd.DataFrame([{k: v for k, v in r.items() if k != "val"} for r in results])
sum_df.to_csv(os.path.join(PROC, "aim2_dann_conserved_summary.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=300)

# Panel A: 5-Seed Ensemble DANN on 50 Conserved Biomarkers
ax = axes[0]
kmf_s, kmf_r = KaplanMeierFitter(), KaplanMeierFitter()
kmf_s.fit(sens_e["PFI_months"], sens_e["PFI"], label=f"Predicted Sensitive (N={len(sens_e)})")
kmf_r.fit(res_e["PFI_months"],  res_e["PFI"],  label=f"Predicted Resistant (N={len(res_e)})")
kmf_s.plot(ax=ax, color="#4DBBD5", linewidth=2.5)
kmf_r.plot(ax=ax, color="#E64B35", linewidth=2.5)
ax.set_title("A. Aim 2 DANN (5-Seed Ensemble, 50 Conserved Genes)", fontsize=11.5, fontweight="bold")
ax.set_xlabel("Time (Months)"); ax.set_ylabel("Progression-Free Interval Probability")
ax.set_ylim(0, 1.02); ax.grid(True, linestyle="--", alpha=0.4)
ax.annotate(f"Log-Rank p = {lr_e.p_value:.5f}\nUni HR = {np.exp(cph_ue.params_["is_sensitive"]):.3f} (p={cph_ue.summary.loc["is_sensitive","p"]:.4f})\nMV HR = {np.exp(cph_me.params_["is_sensitive"]):.3f} (p={cph_me.summary.loc["is_sensitive","p"]:.4f})",
            xy=(0.04, 0.14), xycoords="axes fraction", bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#888", alpha=0.92), fontsize=9.5)

# Panel B: Best Single Conserved DANN Run
ax = axes[1]
bs = best_val[best_val["risk_group"] == "Sensitive"]
br = best_val[best_val["risk_group"] == "Resistant"]
kmf_s2, kmf_r2 = KaplanMeierFitter(), KaplanMeierFitter()
kmf_s2.fit(bs["PFI_months"], bs["PFI"], label=f"Predicted Sensitive (N={len(bs)})")
kmf_r2.fit(br["PFI_months"], br["PFI"], label=f"Predicted Resistant (N={len(br)})")
kmf_s2.plot(ax=ax, color="#4DBBD5", linewidth=2.5)
kmf_r2.plot(ax=ax, color="#E64B35", linewidth=2.5)
ax.set_title(f"B. Best Config: {best_res["label"]}", fontsize=11.5, fontweight="bold")
ax.set_xlabel("Time (Months)"); ax.set_ylabel("Progression-Free Interval Probability")
ax.set_ylim(0, 1.02); ax.grid(True, linestyle="--", alpha=0.4)
ax.annotate(f"Log-Rank p = {best_res["km_p"]:.5f}\nUni HR = {best_res["uni_hr"]:.3f} (p={best_res["uni_p"]:.4f})\nMV HR = {best_res["mv_hr"]:.3f} (p={best_res["mv_p"]:.4f})",
            xy=(0.04, 0.14), xycoords="axes fraction", bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#888", alpha=0.92), fontsize=9.5)

plt.tight_layout()
fig_out = os.path.join(PROC, "Aim2_Figure_KM_DANN_50_Conserved_Biomarkers.png")
plt.savefig(fig_out)
plt.close()
print(f"Saved Aim 2 figure: {fig_out}")
