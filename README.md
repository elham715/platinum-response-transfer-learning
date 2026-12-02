<div align="center">

# Cross-Domain Co-Expression Conservation for Platinum-Response Prediction in HGSOC

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-DANN%20Ablation-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Tests](https://img.shields.io/badge/Tests-8%2F8%20Passing-brightgreen?style=for-the-badge)](tests/test_conservation_invariants.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

*Zero-leakage unsupervised co-expression conservation isolates a frozen 50-gene platinum-response signature validated across TCGA-OV, external hospital cohorts (`GSE26712`), CTRPv2 Carboplatin, and single-cell HGSOC malignant epithelial cells (`GSE146026`).*

</div>

---

## 1. Scientific Problem & Core Method

Preclinical pharmacogenomic models trained on 2D cancer cell lines (CCLE/GDSC2) routinely collapse when transferred at the gene level to human High-Grade Serous Ovarian Carcinoma (HGSOC) tumors (TCGA-OV, $p = 0.34\text{–}0.98$) because 2D plastic culture artifacts and 40–60% bulk tumor stroma destroy gene-gene regulatory wiring.

Without accessing any clinical survival labels, we compute **Unsupervised Cross-Domain Co-Expression Conservation** across 1,002 multi-database DNA Damage Response (DDR) genes (10 Reactome + 9 KEGG + 4 Hallmark pathways):

$$\text{Conservation}(j) = \text{PearsonCorr}\!\left(v_j^{\text{CCLE}},\; v_j^{\text{TCGA}}\right)$$

where $v_j \in \mathbb{R}^{1001}$ is row $j$ of the within-domain standardized gene-gene correlation matrix excluding the self-diagonal ($k \ne j$).

* **Blind Biological Cutoff ($r \ge 0.55$, Top Tertile = 340 genes):** Selected strictly blind to patient survival via enrichment of 54 canonical ovarian/platinum DDR genes (**$\text{OR} = 3.02$, Fisher $p = 7.89 \times 10^{-5}$**) while purging **92% of stromal/ECM confounders**.
* **Frozen Preclinical Lasso ($\alpha = 1.0$):** 10-fold CV Lasso trained strictly on CCLE Cisplatin AUC ($N = 522$) isolates **50 active biomarkers** (25 Pro-Sensitivity, 25 Pro-Resistance). Weights are locked permanently — **zero retraining** on any patient cohort.

---

## 2. Five-Way Independent Validation Scorecard

| Validation Layer | Cohort / Dataset | Sample Size | Key Metric | Result |
|---|---|---:|---|---|
| **Aim 1 (Bulk Clinical)** | **TCGA-OV** (RNA-seq) | $N = 419$ | PFI & OS Log-Rank | **PFI $p = 0.03698$** ($\text{HR} = 0.786$); **OS $p = 0.03403$** |
| **External Hospital #1** | **`GSE26712`** (Affymetrix U133A, 0 retraining) | $N = 185$ | OS Log-Rank & MV Cox | **$p = 0.00623$**; Cont $p = 0.0087$; **MV $\text{HR} = 0.628$ ($p = 0.0093$)** *(adj. Debulking)* |
| **External Hospital #2** | **`GSE32062`** (Agilent 2-Color Cy3/Cy5) | $N = 260$ | PFS & OS Log-Rank | $p = 0.631$ (PFS), $p = 0.815$ (OS) *(2-color ratio platform boundary)* |
| **Cross-Drug Specificity** | **CTRPv2 Carboplatin** (Zero-shot) | $N = 458$ | Spearman Rank $r$ | **$r = 0.3055$ ($p = 2.38 \times 10^{-11}$)** |
| **Aim 4 (Single-Cell)** | **`GSE146026`** (HGSOC Ascites 10x) | $9{,}609$ cells | Malignant Epithelial | Lineage **$p = 4.68 \times 10^{-198}$**; **Cohen's $d = +0.841$ ($p = 3.65 \times 10^{-17}$)** |
| **Aim 2 (Negative Ablation)** | **PyTorch DANN** (50 & 340 conserved genes) | $N = 419$ | PFI Log-Rank | $p = 0.410$ (5-seed $p = 0.422$) *(label-shift over-alignment)* |
| **Aim 3 (Tri-Omics)** | **TCGA-OV** (RNA + 27K Meth + RPPA) | $N = 293$ | OOF Cox & Log-Rank | RNA **$p = 0.0504$**; Meth $\text{HR} = 0.829$; RPPA $p = 0.835$ |

---

## 3. Key Visualizations

### Aim 1 (TCGA-OV) & External Hospital Replication (`GSE26712` vs. `GSE32062`)
<p align="center">
  <img src="figures/Aim1_Figure_KM_GeneLevel_Conserved_Lasso_50Genes.png" width="48%" />
  <img src="figures/External_Figure_KM_GSE26712_and_GSE32062_50Genes.png" width="48%" />
</p>

### Aim 4 Single-Cell Tumor-Intrinsic Proof (`GSE146026`, 9,609 HGSOC Ascites Cells)
<p align="center">
  <img src="figures/Aim4_Figure_SingleCell_50_Conserved_Biomarkers.png" width="96%" />
</p>

---

## 4. Repository Structure

```text
platinum-response-transfer-learning/
├── src/
│   ├── conservation.py                  # Core zero-leakage z-score, conservation & frozen projection library
│   ├── 01_conservation_and_lasso.py     # Aim 1: Unsupervised conservation (r >= 0.55) + 10-fold CV Lasso/EN
│   ├── 02_aim2_dann_ablation.py         # Aim 2: PyTorch DANN (GRL) ablation on 50 & 340 conserved genes
│   ├── 03_aim3_triomics_integration.py  # Aim 3: TCGA-OV Tri-Omics (RNA + 27K Methylation + RPPA, N=293)
│   ├── 04_aim4_singlecell_validation.py # Aim 4: GSE146026 single-cell malignant epithelial validation
│   └── 05_external_geo_validation.py    # External zero-retraining validation on GSE26712 & GSE32062
├── results/
│   ├── gene_level_conserved_lasso_50_active_genes.csv      # Frozen 50-gene weights & conservation scores
│   ├── gene_level_conserved_elasticnet_51_active_genes.csv # Elastic Net (alpha=0.5) companion panel
│   └── external_geo_validation_summary.csv                 # Complete GSE26712 & GSE32062 survival metrics
├── figures/                             # 5 high-resolution validation figures
├── tests/
│   └── test_conservation_invariants.py  # 8 mathematical & artifact integrity unit tests
├── requirements.txt
└── LICENSE
```

---

## 5. Quickstart & Verification

```bash
pip install -r requirements.txt
pytest -v
```

All 8 mathematical invariants (affine platform z-score invariance, identical-domain conservation $= 1.0$, symmetry, conserved vs. scrambled factor separation, linear scoring monotonicity, and frozen 50-gene / external GEO artifact integrity) pass on CPU in under 1 second.
