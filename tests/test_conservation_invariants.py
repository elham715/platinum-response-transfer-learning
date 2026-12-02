"""Mathematical & data-integrity unit tests for platinum-response-transfer-learning."""
import pathlib
import sys
import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from conservation import (
    within_domain_zscore,
    cross_domain_conservation,
    score_frozen_panel,
)


def test_zscore_zero_mean_unit_variance():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.normal(loc=15.0, scale=4.0, size=(100, 10)), columns=[f"G{i}" for i in range(10)])
    z = within_domain_zscore(df)
    assert np.allclose(z.mean(axis=0).to_numpy(), 0.0, atol=1e-6)
    assert np.allclose(z.std(axis=0, ddof=0).to_numpy(), 1.0, atol=1e-6)


def test_zscore_affine_platform_invariance():
    rng = np.random.default_rng(7)
    base = pd.DataFrame(rng.normal(size=(80, 6)), columns=[f"G{i}" for i in range(6)])
    shifted_scaled = base * 7.5 + 42.0
    assert np.allclose(within_domain_zscore(base), within_domain_zscore(shifted_scaled), atol=1e-5)


def test_conservation_identical_domains_equals_one():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(120, 3))
    loadings = rng.normal(size=(3, 12))
    x = pd.DataFrame(latent @ loadings + 0.1 * rng.normal(size=(120, 12)), columns=[f"G{i}" for i in range(12)])
    z = within_domain_zscore(x)
    cons = cross_domain_conservation(z, z)
    assert np.allclose(cons.to_numpy(), 1.0, atol=1e-10)


def test_conservation_symmetry():
    rng = np.random.default_rng(1)
    a = within_domain_zscore(pd.DataFrame(rng.normal(size=(60, 15)), columns=[f"G{i}" for i in range(15)]))
    b = within_domain_zscore(pd.DataFrame(rng.normal(size=(70, 15)), columns=[f"G{i}" for i in range(15)]))
    assert np.allclose(cross_domain_conservation(a, b), cross_domain_conservation(b, a), atol=1e-12)


def test_conservation_distinguishes_conserved_vs_scrambled_genes():
    rng = np.random.default_rng(123)
    # 20 genes with shared factor structure across both domains + 5 scrambled noise genes
    f_src = rng.normal(size=(200, 2))
    f_tgt = rng.normal(size=(200, 2))
    w = rng.normal(size=(2, 20))
    cols = [f"C{i}" for i in range(20)] + [f"N{i}" for i in range(5)]
    x_src = np.hstack([f_src @ w + 0.2 * rng.normal(size=(200, 20)), rng.normal(size=(200, 5))])
    x_tgt = np.hstack([f_tgt @ w + 0.2 * rng.normal(size=(200, 20)), rng.normal(size=(200, 5))])
    cons = cross_domain_conservation(
        within_domain_zscore(pd.DataFrame(x_src, columns=cols)),
        within_domain_zscore(pd.DataFrame(x_tgt, columns=cols)),
    )
    assert cons[[f"C{i}" for i in range(20)]].mean() > 0.90
    assert cons[[f"N{i}" for i in range(5)]].mean() < 0.35


def test_frozen_panel_scoring_sign_and_linearity():
    expr = pd.DataFrame({"G1": [1.0, 2.0, 3.0, 4.0], "G2": [4.0, 3.0, 2.0, 1.0]})
    weights = pd.Series({"G1": 1.0, "G2": -1.0})
    scores = score_frozen_panel(expr, weights)
    # Scores must increase monotonically from sample 0 to sample 3
    assert np.all(np.diff(scores.to_numpy()) > 0)


def test_frozen_50_gene_artifact_integrity():
    csv_path = REPO_ROOT / "results" / "gene_level_conserved_lasso_50_active_genes.csv"
    df = pd.read_csv(csv_path)
    assert len(df) == 50
    assert (df["Model_Coef"] < 0).sum() == 25
    assert (df["Model_Coef"] > 0).sum() == 25
    assert (df["Conservation_Score"] >= 0.55).all()
    assert not df.isna().any().any()


def test_external_geo_summary_artifact_integrity():
    csv_path = REPO_ROOT / "results" / "external_geo_validation_summary.csv"
    df = pd.read_csv(csv_path)
    gse26712 = df[df["Cohort"].str.contains("GSE26712")].iloc[0]
    assert gse26712["N"] == 185
    assert gse26712["KM_LogRank_p"] < 0.01
    assert gse26712["MV_p"] < 0.01
    assert gse26712["Uni_HR_Sens"] < 0.70
