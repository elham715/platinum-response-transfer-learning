"""Core mathematical utilities for Unsupervised Cross-Domain Co-Expression Conservation.

Strictly unsupervised: zero clinical survival outcomes are accessed during
harmonization or conservation scoring.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def within_domain_zscore(df: pd.DataFrame, eps: float = 1e-8) -> pd.DataFrame:
    """Standardize each gene independently within a domain (zero mean, unit SD)."""
    mean = df.mean(axis=0)
    std = df.std(axis=0, ddof=0).replace(0.0, np.nan)
    z = (df - mean) / (std + eps)
    return z.fillna(0.0)


def cross_domain_conservation(
    z_source: pd.DataFrame,
    z_target: pd.DataFrame,
) -> pd.Series:
    """Compute Unsupervised Cross-Domain Co-Expression Conservation for every shared gene.

    For each gene j, computes PearsonCorr(v_j^source, v_j^target), where v_j is row j
    of the G x G gene-gene correlation matrix excluding the self-diagonal (k != j).
    """
    shared = [g for g in z_source.columns if g in z_target.columns]
    if len(shared) < 3:
        raise ValueError("At least 3 shared genes are required to compute conservation.")

    c_src = np.corrcoef(z_source[shared].to_numpy(dtype=np.float64), rowvar=False)
    c_tgt = np.corrcoef(z_target[shared].to_numpy(dtype=np.float64), rowvar=False)

    n = len(shared)
    scores = np.empty(n, dtype=np.float64)
    mask = ~np.eye(n, dtype=bool)
    for j in range(n):
        v_s = c_src[j, mask[j]]
        v_t = c_tgt[j, mask[j]]
        if np.std(v_s) == 0.0 or np.std(v_t) == 0.0:
            scores[j] = 0.0
        else:
            scores[j] = float(np.corrcoef(v_s, v_t)[0, 1])

    return pd.Series(scores, index=shared, name="Conservation_Score")


def score_frozen_panel(
    expr_target: pd.DataFrame,
    weights: pd.Series,
) -> pd.Series:
    """Zero-retraining linear projection of frozen preclinical weights onto a target cohort.

    Standardizes matched genes strictly within the target cohort before multiplying
    by the frozen weight vector.
    """
    matched = [g for g in weights.index if g in expr_target.columns]
    if not matched:
        raise ValueError("No signature genes matched target expression matrix.")
    z_tgt = within_domain_zscore(expr_target[matched])
    w = weights.loc[matched].to_numpy(dtype=np.float64)
    pred = z_tgt.to_numpy(dtype=np.float64) @ w
    return pd.Series(pred, index=expr_target.index, name="Predicted_Resistance_Score")
