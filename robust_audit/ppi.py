"""Prediction-powered and PPI++ baselines adapted to one-modality records."""

from __future__ import annotations

import numpy as np

from .laws import h_from_xz


def _tune_lambda(h, f) -> float:
    h = np.asarray(h, dtype=float)
    f = np.asarray(f, dtype=float)
    vf = float(np.var(f, ddof=1)) if len(f) > 1 else 0.0
    if vf <= 1e-14:
        return 0.0
    return float(np.cov(h, f, ddof=1)[0, 1] / vf)


def ppi_single(xp, zp, aux, rule: str, which: str, lam: float | None = None) -> float:
    """PPI++ using one incomplete modality as the auxiliary prediction.

    The paired sample supplies H and the modality score. The incomplete sample
    supplies the same modality score. The coefficient is tuned on the pairs
    unless a fixed lambda is given.
    """
    hp = h_from_xz(rule, xp, zp)
    fp = np.asarray(xp if which == "x" else zp, dtype=float)
    if lam is None:
        lam = _tune_lambda(hp, fp)
    paired = float(np.mean(hp - lam * fp))
    unlabeled = float(np.mean(np.concatenate([fp, np.asarray(aux, dtype=float)])))
    return paired + lam * unlabeled


def ppi_two_score(H, f, g, f_xonly, g_zonly, lam=None) -> float:
    """PPI++ on a finite cohort using the class-specific scores f and g.

    Paired records observe H, f and g. X-only records observe f. Z-only records
    observe g. The two coefficients are tuned jointly on the paired sample.
    """
    H = np.asarray(H, dtype=float)
    F = np.column_stack([np.asarray(f, dtype=float), np.asarray(g, dtype=float)])
    if lam is None:
        cov = np.cov(np.column_stack([F, H]), rowvar=False, ddof=1)
        G = cov[:2, :2]
        q = cov[:2, 2]
        try:
            lam = np.linalg.solve(G + 1e-10 * np.eye(2), q)
        except np.linalg.LinAlgError:
            lam = np.linalg.pinv(G) @ q
    lam = np.asarray(lam, dtype=float)
    paired = float(np.mean(H - F @ lam))
    mean_f = float(np.mean(np.concatenate([np.asarray(f, dtype=float), np.asarray(f_xonly, dtype=float)])))
    mean_g = float(np.mean(np.concatenate([np.asarray(g, dtype=float), np.asarray(g_zonly, dtype=float)])))
    return paired + lam[0] * mean_f + lam[1] * mean_g
