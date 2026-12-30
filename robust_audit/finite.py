"""Finite-cohort variances for random partitions."""

from __future__ import annotations

import numpy as np

SIGMA0 = (1.0 / 12.0) * np.array(
    [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 3.0]], dtype=float
)


def finite_S(a, b=None) -> float:
    a = np.asarray(a, dtype=float)
    if b is None:
        b = a
    else:
        b = np.asarray(b, dtype=float)
    n = len(a)
    if n < 2:
        return 0.0
    return float(np.sum((a - a.mean()) * (b - b.mean())) / (n - 1))


def paired_partition_variance(H, n: int) -> float:
    H = np.asarray(H, dtype=float)
    return (1.0 / n - 1.0 / len(H)) * finite_S(H)


def control_partition_variance(H, f, g, b, n: int, mX: int, mZ: int) -> float:
    H = np.asarray(H, dtype=float)
    U = np.asarray(b[0] * np.asarray(f, dtype=float))
    V = np.asarray(b[1] * np.asarray(g, dtype=float))
    R = H - U - V
    N = len(H)
    return finite_S(R) / n + finite_S(U) / mX + finite_S(V) / mZ - finite_S(H) / N


def sample_cov(M) -> np.ndarray:
    return np.cov(np.asarray(M, dtype=float), rowvar=False, ddof=1)


def fit_b_from_cov(Sigma, n: int, mX: int, mZ: int, ridge: float = 0.0) -> np.ndarray:
    G = np.asarray(Sigma[:2, :2], dtype=float).copy()
    if ridge:
        G = G + ridge * np.eye(2)
    q = np.asarray(Sigma[:2, 2], dtype=float).copy()
    D = np.diag(
        [
            max(float(Sigma[0, 0]), 1e-12) / mX,
            max(float(Sigma[1, 1]), 1e-12) / mZ,
        ]
    )
    try:
        return np.linalg.solve(G + n * D, q)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(G + n * D) @ q


def planning_variance(Sigma, b, n: int, mX: int, mZ: int, N: int, ridge: float = 0.0) -> float:
    G0 = np.asarray(Sigma[:2, :2], dtype=float)
    q = np.asarray(Sigma[:2, 2], dtype=float)
    v = float(Sigma[2, 2])
    b = np.asarray(b, dtype=float)
    resid = float(v - 2.0 * b @ q + b @ G0 @ b)
    Uvar = float(b[0] ** 2 * Sigma[0, 0])
    Vvar = float(b[1] ** 2 * Sigma[1, 1])
    plan = resid / n + Uvar / mX + Vvar / mZ - v / N
    if ridge:
        plan += ridge * float(b @ b) / n
    return max(plan, 0.0)


def class_gap_variances(strata, ns, coeffs, paired=False):
    out = {0: 0.0, 1: 0.0}
    for st, n, b in zip(strata, ns, coeffs):
        if paired:
            var = paired_partition_variance(st["H"], n)
        else:
            var = control_partition_variance(st["H"], st["f"], st["g"], b, n, st["mX"], st["mZ"])
        out[st["y"]] += (st["s"] ** 2) * var
    return out


def max_sd_points(vars_) -> float:
    return 100.0 * float(np.sqrt(max(vars_.values())))
