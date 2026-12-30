"""Oracle and plug-in variances for the linear incomplete-data correction."""

from __future__ import annotations

import numpy as np

from .estimators import fit_control_coefficients, moments_from_probs
from .laws import CELLS_XZ, rule_values


def oracle_phi(cells, rule: str, n: int, mX: int, mZ: int, controls="both") -> float:
    """Minimum variance phi(n) from equation (4)."""
    h = rule_values(rule)
    cells = np.asarray(cells, dtype=float)
    mean_h = float(cells @ h)
    v = float(cells @ (h - mean_h) ** 2)
    if controls == "none" or n <= 0:
        return v / n
    names = []
    m_list = []
    if controls in ("x", "both"):
        names.append("x")
        m_list.append(mX)
    if controls in ("z", "both"):
        names.append("z")
        m_list.append(mZ)
    G, q, variances, v = moments_from_probs(cells, rule, tuple(names))
    keep = [i for i in range(len(m_list)) if variances[i] > 1e-14 and m_list[i] > 0]
    if not keep:
        return v / n
    D = np.diag([variances[i] / m_list[i] for i in keep])
    Gk = G[np.ix_(keep, keep)]
    qk = q[keep]
    try:
        sol = np.linalg.solve(Gk + n * D, qk)
    except np.linalg.LinAlgError:
        sol = np.linalg.pinv(Gk + n * D) @ qk
    return float((v - qk @ sol) / n)


def frozen_variance(cells, rule: str, b, n: int, mX: int, mZ: int) -> float:
    """Conditional variance of a frozen two-control coefficient."""
    G, q, variances, v = moments_from_probs(cells, rule, ("x", "z"))
    b = np.asarray(b, dtype=float)
    resid = v - 2.0 * float(b @ q) + float(b @ G @ b)
    return resid / n + (b[0] ** 2) * variances[0] / mX + (b[1] ** 2) * variances[1] / mZ


def oracle_coefficients(cells, rule: str, n: int, mX: int, mZ: int):
    return fit_control_coefficients(cells, rule, ("x", "z"), n, [mX, mZ])


def paired_variance(cells, rule: str, n: int) -> float:
    h = rule_values(rule)
    mean_h = float(np.asarray(cells) @ h)
    v = float(np.asarray(cells) @ (h - mean_h) ** 2)
    return v / n


def class_max_sd(strata, ns, phi_fn) -> tuple[float, dict]:
    vars_ = {0: 0.0, 1: 0.0}
    for st, n in zip(strata, ns):
        vars_[st["y"]] += (st["s"] ** 2) * phi_fn(st, n)
    metric = 100.0 * float(np.sqrt(max(vars_.values())))
    return metric, vars_
