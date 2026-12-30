"""Incomplete-data estimators used by the audit and by literature baselines."""

from __future__ import annotations

import numpy as np

from .laws import CELLS_XZ, h_from_xz, rule_values


def paired_rate(x, z, rule: str) -> float:
    return float(h_from_xz(rule, x, z).mean())


def product_rate(x_all, z_all, rule: str) -> float:
    """Independence baseline: evaluate the rule under the product of marginals."""
    px = float(np.mean(x_all))
    pz = float(np.mean(z_all))
    cells = np.array([(1 - px) * (1 - pz), (1 - px) * pz, px * (1 - pz), px * pz])
    return float(cells @ rule_values(rule))


def smoothed_probs(x, z, pseudo: float = 0.5) -> np.ndarray:
    idx = (2 * np.asarray(x) + np.asarray(z)).astype(np.int64)
    counts = np.bincount(idx, minlength=4).astype(float) + pseudo
    return counts / counts.sum()


def moments_from_probs(probs, rule: str, controls):
    h = rule_values(rule)
    mean_h = float(probs @ h)
    v = float(probs @ (h - mean_h) ** 2)
    cols = []
    if "x" in controls:
        cols.append(CELLS_XZ[:, 0])
    if "z" in controls:
        cols.append(CELLS_XZ[:, 1])
    F = np.vstack(cols)
    mean_f = F @ probs
    Fc = F - mean_f[:, None]
    hc = h - mean_h
    G = (Fc * probs) @ Fc.T
    q = (Fc * probs) @ hc
    variances = np.array([float(probs @ (F[i] - mean_f[i]) ** 2) for i in range(F.shape[0])])
    return G, q, variances, v


def fit_control_coefficients(probs, rule: str, controls, n: int, m_list):
    """Solve (G + n D) b = q for the linear incomplete-data correction."""
    G, q, variances, _ = moments_from_probs(probs, rule, controls)
    d = len(m_list)
    b = np.zeros(d)
    keep = [i for i in range(d) if variances[i] > 1e-14 and m_list[i] > 0]
    if not keep:
        return b
    D = np.diag([variances[i] / m_list[i] for i in keep])
    Gk = G[np.ix_(keep, keep)]
    qk = q[keep]
    try:
        bk = np.linalg.solve(Gk + n * D, qk)
    except np.linalg.LinAlgError:
        bk = np.linalg.pinv(Gk + n * D) @ qk
    for j, i in enumerate(keep):
        b[i] = bk[j]
    return b


def control_variate_rate(xp, zp, rule, b, controls, x_u, z_u) -> float:
    """Paired mean plus a control-variate correction from incomplete records."""
    rate = paired_rate(xp, zp, rule)
    k = 0
    if "x" in controls:
        rate += b[k] * (float(np.mean(x_u)) - float(np.mean(xp)))
        k += 1
    if "z" in controls:
        rate += b[k] * (float(np.mean(z_u)) - float(np.mean(zp)))
    return rate


def cam_two_control(xp, zp, x_u, z_u, rule: str, n_fit: int | None = None):
    """Cannings-Fan style two-control correction, cross-fitted as in Section 6.1."""
    xp = np.asarray(xp, dtype=float)
    zp = np.asarray(zp, dtype=float)
    n = len(xp)
    half = n // 2
    n_coef = n if n_fit is None else n_fit
    controls = ("x", "z")
    m_list = [len(x_u), len(z_u)]

    def one_fold(fit_slice, eval_slice):
        probs = smoothed_probs(xp[fit_slice], zp[fit_slice])
        b = fit_control_coefficients(probs, rule, controls, n_coef, m_list)
        return control_variate_rate(
            xp[eval_slice], zp[eval_slice], rule, b, controls, x_u, z_u
        )

    first = one_fold(slice(0, half), slice(half, n))
    second = one_fold(slice(half, n), slice(0, half))
    return 0.5 * (first + second)


def single_control(xp, zp, aux, rule: str, which: str, n_fit: int | None = None):
    xp = np.asarray(xp, dtype=float)
    zp = np.asarray(zp, dtype=float)
    n = len(xp)
    half = n // 2
    n_coef = n if n_fit is None else n_fit
    controls = (which,)
    m_list = [len(aux)]

    def one_fold(fit_slice, eval_slice):
        probs = smoothed_probs(xp[fit_slice], zp[fit_slice])
        b = fit_control_coefficients(probs, rule, controls, n_coef, m_list)
        x_eval = xp[eval_slice]
        z_eval = zp[eval_slice]
        if which == "x":
            return control_variate_rate(x_eval, z_eval, rule, b, controls, aux, aux)
        return control_variate_rate(x_eval, z_eval, rule, b, controls, aux, aux)

    # control_variate_rate expects the matching incomplete sample; pass dummy for the unused side
    def fold(fit_slice, eval_slice):
        probs = smoothed_probs(xp[fit_slice], zp[fit_slice])
        b = fit_control_coefficients(probs, rule, controls, n_coef, m_list)
        rate = paired_rate(xp[eval_slice], zp[eval_slice], rule)
        if which == "x":
            rate += b[0] * (float(np.mean(aux)) - float(np.mean(xp[eval_slice])))
        else:
            rate += b[0] * (float(np.mean(aux)) - float(np.mean(zp[eval_slice])))
        return rate

    return 0.5 * (fold(slice(0, half), slice(half, n)) + fold(slice(half, n), slice(0, half)))


def ppi_control(xp, zp, x_u, z_u, rule: str, which: str = "x"):
    """PPI++ baseline using one incomplete modality as the auxiliary prediction."""
    from .ppi import ppi_single

    aux = x_u if which == "x" else z_u
    return ppi_single(xp, zp, aux, rule, which)


def em_cell_rate(xp, zp, x_u, z_u, rule: str, init_probs, max_iter=250, tol=1e-9):
    """EM on the four cell probabilities using paired and single-modality counts."""
    p = np.clip(np.asarray(init_probs, dtype=float).copy(), 1e-15, 1.0)
    p /= p.sum()
    pair_counts = np.bincount((2 * np.asarray(xp) + np.asarray(zp)).astype(np.int64), minlength=4).astype(float)
    x_u = np.asarray(x_u)
    z_u = np.asarray(z_u)
    x_counts = np.array([np.sum(x_u == 0), np.sum(x_u == 1)], dtype=float)
    z_counts = np.array([np.sum(z_u == 0), np.sum(z_u == 1)], dtype=float)
    for _ in range(max_iter):
        exp_counts = pair_counts.copy()
        for xval in (0, 1):
            i0 = 2 * xval
            mass = p[i0] + p[i0 + 1]
            exp_counts[i0] += x_counts[xval] * p[i0] / mass
            exp_counts[i0 + 1] += x_counts[xval] * p[i0 + 1] / mass
        for zval in (0, 1):
            i0 = zval
            i1 = 2 + zval
            mass = p[i0] + p[i1]
            exp_counts[i0] += z_counts[zval] * p[i0] / mass
            exp_counts[i1] += z_counts[zval] * p[i1] / mass
        p_new = exp_counts / exp_counts.sum()
        if np.max(np.abs(p_new - p)) < tol:
            p = p_new
            break
        p = p_new
    return float(p @ rule_values(rule))


def oracle_coefficients(cells, rule: str, n: int, mX: int, mZ: int):
    return fit_control_coefficients(cells, rule, ("x", "z"), n, [mX, mZ])
