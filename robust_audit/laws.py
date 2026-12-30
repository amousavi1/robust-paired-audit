"""Synthetic three-client laws from Section 6.1."""

from __future__ import annotations

import itertools

import numpy as np

WEIGHTS = {
    (0, 0): np.array([0.6, 0.3, 0.1]),
    (1, 0): np.array([0.1, 0.2, 0.7]),
    (0, 1): np.array([0.75, 0.15, 0.10]),
    (1, 1): np.array([0.2, 0.6, 0.2]),
}
M_BY_K = {0: (720, 80), 1: (400, 400), 2: (80, 720)}
CELLS_XZ = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])


def rule_values(rule: str) -> np.ndarray:
    if rule == "additive":
        return np.array([0.0, 0.5, 0.5, 1.0])
    if rule == "or":
        return np.array([0.0, 1.0, 1.0, 1.0])
    if rule == "xor":
        return np.array([0.0, 1.0, 1.0, 0.0])
    raise ValueError(rule)


def h_from_xz(rule: str, x, z):
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    if rule == "additive":
        return 0.5 * (x + z)
    if rule == "or":
        return np.maximum(x, z)
    if rule == "xor":
        return np.abs(x - z)
    raise ValueError(rule)


def joint_from_pq_c(p, q, c):
    p11 = p * q + c
    cells = np.array([1 - p - q + p11, q - p11, p - p11, p11], dtype=float)
    return cells


def stratum_params(k, a, y, law: str):
    if law == "xor":
        p = q = 0.5
        c = (1 - 2 * a) * (0.04 + 0.03 * k) * (2 * y - 1)
        return p, q, c
    p = 0.17 + 0.16 * k + 0.22 * y + 0.05 * a
    q = 0.51 - 0.15 * k + 0.18 * y - 0.05 * a
    if a == 0:
        c = 0.65 * min(p * (1 - q), q * (1 - p))
    else:
        c = -0.65 * min(p * q, (1 - p) * (1 - q))
    return p, q, c


def all_strata(law: str, rule: str):
    rows = []
    h = rule_values(rule)
    for y, a, k in itertools.product([0, 1], [0, 1], [0, 1, 2]):
        p, q, c = stratum_params(k, a, y, law)
        cells = joint_from_pq_c(p, q, c)
        w = float(WEIGHTS[(a, y)][k])
        rows.append(
            dict(
                k=k,
                a=a,
                y=y,
                p=p,
                q=q,
                c=c,
                cells=cells,
                r=float(cells @ h),
                w=w,
                s=((-1) ** a) * w,
                h=h,
                mX=M_BY_K[k][0],
                mZ=M_BY_K[k][1],
            )
        )
    return sorted(rows, key=lambda r: (r["y"], r["a"], r["k"]))


def signed_gaps(law: str, rule: str):
    rows = all_strata(law, rule)
    return {y: sum(r["s"] * r["r"] for r in rows if r["y"] == y) for y in (0, 1)}
