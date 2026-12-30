"""Analytic identities used by the allocation algorithms."""

from __future__ import annotations

import itertools
import math

import numpy as np

from robust_audit.allocation import greedy_max_allocation
from robust_audit.finite import finite_S
from robust_audit.laws import all_strata, signed_gaps
from robust_audit.robust import robust_allocation
from robust_audit.variance import oracle_phi


def test_prevalence_factor():
    p = 0.05
    ratio = (1.0 / (p * (1 - p))) / 4.0
    assert abs(ratio - 5.2631578947) < 1e-9


def test_joint_laws():
    for law, rule in [("main", "additive"), ("main", "or"), ("xor", "xor")]:
        for r in all_strata(law, rule):
            cells = r["cells"]
            assert np.all(cells >= -1e-12)
            assert abs(cells.sum() - 1) < 1e-12
            assert abs((cells[2] + cells[3]) - r["p"]) < 1e-12
            assert abs((cells[1] + cells[3]) - r["q"]) < 1e-12


def test_or_tpr_gap():
    gaps = signed_gaps("main", "or")
    assert abs(100 * gaps[1] + 21.2508) < 5e-3


def test_greedy_matches_enumeration():
    rng = np.random.default_rng(2)
    strata = []
    phis = []
    for y in (0, 1):
        for _ in range(2):
            d = 2
            A = rng.normal(size=(d, d))
            G = A @ A.T + 0.2 * np.eye(d)
            D = np.diag(rng.uniform(0.2, 0.8, size=d))
            q = rng.normal(size=d) * 0.3
            v = float(q @ np.linalg.solve(G, q) + 0.4)
            w = rng.uniform(0.2, 0.8)
            strata.append(dict(y=y, G=G, D=D, q=q, v=v, w=w, s=w))

            def phi(st, n):
                return (st["v"] - st["q"] @ np.linalg.solve(st["G"] + n * st["D"], st["q"])) / n

            phis.append(phi)

    def class_var(ns):
        A = {0: 0.0, 1: 0.0}
        for i, (st, n) in enumerate(zip(strata, ns)):
            A[st["y"]] += (st["w"] ** 2) * phis[i](st, n)
        return max(A.values())

    B = 10
    best = None
    for ns in itertools.product(range(1, B - 3), repeat=4):
        if sum(ns) != B:
            continue
        val = class_var(ns)
        if best is None or val < best - 1e-15:
            best = val

    def cost(i, n):
        return (strata[i]["w"] ** 2) * phis[i](strata[i], n)

    ns = greedy_max_allocation(strata, B, [1] * 4, [B] * 4, cost)
    assert abs(class_var(ns) - best) < 1e-10


def test_finite_population_formula():
    rng = np.random.default_rng(4)
    N = 9
    X = rng.integers(0, 2, size=N).astype(float)
    Z = rng.integers(0, 2, size=N).astype(float)
    H = (X + Z) / 2
    U = X.copy()
    V = Z.copy()
    R = H - U - V
    n, mX, mZ = 3, 2, 2
    idx = np.arange(N)
    vals = []
    for P in itertools.combinations(idx, n):
        rem1 = [i for i in idx if i not in P]
        for SX in itertools.combinations(rem1, mX):
            rem2 = [i for i in rem1 if i not in SX]
            for SZ in itertools.combinations(rem2, mZ):
                est = R[list(P)].mean() + U[list(SX)].mean() + V[list(SZ)].mean()
                vals.append(est)
    emp = float(np.var(vals, ddof=0))
    paper = finite_S(R) / n + finite_S(U) / mX + finite_S(V) / mZ - finite_S(H) / N
    assert abs(emp - paper) < 1e-12


def test_oracle_allocation_rounding():
    from experiments.synthetic import oracle_allocation_report

    rep = oracle_allocation_report()
    assert abs(rep["additive"]["equal"] - 2.26) < 0.02
    assert abs(rep["additive"]["proportional"] - 2.00) < 0.02
    assert abs(rep["additive"]["optimal"] - 1.80) < 0.02
    assert abs(rep["or"]["equal"] - 4.55) < 0.02
    assert abs(rep["or"]["proportional"] - 3.95) < 0.02
    assert abs(rep["or"]["optimal"] - 3.64) < 0.02
    assert abs(rep["xor"]["equal"] - 7.83) < 0.02
    assert abs(rep["xor"]["proportional"] - 6.24) < 0.02
    assert abs(rep["xor"]["optimal"] - 6.20) < 0.02


def test_robust_retains_baseline_at_unit_radius():
    strata = [dict(y=0), dict(y=0), dict(y=1), dict(y=1)]
    n0 = [4, 4, 4, 4]
    ay = {0: 1.0, 1: 1.2}
    t = [0.2, 0.3, 0.25, 0.15]
    ns, excess = robust_allocation(strata, n0, [1] * 4, [8] * 4, ay, t, rho=1.0)
    assert ns == n0
    assert excess == 0.0


def test_oracle_phi_positive():
    rows = all_strata("main", "or")
    val = oracle_phi(rows[0]["cells"], "or", 40, 720, 80, "both")
    assert val > 0
    assert math.isfinite(val)
