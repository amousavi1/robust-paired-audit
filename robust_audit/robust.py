"""Theorem 3 robust allocation under interval uncertainty."""

from __future__ import annotations

import numpy as np


def _greedy_box(strata, n0, floors, caps, a_lo, a_hi, t_lo, t_hi, retain_tol=1e-12):
    s_off = {
        0: max(a_lo[1] - a_hi[0], 0.0),
        1: max(a_lo[0] - a_hi[1], 0.0),
    }

    def g_cost(i, n):
        base = n0[i]
        if n <= base:
            return t_hi[i] * (1.0 / n - 1.0 / base)
        return t_lo[i] * (1.0 / n - 1.0 / base)

    by = {0: [], 1: []}
    for i, st in enumerate(strata):
        by[st["y"]].append(i)

    def path(indices, max_b):
        n = {i: floors[i] for i in indices}
        stored = {}
        start = sum(floors[i] for i in indices)
        if start > max_b:
            return {}
        stored[start] = (sum(g_cost(i, n[i]) for i in indices), dict(n))
        for bdg in range(start + 1, max_b + 1):
            best_i = None
            best_gain = -1e300
            for i in indices:
                if n[i] >= caps[i]:
                    continue
                gain = g_cost(i, n[i]) - g_cost(i, n[i] + 1)
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
            if best_i is None:
                break
            n[best_i] += 1
            stored[bdg] = (sum(g_cost(i, n[i]) for i in indices), dict(n))
        return stored

    budget = int(sum(n0))
    min0 = sum(floors[i] for i in by[0])
    min1 = sum(floors[i] for i in by[1])
    p0 = path(by[0], budget - min1)
    p1 = path(by[1], budget - min0)
    best = None
    best_n = list(n0)
    for b0, (g0, nn0) in p0.items():
        b1 = budget - b0
        if b1 not in p1:
            continue
        g1, nn1 = p1[b1]
        val = max(g0 - s_off[0], g1 - s_off[1])
        ns = [0] * len(strata)
        merged = {}
        merged.update(nn0)
        merged.update(nn1)
        for i, v in merged.items():
            ns[i] = v
        tie_base = ns == list(n0)
        if best is None or val < best - 1e-15 or (abs(val - best) <= 1e-15 and tie_base):
            best = val
            best_n = ns
    if best is None or best >= -retain_tol:
        return list(n0), 0.0
    return best_n, float(best)


def robust_allocation(strata, n0, floors, caps, ay_hat, t_hat, rho, retain_tol=1e-12):
    """Minimize worst-case excess variance over a relative uncertainty box."""
    a_lo = {y: (1.0 - rho) * ay_hat[y] for y in (0, 1)}
    a_hi = {y: (1.0 + rho) * ay_hat[y] for y in (0, 1)}
    t_lo = [(1.0 - rho) * t for t in t_hat]
    t_hi = [(1.0 + rho) * t for t in t_hat]
    return _greedy_box(strata, n0, floors, caps, a_lo, a_hi, t_lo, t_hi, retain_tol)


def robust_allocation_box(strata, n0, floors, caps, a_lo, a_hi, t_lo, t_hi, retain_tol=1e-12):
    """Theorem 3 solver for a general interval box."""
    return _greedy_box(strata, n0, floors, caps, a_lo, a_hi, t_lo, t_hi, retain_tol)


def protected_floors(n0, caps, kappa=1.25):
    """Proposition 2 floors that keep each stratum within factor kappa."""
    floors = []
    for base, cap in zip(n0, caps):
        denom = kappa / base - (kappa - 1.0) / cap
        if denom <= 0:
            floor = cap
        else:
            floor = int(np.ceil(1.0 / denom - 1e-12))
        floors.append(min(cap, max(1, floor)))
    return floors
