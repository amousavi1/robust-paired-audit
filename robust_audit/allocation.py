"""Integer allocation rules: equal, weight-only, Neyman, and greedy maximin."""

from __future__ import annotations

import numpy as np


def equal_allocation(n_strata: int, budget: int, floor: int = 1):
    if budget < floor * n_strata:
        raise ValueError("budget is smaller than the floor")
    base = budget // n_strata
    ns = [base] * n_strata
    for i in range(budget - base * n_strata):
        ns[i] += 1
    return ns


def _largest_remainder(weights, budget, floor=1):
    w = np.asarray(weights, dtype=float)
    raw = w / w.sum() * budget
    ns = np.maximum(floor, np.floor(raw).astype(int))
    if ns.sum() > budget:
        ns = np.full(len(w), floor, dtype=int)
    remain = int(budget - ns.sum())
    order = np.argsort(-(raw - np.floor(raw)))
    k = 0
    while remain > 0:
        ns[order[k % len(ns)]] += 1
        remain -= 1
        k += 1
    while remain < 0:
        j = int(np.argmax(ns))
        if ns[j] > floor:
            ns[j] -= 1
            remain += 1
        else:
            break
    return ns.tolist()


def weight_allocation(weights, budget, floor=1):
    """Allocate pairs in proportion to known stratum weights."""
    return _largest_remainder(weights, budget, floor=floor)


def neyman_allocation(weights, sigmas, budget, floor=1):
    """Neyman allocation for a signed gap: n_c proportional to |s_c| sigma_c.

    This is the allocation studied for group-metric differences by Singh et al.
    """
    score = np.abs(np.asarray(weights, dtype=float)) * np.asarray(sigmas, dtype=float)
    if np.all(score <= 0):
        score = np.ones_like(score)
    return _largest_remainder(score, budget, floor=floor)


def greedy_max_allocation(strata, budget, floors, caps, cost):
    """Theorem 2: classwise greedy paths, then the best budget split.

    cost(i, n) is the contribution of stratum i to its class variance at count n.
    """
    by = {0: [], 1: []}
    for i, st in enumerate(strata):
        by[st["y"]].append(i)

    def path(indices, max_b):
        n = {i: floors[i] for i in indices}
        stored = {}
        start = sum(floors[i] for i in indices)
        if start > max_b:
            return {}
        stored[start] = (sum(cost(i, n[i]) for i in indices), dict(n))
        for bdg in range(start + 1, max_b + 1):
            best_i = None
            best_gain = -1e300
            for i in indices:
                if n[i] >= caps[i]:
                    continue
                gain = cost(i, n[i]) - cost(i, n[i] + 1)
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
            if best_i is None:
                break
            n[best_i] += 1
            stored[bdg] = (sum(cost(i, n[i]) for i in indices), dict(n))
        return stored

    min0 = sum(floors[i] for i in by[0])
    min1 = sum(floors[i] for i in by[1])
    p0 = path(by[0], budget - min1)
    p1 = path(by[1], budget - min0)
    best = None
    best_n = None
    for b0, (a0, n0) in p0.items():
        b1 = budget - b0
        if b1 not in p1:
            continue
        a1, n1 = p1[b1]
        val = max(a0, a1)
        if best is None or val < best - 1e-18:
            ns = [0] * len(strata)
            merged = {}
            merged.update(n0)
            merged.update(n1)
            for i, v in merged.items():
                ns[i] = v
            best = val
            best_n = ns
    return best_n
