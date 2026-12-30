"""Patient-level diabetes benchmark from Section 6.5."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .allocation import greedy_max_allocation
from .finite import (
    SIGMA0,
    class_gap_variances,
    finite_S,
    fit_b_from_cov,
    max_sd_points,
    sample_cov,
)
from .robust import robust_allocation


def build_cohort():
    data = load_diabetes(scaled=False)
    X = data.data.copy()
    prog = data.target.copy()
    perm = np.random.default_rng(412).permutation(len(prog))
    X = X[perm]
    prog = prog[perm]
    train = np.arange(150)
    audit = np.arange(150, 442)
    median = float(np.median(prog[train]))
    y = (prog > median).astype(int)
    sex = X[:, 1]
    codes = np.sort(np.unique(sex))
    A = np.where(sex == codes[0], 0, 1)
    block1 = X[:, [0, 2, 3]]
    block2 = X[:, 4:10]
    z1 = StandardScaler().fit(block1[train]).transform(block1)
    z2 = StandardScaler().fit(block2[train]).transform(block2)
    clf1 = LogisticRegression(C=0.25, max_iter=2000)
    clf2 = LogisticRegression(C=0.25, max_iter=2000)
    clf1.fit(z1[train], y[train])
    clf2.fit(z2[train], y[train])
    u = clf1.decision_function(z1)
    v = clf2.decision_function(z2)
    H = ((u + v) >= 0).astype(float)
    f = np.zeros(len(y))
    g = np.zeros(len(y))
    for yy in (0, 1):
        idx = train[y[train] == yy]
        v_tr = v[idx]
        u_tr = u[idx]
        for i in range(len(y)):
            f[i] = np.mean(u[i] + v_tr >= 0)
            g[i] = np.mean(v[i] + u_tr >= 0)
    return dict(
        X=X,
        y=y,
        A=A,
        u=u,
        v=v,
        H=H,
        f=f,
        g=g,
        train=train,
        audit=audit,
        median=median,
        acc=float(np.mean(H[audit] == y[audit])),
    )


def make_strata(cohort, order="random"):
    audit = cohort["audit"]
    A = cohort["A"][audit]
    y = cohort["y"][audit]
    bmi = cohort["X"][audit, 2]
    H = cohort["H"][audit]
    f = cohort["f"][audit]
    g = cohort["g"][audit]
    strata = []
    for a in (0, 1):
        for yy in (0, 1):
            idx = np.where((A == a) & (y == yy))[0]
            if order == "bmi":
                idx = idx[np.argsort(bmi[idx], kind="mergesort")]
            l = len(idx)
            cuts = [0, l // 2, (4 * l) // 5, l]
            for k in range(3):
                sl = idx[cuts[k] : cuts[k + 1]]
                strata.append(
                    dict(k=k, a=a, y=yy, idx=sl, N=len(sl), H=H[sl], f=f[sl], g=g[sl])
                )
    for st in strata:
        denom = sum(s["N"] for s in strata if s["a"] == st["a"] and s["y"] == st["y"])
        st["w"] = st["N"] / denom
        st["s"] = ((-1) ** st["a"]) * st["w"]
        st["m"] = st["N"] // 4
        st["mX"] = st["m"]
        st["mZ"] = st["m"]
        st["C"] = st["N"] - 2 * st["m"]
    return strata


def planning_sigma(cohort, regularized=True):
    train = cohort["train"]
    y = cohort["y"]
    mats = {}
    for yy in (0, 1):
        idx = train[y[train] == yy]
        M = np.column_stack([cohort["f"][idx], cohort["g"][idx], cohort["H"][idx]])
        Sig = sample_cov(M)
        if regularized:
            Sig = 0.75 * Sig + 0.25 * SIGMA0
        mats[yy] = Sig
    return mats


def coeffs_for(strata, ns, Sig_by_y, mode="reg", ridge=0.002):
    bs = []
    for st, n in zip(strata, ns):
        if mode == "ref":
            b = fit_b_from_cov(SIGMA0, n, st["mX"], st["mZ"], ridge=0.0)
        elif mode == "unit":
            b = np.array([1.0, 1.0])
        elif mode == "oracle":
            M = np.column_stack([st["f"], st["g"], st["H"]])
            Sig = sample_cov(M) if st["N"] > 2 else np.eye(3)
            b = fit_b_from_cov(Sig, n, st["mX"], st["mZ"], ridge=0.0)
        else:
            b = fit_b_from_cov(Sig_by_y[st["y"]], n, st["mX"], st["mZ"], ridge=ridge)
        bs.append(b)
    return bs


def evaluate(strata, ns, bs, paired=False):
    vars_ = class_gap_variances(strata, ns, bs, paired=paired)
    return max_sd_points(vars_), vars_


def residual_t(strata, bs):
    t = []
    for st, b in zip(strata, bs):
        R = st["H"] - b[0] * st["f"] - b[1] * st["g"]
        t.append((st["w"] ** 2) * finite_S(R))
    return t


def weight_only_allocation(strata, budget, floors, caps):
    def cost(i, n):
        return (strata[i]["w"] ** 2) / n

    return greedy_max_allocation(strata, budget, floors, caps, cost)


def run_table5(order="random"):
    cohort = build_cohort()
    strata = make_strata(cohort, order=order)
    Sig_reg = planning_sigma(cohort, regularized=True)
    rows = []
    for nbase in (2, 4, 6):
        n0 = [nbase] * len(strata)
        B = sum(n0)
        floors = [1] * len(strata)
        caps = [st["C"] for st in strata]
        paired_vars = {0: 0.0, 1: 0.0}
        for st, n in zip(strata, n0):
            var = (1.0 / n - 1.0 / st["N"]) * finite_S(st["H"])
            paired_vars[st["y"]] += (st["s"] ** 2) * var
        paired = max_sd_points(paired_vars)
        b_ref = coeffs_for(strata, n0, Sig_reg, mode="ref")
        ref = evaluate(strata, n0, b_ref)[0]
        b_eq = coeffs_for(strata, n0, Sig_reg, mode="reg")
        eq = evaluate(strata, n0, b_eq)[0]
        ns_w = weight_only_allocation(strata, B, floors, caps)
        w_sd = evaluate(strata, ns_w, b_eq)[0]
        t_hat = residual_t(strata, b_eq)
        ay_hat = class_gap_variances(strata, n0, b_eq)
        rho_sds = {}
        rho_ns = {}
        for rho in (0.0, 0.10, 0.25, 0.50, 1.0):
            ns_r, _ = robust_allocation(strata, n0, floors, caps, ay_hat, t_hat, rho)
            rho_sds[rho] = evaluate(strata, ns_r, b_eq)[0]
            rho_ns[rho] = ns_r

        def oracle_cost(i, n):
            st = strata[i]
            b = coeffs_for([st], [n], Sig_reg, mode="oracle")[0]
            from .finite import control_partition_variance

            var = control_partition_variance(st["H"], st["f"], st["g"], b, n, st["mX"], st["mZ"])
            return (st["s"] ** 2) * var

        ns_o = greedy_max_allocation(strata, B, floors, caps, oracle_cost)
        b_o = coeffs_for(strata, ns_o, Sig_reg, mode="oracle")
        ora = evaluate(strata, ns_o, b_o)[0]
        rows.append(
            dict(
                order=order,
                B=B,
                paired=paired,
                ref=ref,
                equal=eq,
                weights=w_sd,
                rho=rho_sds,
                oracle=ora,
                n_weights=ns_w,
                n_rho=rho_ns,
                n_oracle=ns_o,
            )
        )
    return dict(median=cohort["median"], acc=cohort["acc"], rows=rows, n_strata=len(strata))
