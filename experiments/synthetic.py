"""Section 6.1 and 6.2 synthetic experiments."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from robust_audit.allocation import (
    equal_allocation,
    greedy_max_allocation,
    neyman_allocation,
    weight_allocation,
)
from robust_audit.estimators import (
    cam_two_control,
    em_cell_rate,
    paired_rate,
    product_rate,
    single_control,
    smoothed_probs,
)
from robust_audit.laws import CELLS_XZ, M_BY_K, all_strata, signed_gaps
from robust_audit.ppi import ppi_single
from robust_audit.robust import robust_allocation_box
from robust_audit.variance import frozen_variance, oracle_coefficients, oracle_phi, paired_variance

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def strata_pack(law, rule):
    rows = all_strata(law, rule)
    packed = []
    for r in rows:
        packed.append(
            dict(
                y=r["y"],
                a=r["a"],
                k=r["k"],
                w=r["w"],
                s=r["s"],
                cells=r["cells"],
                p=r["p"],
                q=r["q"],
                mX=r["mX"],
                mZ=r["mZ"],
            )
        )
    return packed


def sample_pairs(rng, cells, n):
    idx = rng.choice(4, size=n, p=cells)
    xz = CELLS_XZ[idx]
    return xz[:, 0], xz[:, 1]


def oracle_allocation_report():
    out = {}
    for law, rule in [("main", "additive"), ("main", "or"), ("xor", "xor")]:
        strata = strata_pack(law, rule)
        equal = [40] * 12
        prop = [int(round(120 * st["w"])) for st in strata]

        def phi_fn(st, n, rule=rule):
            return oracle_phi(st["cells"], rule, n, st["mX"], st["mZ"], "both")

        def cost(i, n, strata=strata, rule=rule):
            st = strata[i]
            return (st["s"] ** 2) * oracle_phi(st["cells"], rule, n, st["mX"], st["mZ"], "both")

        ns_opt = greedy_max_allocation(strata, 480, [1] * 12, [10**9] * 12, cost)
        sigmas = []
        for st in strata:
            hvar = paired_variance(st["cells"], rule, 1)
            sigmas.append(math.sqrt(max(hvar, 0.0)))
        ns_ney = neyman_allocation([st["w"] for st in strata], sigmas, 480, floor=1)
        ns_w = weight_allocation([st["w"] for st in strata], 480, floor=1)

        def metric(ns):
            vars_ = {0: 0.0, 1: 0.0}
            for st, n in zip(strata, ns):
                vars_[st["y"]] += (st["s"] ** 2) * phi_fn(st, n)
            return 100.0 * math.sqrt(max(vars_.values()))

        out[rule] = dict(
            equal=metric(equal),
            proportional=metric(prop),
            weights=metric(ns_w),
            neyman=metric(ns_ney),
            optimal=metric(ns_opt),
            n_opt=ns_opt,
            n_neyman=ns_ney,
            n_weights=ns_w,
        )
    return out


def one_table1_replicate(rng, strata, rule, oracle_bs):
    estimates = {
        name: {0: 0.0, 1: 0.0}
        for name in ["paired", "product", "x", "z", "both", "em", "oracle", "ppi_x", "ppi_z"]
    }
    for st, b_or in zip(strata, oracle_bs):
        xp, zp = sample_pairs(rng, st["cells"], 40)
        xU = rng.binomial(1, st["p"], size=st["mX"]).astype(float)
        zU = rng.binomial(1, st["q"], size=st["mZ"]).astype(float)
        s = st["s"]
        y = st["y"]
        estimates["paired"][y] += s * paired_rate(xp, zp, rule)
        estimates["product"][y] += s * product_rate(
            np.concatenate([xp, xU]), np.concatenate([zp, zU]), rule
        )
        init = smoothed_probs(xp, zp, 0.5)
        estimates["em"][y] += s * em_cell_rate(xp, zp, xU, zU, rule, init)
        estimates["x"][y] += s * single_control(xp, zp, xU, rule, "x", n_fit=40)
        estimates["z"][y] += s * single_control(xp, zp, zU, rule, "z", n_fit=40)
        estimates["both"][y] += s * cam_two_control(xp, zp, xU, zU, rule, n_fit=40)
        estimates["oracle"][y] += s * (
            paired_rate(xp, zp, rule)
            + b_or[0] * (float(xU.mean()) - float(xp.mean()))
            + b_or[1] * (float(zU.mean()) - float(zp.mean()))
        )
        estimates["ppi_x"][y] += s * ppi_single(xp, zp, xU, rule, "x")
        estimates["ppi_z"][y] += s * ppi_single(xp, zp, zU, rule, "z")
    return estimates


def run_table1(nrep=5000, seed=20261226):
    names = ["paired", "product", "x", "z", "both", "em", "oracle", "ppi_x", "ppi_z"]
    all_res = {}
    for law, rule in [("main", "additive"), ("main", "or"), ("xor", "xor")]:
        strata = strata_pack(law, rule)
        truth = signed_gaps(law, rule)
        oracle_bs = [
            oracle_coefficients(st["cells"], rule, 40, st["mX"], st["mZ"]) for st in strata
        ]
        rng = np.random.default_rng(seed)
        store = {name: {0: np.empty(nrep), 1: np.empty(nrep)} for name in names}
        for i in range(nrep):
            est = one_table1_replicate(rng, strata, rule, oracle_bs)
            for name in names:
                store[name][0][i] = est[name][0]
                store[name][1][i] = est[name][1]
            if (i + 1) % 500 == 0:
                print(f"  table1 {rule} {i+1}/{nrep}", flush=True)
        res = {}
        for name in names:
            res[name] = {}
            for y in (0, 1):
                err = store[name][y] - truth[y]
                res[name][y] = dict(
                    rmse=100.0 * math.sqrt(float(np.mean(err**2))),
                    bias=100.0 * float(np.mean(err)),
                )
        d_pp = ((store["both"][1] - truth[1]) ** 2 - (store["paired"][1] - truth[1]) ** 2) * 10000
        res["tpr_mse_diff"] = dict(
            mean=float(d_pp.mean()),
            mcse=float(d_pp.std(ddof=1) / math.sqrt(nrep)),
        )
        res["truth"] = {0: 100.0 * truth[0], 1: 100.0 * truth[1]}
        all_res[rule] = res
    return all_res


def _moments(cells, rule):
    from robust_audit.estimators import moments_from_probs

    G, q, variances, v = moments_from_probs(cells, rule, ("x", "z"))
    return dict(G=G, q=q, vx=variances[0], vz=variances[1], v=v)


def _fit_b(mom, n, mX, mZ):
    D = np.diag([mom["vx"] / mX, mom["vz"] / mZ])
    keep = [i for i in range(2) if D[i, i] > 1e-15]
    if not keep:
        return np.zeros(2)
    G = mom["G"][np.ix_(keep, keep)]
    q = mom["q"][keep]
    Dk = D[np.ix_(keep, keep)]
    try:
        sol = np.linalg.solve(G + n * Dk, q)
    except np.linalg.LinAlgError:
        sol = np.linalg.pinv(G + n * Dk) @ q
    b = np.zeros(2)
    for j, i in enumerate(keep):
        b[i] = sol[j]
    return b


def _phi_from_mom(mom, n, mX, mZ):
    b = _fit_b(mom, n, mX, mZ)
    resid = mom["v"] - 2 * b @ mom["q"] + b @ mom["G"] @ b
    phi = resid / n + (b[0] ** 2) * mom["vx"] / mX + (b[1] ** 2) * mom["vz"] / mZ
    return phi, b


def _frozen_true(true_mom, b, n, mX, mZ):
    resid = true_mom["v"] - 2 * b @ true_mom["q"] + b @ true_mom["G"] @ b
    return resid / n + (b[0] ** 2) * true_mom["vx"] / mX + (b[1] ** 2) * true_mom["vz"] / mZ


def run_pilot(nrep=5000, seed=2026):
    out = {}
    rng = np.random.default_rng(seed)
    for law, rule in [("main", "additive"), ("main", "or"), ("xor", "xor")]:
        strata = strata_pack(law, rule)
        true_moms = [_moments(st["cells"], rule) for st in strata]
        prop = weight_allocation([st["w"] for st in strata], 360, floor=1)
        equal = [30] * 12
        sigmas = [math.sqrt(max(m["v"], 0.0)) for m in true_moms]
        neyman = neyman_allocation([st["w"] for st in strata], sigmas, 360, floor=1)
        sum_var = {name: {0: 0.0, 1: 0.0} for name in ("equal", "prop", "neyman", "opt")}
        for rep in range(nrep):
            fitted = []
            for st in strata:
                idx = rng.choice(4, size=10, p=st["cells"])
                counts = np.bincount(idx, minlength=4).astype(float) + 0.5
                fitted.append(_moments(counts / counts.sum(), rule))
            phis = []
            bs_grid = []
            for mom, st in zip(fitted, strata):
                phi = np.zeros(361)
                b = np.zeros((361, 2))
                for n in range(1, 361):
                    val, coef = _phi_from_mom(mom, n, st["mX"], st["mZ"])
                    phi[n] = val
                    b[n] = coef
                phis.append(phi)
                bs_grid.append(b)

            def cost(i, n, strata=strata, phis=phis):
                return (strata[i]["s"] ** 2) * phis[i][n]

            ns_opt = greedy_max_allocation(strata, 360, [1] * 12, [360] * 12, cost)
            for name, ns in (("equal", equal), ("prop", prop), ("neyman", neyman), ("opt", ns_opt)):
                vars_ = {0: 0.0, 1: 0.0}
                for i, (st, n) in enumerate(zip(strata, ns)):
                    b = bs_grid[i][n]
                    vars_[st["y"]] += (st["s"] ** 2) * _frozen_true(
                        true_moms[i], b, n, st["mX"], st["mZ"]
                    )
                for y in (0, 1):
                    sum_var[name][y] += vars_[y]
            if (rep + 1) % 500 == 0:
                print(f"  pilot {rule} {rep+1}/{nrep}", flush=True)
        metrics = {
            name: 100.0 * math.sqrt(max(sum_var[name][0] / nrep, sum_var[name][1] / nrep))
            for name in sum_var
        }
        metrics["prop_counts"] = prop
        metrics["neyman_counts"] = neyman
        out[rule] = metrics
    return out


def _or_moments(cells):
    x = CELLS_XZ[:, 0]
    z = CELLS_XZ[:, 1]
    U = x / 2
    V = z / 2
    R = np.abs(x - z) / 2
    H = np.maximum(x, z)

    def mom(a):
        m = float(cells @ a)
        return float(cells @ (a - m) ** 2)

    return dict(R=mom(R), U=mom(U), V=mom(V), H=mom(H))


def _ind_var(moms, n, mX, mZ):
    return moms["R"] / n + moms["U"] / mX + moms["V"] / mZ


def run_table2(nrep=1000, seed=7):
    strata = strata_pack("main", "or")
    moms = [_or_moments(st["cells"]) for st in strata]
    rng = np.random.default_rng(seed)
    delta = 0.05
    Js = 12
    ell = 0.5
    base_ns = [40] * 12
    base_vars = {0: 0.0, 1: 0.0}
    for st, mom, n in zip(strata, moms, base_ns):
        base_vars[st["y"]] += (st["s"] ** 2) * _ind_var(mom, n, st["mX"], st["mZ"])
    eq = 100.0 * math.sqrt(max(base_vars.values()))
    prop_ns = [int(round(120 * st["w"])) for st in strata]
    prop_vars = {0: 0.0, 1: 0.0}
    for st, mom, n in zip(strata, moms, prop_ns):
        prop_vars[st["y"]] += (st["s"] ** 2) * _ind_var(mom, n, st["mX"], st["mZ"])
    weights = 100.0 * math.sqrt(max(prop_vars.values()))
    table = {"equal_480": eq, "weights_480": weights, "rows": {}}
    for p in (5, 25, 100, 400):
        rad = (ell ** 2 / 2.0) * math.sqrt(math.log(6 * Js / delta) / (2 * p))
        covered = changes = harm = retain = 0
        sum_nom = sum_rob = 0.0
        n_direct = (480 + 24 * p) // 12
        direct_var = {0: 0.0, 1: 0.0}
        for st, mom in zip(strata, moms):
            direct_var[st["y"]] += (st["s"] ** 2) * _ind_var(mom, n_direct, st["mX"], st["mZ"])
        direct_sd = 100.0 * math.sqrt(max(direct_var.values()))
        for _ in range(nrep):
            hat = []
            ok = True
            for st, mom in zip(strata, moms):
                idx = rng.choice(4, size=2 * p, p=st["cells"])
                x = CELLS_XZ[idx, 0]
                z = CELLS_XZ[idx, 1]
                W = {"R": np.abs(x - z) / 2, "U": x / 2, "V": z / 2}
                est = {}
                for key in ("R", "U", "V"):
                    a = W[key][0::2]
                    b = W[key][1::2]
                    est[key] = float(np.mean((a - b) ** 2 / 2.0))
                    lo = max(0.0, est[key] - rad)
                    hi = est[key] + rad
                    if not (lo - 1e-15 <= mom[key] <= hi + 1e-15):
                        ok = False
                hat.append(est)
            if ok:
                covered += 1

            def nom_cost(i, n, hat=hat, strata=strata):
                st = strata[i]
                est = hat[i]
                v = est["R"] / n + est["U"] / st["mX"] + est["V"] / st["mZ"]
                return (st["s"] ** 2) * max(v, 0.0)

            ns_nom = greedy_max_allocation(strata, 480, [1] * 12, [480] * 12, nom_cost)
            t_lo, t_hi = [], []
            a_lo = {0: 0.0, 1: 0.0}
            a_hi = {0: 0.0, 1: 0.0}
            for st, est in zip(strata, hat):
                r_lo, r_hi = max(0.0, est["R"] - rad), est["R"] + rad
                u_lo, u_hi = max(0.0, est["U"] - rad), est["U"] + rad
                v_lo, v_hi = max(0.0, est["V"] - rad), est["V"] + rad
                t_lo.append((st["w"] ** 2) * r_lo)
                t_hi.append((st["w"] ** 2) * r_hi)
                a_lo[st["y"]] += (st["s"] ** 2) * (r_lo / 40 + u_lo / st["mX"] + v_lo / st["mZ"])
                a_hi[st["y"]] += (st["s"] ** 2) * (r_hi / 40 + u_hi / st["mX"] + v_hi / st["mZ"])
            ns_rob, _ = robust_allocation_box(
                strata, base_ns, [1] * 12, [480] * 12, a_lo, a_hi, t_lo, t_hi
            )
            if ns_rob != base_ns:
                changes += 1
            else:
                retain += 1

            def realized(ns):
                vars_ = {0: 0.0, 1: 0.0}
                for st, mom, n in zip(strata, moms, ns):
                    vars_[st["y"]] += (st["s"] ** 2) * _ind_var(mom, n, st["mX"], st["mZ"])
                return max(vars_.values())

            v_nom = realized(ns_nom)
            v_rob = realized(ns_rob)
            sum_nom += v_nom
            sum_rob += v_rob
            if v_nom > max(base_vars.values()) + 1e-15:
                harm += 1
        table["rows"][p] = dict(
            covered=covered,
            changes=changes,
            harm=harm,
            retain=retain,
            nominal=100.0 * math.sqrt(sum_nom / nrep),
            robust=100.0 * math.sqrt(sum_rob / nrep),
            direct=direct_sd,
        )
        print(f"  table2 p={p} covered={covered} changes={changes} harm={harm}", flush=True)
    return table


def save_json(name, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name

    def conv(x):
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        return x

    path.write_text(json.dumps(conv(obj), indent=2), encoding="utf-8")
    return path
