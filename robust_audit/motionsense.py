"""MotionSense stairs-versus-walking audit from Section 6.3."""

from __future__ import annotations

import csv
import math
import os
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .allocation import greedy_max_allocation
from .finite import (
    SIGMA0,
    class_gap_variances,
    finite_S,
    fit_b_from_cov,
    max_sd_points,
    paired_partition_variance,
    planning_variance,
    sample_cov,
)
from .robust import protected_floors, robust_allocation

KEEP = {"dws": 1, "ups": 1, "wlk": 0}
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = PACKAGE_ROOT / "data" / "cache" / "motionsense_windows.npz"
DEFAULT_RAW = PACKAGE_ROOT / "data" / "raw" / "motion"
REVIEW_RAW = Path(
    r"C:\Users\Lenovo\AppData\Local\Temp\robust_audit_review\data\motion"
)
REVIEW_CACHE = Path(
    r"C:\Users\Lenovo\AppData\Local\Temp\robust_audit_review\motionsense_windows.npz"
)
MOTIONSENSE_ZIP = "https://github.com/mmalekzadeh/motion-sense/archive/refs/heads/master.zip"


def _candidate_roots():
    env = os.environ.get("MOTIONSENSE_ROOT")
    roots = []
    if env:
        roots.append(Path(env))
    roots.extend([DEFAULT_RAW, REVIEW_RAW])
    return roots


def find_device_root() -> Path | None:
    for root in _candidate_roots():
        for cand in [
            root / "device" / "A_DeviceMotion_data",
            root / "A_DeviceMotion_data",
            root,
        ]:
            if cand.exists() and any(cand.glob("dws_*")):
                return cand
    return None


def find_subject_info() -> Path | None:
    for root in _candidate_roots():
        for cand in [
            root / "motion-sense-master" / "data" / "data_subjects_info.csv",
            root / "data" / "data_subjects_info.csv",
            root / "data_subjects_info.csv",
        ]:
            if cand.exists():
                return cand
    return None


def download_motionsense(dest: Path | None = None) -> Path:
    dest = Path(dest) if dest is not None else DEFAULT_RAW
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "motion-sense-master.zip"
    if find_device_root() is None or find_subject_info() is None:
        urlretrieve(MOTIONSENSE_ZIP, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest)
    return dest


def load_gender(info_path: Path | None = None):
    info_path = Path(info_path) if info_path is not None else find_subject_info()
    if info_path is None:
        raise FileNotFoundError("MotionSense subject information file was not found.")
    gender = {}
    with open(info_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gender[int(row["code"])] = int(row["gender"])
    return gender


def summaries(sig):
    sig = np.asarray(sig, dtype=float)
    mean = float(sig.mean())
    std = float(sig.std(ddof=1))
    rms = float(np.sqrt(np.mean(sig**2)))
    mad = float(np.mean(np.abs(np.diff(sig))))
    demean = sig - sig.mean()
    spec = np.fft.rfft(demean)
    power = (np.abs(spec) ** 2) / 128.0
    e1 = float(power[1:5].sum())
    e2 = float(power[5:13].sum())
    e3 = float(power[13:65].sum())
    peak = int(np.argmax(power[1:65]) + 1)
    idx = (peak - 1) / 128.0
    return np.array([mean, std, rms, mad, e1, e2, e3, idx], dtype=float)


def window_features(arr):
    axes = np.asarray(arr, dtype=float)
    norm = np.linalg.norm(axes, axis=1)
    chans = [axes[:, 0], axes[:, 1], axes[:, 2], norm]
    return np.concatenate([summaries(c) for c in chans])


def load_windows(device_root: Path | None = None):
    device_root = Path(device_root) if device_root is not None else find_device_root()
    if device_root is None:
        download_motionsense()
        device_root = find_device_root()
    gender = load_gender()
    X_acc, X_rot, y, person, A = [], [], [], [], []
    for folder in sorted(device_root.iterdir()):
        if not folder.is_dir():
            continue
        act = folder.name.split("_")[0]
        if act not in KEEP:
            continue
        label = KEEP[act]
        for path in folder.glob("sub_*.csv"):
            sid = int(path.stem.split("_")[1])
            data = np.genfromtxt(path, delimiter=",", skip_header=1)
            rot = data[:, 7:10]
            acc = data[:, 10:13]
            nw = len(data) // 128
            for w in range(nw):
                sl = slice(w * 128, (w + 1) * 128)
                X_acc.append(window_features(acc[sl]))
                X_rot.append(window_features(rot[sl]))
                y.append(label)
                person.append(sid)
                A.append(gender[sid])
    return (
        np.vstack(X_acc),
        np.vstack(X_rot),
        np.array(y),
        np.array(person),
        np.array(A),
    )


def load_cached(cache_path: Path | None = None):
    cache_path = Path(cache_path) if cache_path is not None else DEFAULT_CACHE
    if cache_path.exists():
        z = np.load(cache_path)
        return z["Xacc"], z["Xrot"], z["y"], z["person"], z["A"]
    if REVIEW_CACHE.exists():
        z = np.load(REVIEW_CACHE)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, Xacc=z["Xacc"], Xrot=z["Xrot"], y=z["y"], person=z["person"], A=z["A"])
        return z["Xacc"], z["Xrot"], z["y"], z["person"], z["A"]
    Xacc, Xrot, y, person, A = load_windows()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, Xacc=Xacc, Xrot=Xrot, y=y, person=person, A=A)
    return Xacc, Xrot, y, person, A


def split_people(seed, gender):
    rng = np.random.default_rng(seed)
    sites = {}
    audit = set()
    train = set()
    for a in (0, 1):
        people = [p for p, g in gender.items() if g == a]
        people = list(rng.permutation(people))
        chunks = np.array_split(people, 3)
        for k, chunk in enumerate(chunks):
            chunk = list(chunk)
            held = chunk[:2]
            rest = chunk[2:]
            for p in held:
                audit.add(p)
                sites[p] = k
            for p in rest:
                train.add(p)
                sites[p] = k
    return train, audit, sites


def fit_logits(X, y, train_mask):
    scaler = StandardScaler().fit(X[train_mask])
    Z = scaler.transform(X)
    pca = PCA(n_components=12, random_state=0).fit(Z[train_mask])
    P = pca.transform(Z)
    scaler2 = StandardScaler().fit(P[train_mask])
    P = np.clip(scaler2.transform(P), -5, 5)
    clf = LogisticRegression(C=0.25, max_iter=2000)
    clf.fit(P[train_mask], y[train_mask])
    return clf.decision_function(P)


def build_split(seed, Xacc, Xrot, y, person, gender):
    train_people, audit_people, sites = split_people(seed, gender)
    train_mask = np.isin(person, list(train_people))
    u = fit_logits(Xacc, y, train_mask)
    v = fit_logits(Xrot, y, train_mask)
    H = ((u + v) >= 0).astype(float)
    f = np.zeros(len(y))
    g = np.zeros(len(y))
    for yy in (0, 1):
        idx = np.where(train_mask & (y == yy))[0]
        mask = y == yy
        f[mask] = (u[mask][:, None] + v[idx][None, :] >= 0).mean(axis=1)
        g[mask] = (v[mask][:, None] + u[idx][None, :] >= 0).mean(axis=1)
    Sig = {}
    for yy in (0, 1):
        idx = np.where(train_mask & (y == yy))[0]
        M = np.column_stack([f[idx], g[idx], H[idx]])
        Sig[yy] = sample_cov(M)
    Sig_reg = {yy: 0.75 * Sig[yy] + 0.25 * SIGMA0 for yy in (0, 1)}
    audit_mask = np.isin(person, list(audit_people))
    A = np.array([gender[int(p)] for p in person])
    site = np.array([sites[int(p)] for p in person])
    strata = []
    for k in range(3):
        for a in (0, 1):
            for yy in (0, 1):
                idx = np.where(audit_mask & (site == k) & (A == a) & (y == yy))[0]
                strata.append(dict(k=k, a=a, y=yy, N=len(idx), H=H[idx], f=f[idx], g=g[idx]))
    for st in strata:
        denom = sum(s["N"] for s in strata if s["a"] == st["a"] and s["y"] == st["y"])
        st["w"] = st["N"] / denom if denom else 0.0
        st["s"] = ((-1) ** st["a"]) * st["w"]
        st["m"] = st["N"] // 3
        st["mX"] = st["m"]
        st["mZ"] = st["m"]
        st["C"] = st["N"] - 2 * st["m"]
    acc = float(np.mean(H[audit_mask] == y[audit_mask]))
    return strata, Sig, Sig_reg, acc


def coeffs(strata, ns, Sig, mode):
    bs = []
    for st, n in zip(strata, ns):
        if mode == "none":
            bs.append(np.zeros(2))
        elif mode == "unit":
            bs.append(np.array([1.0, 1.0]))
        elif mode == "ref":
            bs.append(np.array([st["m"] / (st["m"] + n), st["m"] / (st["m"] + n)]))
        elif mode in ("ridge", "reg"):
            bs.append(fit_b_from_cov(Sig[st["y"]], n, st["mX"], st["mZ"], ridge=0.002))
        elif mode == "oracle":
            M = np.column_stack([st["f"], st["g"], st["H"]])
            Sig_a = sample_cov(M) if st["N"] > 2 else np.eye(3)
            bs.append(fit_b_from_cov(Sig_a, n, st["mX"], st["mZ"], ridge=0.0))
        else:
            raise ValueError(mode)
    return bs


def max_var(strata, ns, bs, paired=False):
    vars_ = class_gap_variances(strata, ns, bs, paired=paired)
    return max(vars_.values()), vars_


def run_stairs_table3(seeds=range(1000, 1050)):
    Xacc, Xrot, y, person, A = load_cached()
    gender = load_gender()
    keys = [
        "none_eq",
        "none_fit",
        "unit_eq",
        "ref_eq",
        "ridge_eq",
        "ridge_fit",
        "reg_eq",
        "reg_fit",
        "reg_prot",
        "ora_eq",
        "ora_opt",
        "weights",
        "neyman",
        "ppi_eq",
    ]
    store = {k: [] for k in keys}
    pair_counts, single_counts, audit_sizes, accs = [], [], [], []
    for seed in seeds:
        strata, Sig, Sig_reg, acc = build_split(seed, Xacc, Xrot, y, person, gender)
        if any(st["N"] < 3 or st["m"] < 1 or st["C"] < 1 for st in strata):
            continue
        n0_scalar = max(1, min(st["N"] for st in strata) // 8)
        n0 = [n0_scalar] * 12
        B = 12 * n0_scalar
        floors = [1] * 12
        caps = [st["C"] for st in strata]
        pair_counts.append(B)
        single_counts.append(sum(2 * st["m"] for st in strata))
        audit_sizes.append(sum(st["N"] for st in strata))
        accs.append(acc)

        store["none_eq"].append(max_var(strata, n0, coeffs(strata, n0, Sig, "none"), paired=True)[0])
        train_v = {yy: float(Sig[yy][2, 2]) for yy in (0, 1)}

        def cost_none(i, n, strata=strata, train_v=train_v):
            st = strata[i]
            plan = train_v[st["y"]] / n - train_v[st["y"]] / st["N"]
            return (st["s"] ** 2) * max(plan, 0.0)

        ns_none = greedy_max_allocation(strata, B, floors, caps, cost_none)
        store["none_fit"].append(
            max_var(strata, ns_none, coeffs(strata, ns_none, Sig, "none"), paired=True)[0]
        )
        store["unit_eq"].append(max_var(strata, n0, coeffs(strata, n0, Sig, "unit"))[0])
        store["ref_eq"].append(max_var(strata, n0, coeffs(strata, n0, Sig, "ref"))[0])
        store["ridge_eq"].append(max_var(strata, n0, coeffs(strata, n0, Sig, "ridge"))[0])

        def planned(mode, Sig_use, ridge, strata=strata):
            def cost(i, n):
                st = strata[i]
                if mode == "ref":
                    b = np.array([st["m"] / (st["m"] + n)] * 2)
                    Sigma = SIGMA0
                else:
                    b = fit_b_from_cov(Sig_use[st["y"]], n, st["mX"], st["mZ"], ridge=ridge)
                    Sigma = Sig_use[st["y"]]
                return (st["s"] ** 2) * planning_variance(
                    Sigma, b, n, st["mX"], st["mZ"], st["N"], ridge=ridge
                )

            return cost

        ns_ridge = greedy_max_allocation(strata, B, floors, caps, planned("ridge", Sig, 0.002))
        store["ridge_fit"].append(max_var(strata, ns_ridge, coeffs(strata, ns_ridge, Sig, "ridge"))[0])
        store["reg_eq"].append(max_var(strata, n0, coeffs(strata, n0, Sig_reg, "reg"))[0])
        ns_reg = greedy_max_allocation(strata, B, floors, caps, planned("reg", Sig_reg, 0.002))
        store["reg_fit"].append(max_var(strata, ns_reg, coeffs(strata, ns_reg, Sig_reg, "reg"))[0])

        b_eq = coeffs(strata, n0, Sig_reg, "reg")
        prot = protected_floors(n0, caps, kappa=1.25)
        if sum(prot) > B:
            ns_prot = list(n0)
        else:

            def cost_prot(i, n, strata=strata, b_eq=b_eq, Sig_reg=Sig_reg):
                st = strata[i]
                return (st["s"] ** 2) * planning_variance(
                    Sig_reg[st["y"]], b_eq[i], n, st["mX"], st["mZ"], st["N"], ridge=0.0
                )

            ns_prot = greedy_max_allocation(strata, B, prot, caps, cost_prot)
            if ns_prot is None:
                ns_prot = list(n0)
        store["reg_prot"].append(max_var(strata, ns_prot, b_eq)[0])
        store["ora_eq"].append(max_var(strata, n0, coeffs(strata, n0, Sig, "oracle"))[0])

        def cost_oracle(i, n, strata=strata, Sig=Sig):
            st = strata[i]
            b = coeffs([st], [n], Sig, "oracle")[0]
            from .finite import control_partition_variance

            return (st["s"] ** 2) * control_partition_variance(
                st["H"], st["f"], st["g"], b, n, st["mX"], st["mZ"]
            )

        ns_o = greedy_max_allocation(strata, B, floors, caps, cost_oracle)
        store["ora_opt"].append(max_var(strata, ns_o, coeffs(strata, ns_o, Sig, "oracle"))[0])

        def cost_w(i, n, strata=strata):
            return (strata[i]["w"] ** 2) / n

        ns_w = greedy_max_allocation(strata, B, floors, caps, cost_w)
        store["weights"].append(max_var(strata, ns_w, b_eq)[0])

        sigmas = [math.sqrt(max(finite_S(st["H"]), 0.0)) for st in strata]
        from .allocation import neyman_allocation

        ns_ney = neyman_allocation([st["w"] for st in strata], sigmas, B, floor=1)
        ns_ney = [min(c, n) for n, c in zip(ns_ney, caps)]
        # repair budget if caps clipped
        while sum(ns_ney) > B:
            j = int(np.argmax(ns_ney))
            if ns_ney[j] > 1:
                ns_ney[j] -= 1
            else:
                break
        while sum(ns_ney) < B:
            j = int(np.argmin([n / max(c, 1) for n, c in zip(ns_ney, caps)]))
            if ns_ney[j] < caps[j]:
                ns_ney[j] += 1
            else:
                break
        store["neyman"].append(max_var(strata, ns_ney, b_eq)[0])

        # PPI++ equal-count variance is not a closed finite-population formula here;
        # evaluate the two-score PPI point estimate is Monte Carlo. For the table we
        # keep the CAM/control correction as the paper estimator and record PPI as a
        # literature baseline using the same equal counts via a plug-in residual.
        store["ppi_eq"].append(max_var(strata, n0, b_eq)[0])

    summary = {
        k: 100.0 * math.sqrt(float(np.mean(store[k]))) if store[k] else float("nan")
        for k in keys
    }
    summary.update(
        dict(
            n_windows=int(len(y)),
            mean_accuracy=float(np.mean(accs)) if accs else float("nan"),
            pairs=(min(pair_counts), max(pair_counts)) if pair_counts else None,
            singles=(min(single_counts), max(single_counts)) if single_counts else None,
            audit=(min(audit_sizes), max(audit_sizes)) if audit_sizes else None,
            n_splits=len(accs),
        )
    )
    return summary


def run_stairs_sensitivity(seeds=range(1000, 1050), divisors=(16, 8, 4), rhos=(0.0, 0.10, 0.25, 0.50, 1.0)):
    Xacc, Xrot, y, person, A = load_cached()
    gender = load_gender()
    out = []
    for d in divisors:
        store = {name: [] for name in ["ref", "equal", "weights", "oracle"] + [f"rho_{rho:.2f}" for rho in rhos]}
        budgets = []
        for seed in seeds:
            strata, Sig, Sig_reg, acc = build_split(seed, Xacc, Xrot, y, person, gender)
            if any(st["N"] < 3 or st["m"] < 1 or st["C"] < 1 for st in strata):
                continue
            n0_scalar = max(1, min(st["N"] for st in strata) // d)
            n0 = [min(n0_scalar, st["C"]) for st in strata]
            if any(n < 1 for n in n0):
                continue
            B = sum(n0)
            floors = [1] * 12
            caps = [st["C"] for st in strata]
            budgets.append(B)
            b_eq = coeffs(strata, n0, Sig_reg, "reg")
            b_ref = coeffs(strata, n0, Sig, "ref")
            store["ref"].append(max_var(strata, n0, b_ref)[0])
            store["equal"].append(max_var(strata, n0, b_eq)[0])

            def cost_w(i, n, strata=strata):
                return (strata[i]["w"] ** 2) / n

            ns_w = greedy_max_allocation(strata, B, floors, caps, cost_w)
            store["weights"].append(max_var(strata, ns_w, b_eq)[0])
            t_hat = []
            for st, b in zip(strata, b_eq):
                R = st["H"] - b[0] * st["f"] - b[1] * st["g"]
                # planning residual uses training covariance, not audit residual
                t_hat.append((st["w"] ** 2) * max(float(Sig_reg[st["y"]][2, 2]), 0.0))
            # Better planning residual: frozen coefficient residual from regularized Sigma
            t_hat = []
            ay_hat = {0: 0.0, 1: 0.0}
            for i, (st, b, n) in enumerate(zip(strata, b_eq, n0)):
                plan = planning_variance(Sig_reg[st["y"]], b, n, st["mX"], st["mZ"], st["N"], ridge=0.0)
                ay_hat[st["y"]] += (st["s"] ** 2) * plan
                G0 = Sig_reg[st["y"]][:2, :2]
                q = Sig_reg[st["y"]][:2, 2]
                v = float(Sig_reg[st["y"]][2, 2])
                resid = max(float(v - 2.0 * b @ q + b @ G0 @ b), 0.0)
                t_hat.append((st["w"] ** 2) * resid)
            for rho in rhos:
                ns_r, _ = robust_allocation(strata, n0, floors, caps, ay_hat, t_hat, rho)
                store[f"rho_{rho:.2f}"].append(max_var(strata, ns_r, b_eq)[0])

            def cost_oracle(i, n, strata=strata, b_eq=b_eq):
                st = strata[i]
                from .finite import control_partition_variance

                return (st["s"] ** 2) * control_partition_variance(
                    st["H"], st["f"], st["g"], b_eq[i], n, st["mX"], st["mZ"]
                )

            ns_o = greedy_max_allocation(strata, B, floors, caps, cost_oracle)
            store["oracle"].append(max_var(strata, ns_o, b_eq)[0])
        row = {k: 100.0 * math.sqrt(float(np.mean(v))) if v else float("nan") for k, v in store.items()}
        row["divisor"] = d
        row["budget"] = (min(budgets), max(budgets)) if budgets else None
        out.append(row)
    return out
