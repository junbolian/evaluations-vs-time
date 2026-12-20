"""Inference for the cost-parametrized comparison: bootstrap of N and O over instances,
resolved reversals, the efficiency frontier in the (N, O) plane, and paired contrasts.

Trials of different algorithms on the same function and instance are paired, so a
bootstrap replicate draws 15 instances with replacement for each function and uses
the same draw for every algorithm.
"""
import itertools

import numpy as np
import pandas as pd

from tfdata import ALGS, COCO_TIDX


def trial_arrays(tr, n_hit, w_hit, algs=ALGS, tidx=COCO_TIDX, budget=None):
    """Per dimension: n_j, a_j, success with shape (alg, fun, inst, target), truncated at the evaluation budget."""
    out = {}
    for d in sorted(tr["dim"].unique()):
        funs = sorted(tr.loc[tr["dim"] == d, "fun"].unique())
        insts = sorted(tr.loc[tr["dim"] == d, "inst"].unique())
        A, F, I, K = len(algs), len(funs), len(insts), len(tidx)
        Nj = np.full((A, F, I, K), np.nan)
        Aj = np.full((A, F, I, K), np.nan)
        S = np.zeros((A, F, I, K), bool)
        sub = tr[tr["dim"] == d]
        ai = {a: i for i, a in enumerate(algs)}
        fi = {f: i for i, f in enumerate(funs)}
        ii = {x: i for i, x in enumerate(insts)}
        for row in sub.itertuples():
            if row.alg not in ai:
                continue
            B = row.B if budget is None else budget(d)
            nh = n_hit[row.Index, tidx]
            wh = w_hit[row.Index, tidx]
            s = nh <= B
            n = np.where(s, nh, row.n_B)
            w = np.where(s, wh, row.w_B)
            a = (w - row.c_insitu * n) / row.speed
            Nj[ai[row.alg], fi[row.fun], ii[row.inst]] = n
            Aj[ai[row.alg], fi[row.fun], ii[row.inst]] = a
            S[ai[row.alg], fi[row.fun], ii[row.inst]] = s
        out[int(d)] = dict(Nj=Nj, Aj=Aj, S=S, funs=funs, insts=insts)
    return out


def point_NO(arr):
    s = arr["S"].sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        N = np.where(s > 0, np.nansum(arr["Nj"], axis=2) / s, np.inf)
        O = np.where(s > 0, np.nansum(arr["Aj"], axis=2) / s, np.inf)
    return N, O            # (alg, fun, target)


def boot_NO(arr, B=1000, seed=1):
    """Bootstrap replicates of N and O, shape (alg, fun, B, target)."""
    rng = np.random.default_rng(seed)
    A, F, I, K = arr["Nj"].shape
    Nb = np.empty((A, F, B, K))
    Ob = np.empty((A, F, B, K))
    for f in range(F):
        idx = rng.integers(0, I, size=(B, I))
        s = arr["S"][:, f][:, idx].sum(axis=2)                   # (A, B, K)
        n = arr["Nj"][:, f][:, idx].sum(axis=2)
        a = arr["Aj"][:, f][:, idx].sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            Nb[:, f] = np.where(s > 0, n / s, np.inf)
            Ob[:, f] = np.where(s > 0, a / s, np.inf)
    return Nb, Ob


def reversal(Na, Oa, Nb, Ob, c):
    """True where the ranking by O + cN reverses the ranking by N (both finite, N differ)."""
    fin = np.isfinite(Na) & np.isfinite(Nb)
    with np.errstate(invalid="ignore"):
        ta, tb = Oa + c * Na, Ob + c * Nb
        rev = fin & (((Na < Nb) & (ta > tb)) | ((Nb < Na) & (tb > ta)))
    return rev, fin


def reversal_inference(arrs, native, B=1000, seed=1, level=0.95, algs=ALGS):
    """Point and bootstrap statistics of reversals at the native cost.

    native: dict (dim, fun) -> seconds. Returns (per-pair table, totals)."""
    rows, tot_rev, tot_fin = [], 0, 0
    rep_rev, rep_fin = np.zeros(B), np.zeros(B)
    for d, arr in arrs.items():
        N, O = point_NO(arr)
        Nb, Ob = boot_NO(arr, B, seed + d)
        c = np.array([native[(d, f)] for f in arr["funs"]])
        for i, j in itertools.combinations(range(len(algs)), 2):
            rev, fin = reversal(N[i], O[i], N[j], O[j], c[:, None])
            rb, fb = reversal(Nb[i], Ob[i], Nb[j], Ob[j], c[:, None, None])
            support = rb.mean(axis=1)                                    # (fun, target)
            rows.append({"dim": d, "a": algs[i], "b": algs[j], "comparisons": int(fin.sum()), "reversed": int(rev.sum()),
                         "resolved_reversed": int((rev & (support >= level)).sum()),
                         "resolved_not_reversed": int((fin & ~rev & (support <= 1 - level)).sum())})
            tot_rev += rev.sum()
            tot_fin += fin.sum()
            rep_rev += rb.sum(axis=(0, 2))
            rep_fin += fb.sum(axis=(0, 2))
    t = pd.DataFrame(rows)
    share = 100 * rep_rev / rep_fin
    totals = {"comparisons": int(tot_fin), "reversed_pct": 100 * tot_rev / tot_fin,
              "reversed_pct_se": float(share.std(ddof=1)),
              "reversed_pct_ci": [float(np.percentile(share, 2.5)), float(np.percentile(share, 97.5))],
              "resolved_reversed_pct": 100 * t["resolved_reversed"].sum() / tot_fin,
              "resolved_not_reversed_pct": 100 * t["resolved_not_reversed"].sum() / tot_fin}
    totals["unresolved_pct"] = 100 - totals["resolved_reversed_pct"] - totals["resolved_not_reversed_pct"]
    return t, totals


def cstar_median_ci(arr, a, b, B=1000, seed=1, algs=ALGS):
    """Median break-even cost of a against b over pairs where a needs fewer evaluations and more algorithm time:
    point estimate, bootstrap standard error, and 2.5th and 97.5th bootstrap percentiles."""
    i, j = algs.index(a), algs.index(b)

    def med(N, O):
        with np.errstate(invalid="ignore", divide="ignore"):
            ok = np.isfinite(N[i]) & np.isfinite(N[j]) & (N[i] < N[j]) & (O[i] > O[j])
            cs = (O[i] - O[j]) / (N[j] - N[i])
        return np.median(cs[ok]) if ok.any() else np.nan
    N, O = point_NO(arr)
    Nb, Ob = boot_NO(arr, B, seed)
    reps = np.array([med(Nb[:, :, r], Ob[:, :, r]) for r in range(B)])
    return med(N, O), float(np.nanstd(reps, ddof=1)), float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))


def frontier(N, O):
    """Classify algorithms on every (function, target) pair in the (N, O) plane.

    Returns an int array (alg, fun, target): 2 fastest for some cost c >= 0 (vertex of the lower
    convex hull), 1 not dominated but never fastest, 0 dominated, -1 not finite."""
    A = N.shape[0]
    cls = np.full(N.shape, -1)
    fin = np.isfinite(N)
    for i in range(A):
        lo = np.zeros(N.shape[1:])
        hi = np.full(N.shape[1:], np.inf)
        dominated = np.zeros(N.shape[1:], bool)
        feasible = np.ones(N.shape[1:], bool)
        for j in range(A):
            if j == i:
                continue
            both = fin[i] & fin[j]
            with np.errstate(invalid="ignore", divide="ignore"):
                dN, dO = N[j] - N[i], O[i] - O[j]              # i fastest at c iff dO <= c dN
                r = dO / dN
            lo = np.where(both & (dN > 0), np.maximum(lo, r), lo)
            hi = np.where(both & (dN < 0), np.minimum(hi, r), hi)
            feasible &= ~(both & (dN == 0) & (dO > 0))
            with np.errstate(invalid="ignore"):
                dominated |= both & (N[j] <= N[i]) & (O[j] <= O[i]) & ((N[j] < N[i]) | (O[j] < O[i]))
        on = feasible & (lo <= hi)
        cls[i] = np.where(~fin[i], -1, np.where(on, 2, np.where(dominated, 0, 1)))
    return cls
