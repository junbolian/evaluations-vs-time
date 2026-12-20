"""Analysis of the benchmarking study.

Notation (per trial j of algorithm A on function f, dimension d, instance i):
  n_hit[k]   evaluations until target k is first reached (inf if never)
  w_hit[k]   wall-clock seconds until then
  c_hat      in-situ cost of one evaluation (trimmed mean of the timed sample)
  speed      probe duration / median probe duration of the main experiment;
             times divided by speed are 'normalized' (reference machine speed)
Under the FE budget B = 1e4 d, trial j contributes, for target k,
  n_j = n_hit if n_hit <= B else B,  s_j = [n_hit <= B],
  a_j = (wall time at n_j - c_hat * n_j) / speed      (algorithm time)
and   N = sum n_j / sum s_j,   O = sum a_j / sum s_j,
so that the expected running time at an evaluation cost of c seconds is
  ERT(c) = O + c N        (Proposition 1 of the paper).
"""
import os
import numpy as np
import pandas as pd
from tfdata import ALGS, COCO_TIDX, NT, load_events, trial_table

KEY = ["alg", "dim", "fun", "inst"]


# ----------------------------------------------------------------------------- loading
def load_runs(pattern, p_ref=None):
    """Events -> (trial table, hit arrays). Hit arrays are aligned with the trial table."""
    ev = load_events(pattern)
    tr = trial_table(ev).sort_values(KEY).reset_index(drop=True)
    tr["alg"] = tr["alg"].astype(str)
    if p_ref is None:
        p_ref = float(tr["probe"].median())
    tr["speed"] = tr["probe"] / p_ref
    tr["B"] = 10000 * tr["dim"]
    solved = tr["n_end"] < tr["B"]
    tr["n_B"] = np.where(tr["n_F"].notna(), tr["n_F"], tr["n_end"])
    tr["w_B"] = np.where(tr["n_F"].notna(), tr["w_F"], tr["w_end"])
    tr["a_B"] = (tr["w_B"] - tr["c_insitu"] * tr["n_B"]) / tr["speed"]
    tr["final_hit"] = False
    h = ev[ev["kind"] == "H"][["alg", "dim", "fun", "inst", "tidx", "nfe", "wall", "cpu"]].copy()
    h["alg"] = h["alg"].astype(str)
    idx = pd.MultiIndex.from_frame(tr[KEY])
    pos = pd.Series(np.arange(len(tr)), index=idx)
    rows = pos.reindex(pd.MultiIndex.from_frame(h[KEY])).to_numpy()
    n_hit = np.full((len(tr), NT), np.inf)
    w_hit = np.full((len(tr), NT), np.inf)
    c_hit = np.full((len(tr), NT), np.inf)
    n_hit[rows, h["tidx"].to_numpy()] = h["nfe"].to_numpy()
    w_hit[rows, h["tidx"].to_numpy()] = h["wall"].to_numpy()
    c_hit[rows, h["tidx"].to_numpy()] = h["cpu"].to_numpy()
    tr["final_hit"] = np.isfinite(n_hit[:, NT - 1])
    return tr, n_hit, w_hit, c_hit, p_ref


# ----------------------------------------------------------------------------- overhead
def overhead_table(tr):
    """Per-evaluation algorithm time and evaluation cost (normalized seconds) over the FE window.
    Per function: sum over instances of a_B / sum of n_B; then mean and SE over functions."""
    g = tr.groupby(["alg", "dim", "fun"]).apply(
        lambda x: pd.Series({"ovh": x["a_B"].sum() / x["n_B"].sum(),
                             "evalc": (x["c_insitu"] / x["speed"] * x["n_B"]).sum() / x["n_B"].sum()}),
        include_groups=False).reset_index()
    out = g.groupby(["alg", "dim"]).agg(ovh_mean=("ovh", "mean"), ovh_se=("ovh", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
                                         ovh_median=("ovh", "median"), eval_mean=("evalc", "mean"),
                                         eval_se=("evalc", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
                                         nfun=("ovh", "size")).reset_index()
    return g, out


# ----------------------------------------------------------------------------- ECDFs
def ecdf_fe(tr, n_hit, alg, dim, xgrid):
    m = ((tr["alg"] == alg) & (tr["dim"] == dim)).to_numpy()
    v = n_hit[m][:, COCO_TIDX].ravel()
    return np.array([(v <= x).mean() for x in xgrid])


def ecdf_time(tr, w_hit, alg, dim, tgrid):
    m = ((tr["alg"] == alg) & (tr["dim"] == dim)).to_numpy()
    v = (w_hit[m][:, COCO_TIDX] / tr.loc[m, "speed"].to_numpy()[:, None]).ravel()
    return np.array([(v <= t).mean() for t in tgrid])


def time_horizon(tr, dim):
    """Largest normalized time up to which every trial of this dimension was observed."""
    m = (tr["dim"] == dim) & (~tr["final_hit"])
    return float((tr.loc[m, "w_end"] / tr.loc[m, "speed"]).min())


def reached_fraction(tr, n_hit, w_hit, dim, horizon):
    """Per trial: share of the 51 targets reached within B evaluations and within the time horizon.
    Returns mean and SE over trials for each algorithm and both budgets."""
    rows = []
    for a in ALGS:
        m = ((tr["alg"] == a) & (tr["dim"] == dim)).to_numpy()
        B = 10000 * dim
        fe = (n_hit[m][:, COCO_TIDX] <= B).mean(axis=1)
        tt = ((w_hit[m][:, COCO_TIDX] / tr.loc[m, "speed"].to_numpy()[:, None]) <= horizon).mean(axis=1)
        rows.append({"alg": a, "dim": dim, "fe_mean": fe.mean(), "fe_se": fe.std(ddof=1) / np.sqrt(len(fe)),
                     "time_mean": tt.mean(), "time_se": tt.std(ddof=1) / np.sqrt(len(tt)), "ntrials": int(m.sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- ERT and break-even costs
def ert_table(tr, n_hit, w_hit):
    """N (evaluations) and O (normalized algorithm seconds) per (alg, dim, fun, target) under the FE budget."""
    B = tr["B"].to_numpy()[:, None]
    nh = n_hit[:, COCO_TIDX]
    wh = w_hit[:, COCO_TIDX]
    succ = nh <= B
    n_j = np.where(succ, nh, B)
    w_j = np.where(succ, wh, tr["w_B"].to_numpy()[:, None])
    a_j = (w_j - tr["c_insitu"].to_numpy()[:, None] * n_j) / tr["speed"].to_numpy()[:, None]
    wn_j = w_j / tr["speed"].to_numpy()[:, None]
    recs = []
    grp = tr.groupby(["alg", "dim", "fun"]).indices
    for (a, d, f), ix in grp.items():
        s = succ[ix].sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            N = np.where(s > 0, n_j[ix].sum(axis=0) / s, np.inf)
            O = np.where(s > 0, a_j[ix].sum(axis=0) / s, np.inf)
            Wn = np.where(s > 0, wn_j[ix].sum(axis=0) / s, np.inf)
        for kk, k in enumerate(COCO_TIDX):
            recs.append((a, d, f, int(k), int(s[kk]), N[kk], O[kk], Wn[kk]))
    return pd.DataFrame(recs, columns=["alg", "dim", "fun", "tidx", "succ", "N", "O", "ERT_native"])


def winners_vs_cost(ert, dim, cgrid):
    """Share of (function, target) pairs on which each algorithm has the smallest ERT(c)."""
    e = ert[(ert["dim"] == dim) & np.isfinite(ert["N"])]
    piv_N = e.pivot_table(index=["fun", "tidx"], columns="alg", values="N")
    piv_O = e.pivot_table(index=["fun", "tidx"], columns="alg", values="O")
    algs = [a for a in ALGS if a in piv_N.columns]
    Nm = piv_N[algs].to_numpy()
    Om = piv_O[algs].to_numpy()
    Nm = np.where(np.isnan(Nm), np.inf, Nm)
    Om = np.where(np.isnan(Om), np.inf, Om)
    share = np.zeros((len(cgrid), len(algs)))
    for ic, c in enumerate(cgrid):
        val = Om + c * Nm
        best = np.argmin(val, axis=1)
        for j in range(len(algs)):
            share[ic, j] = (best == j).mean()
    return algs, share, len(Nm)


def break_even(ert, dim, a, b):
    """c* at which ERT_a(c) = ERT_b(c), over (function, target) pairs where both are finite.
    Returns a frame with N, O of both and the case: 'a_dominates', 'b_dominates', or 'cross' with c*."""
    e = ert[(ert["dim"] == dim) & np.isfinite(ert["N"])]
    A = e[e["alg"] == a].set_index(["fun", "tidx"])[["N", "O"]]
    Bf = e[e["alg"] == b].set_index(["fun", "tidx"])[["N", "O"]]
    j = A.join(Bf, lsuffix="_a", rsuffix="_b", how="inner")
    case = np.where((j["N_a"] <= j["N_b"]) & (j["O_a"] <= j["O_b"]), "a_dominates",
                    np.where((j["N_b"] <= j["N_a"]) & (j["O_b"] <= j["O_a"]), "b_dominates", "cross"))
    with np.errstate(divide="ignore", invalid="ignore"):
        cstar = np.where(case == "cross", (j["O_a"] - j["O_b"]) / (j["N_b"] - j["N_a"]), np.nan)
    j = j.assign(case=case, cstar=cstar)
    # orientation of a crossing: who wins above c*
    j["above"] = np.where(case == "cross", np.where(j["N_a"] < j["N_b"], a, b), "")
    return j.reset_index()


# ----------------------------------------------------------------------------- replays: noise and validation
def hit_pairs(tr_a, n_a, w_a, tr_b, n_b, w_b, max_nfe=None, min_wall=1e-3):
    """Match targets reached in two sets of replays of the same trials. Returns one row per
    (trial, target) reached in both, with evaluations (identical by construction) and times."""
    ka = tr_a[KEY].astype(str).agg("|".join, axis=1)
    kb = tr_b[KEY].astype(str).agg("|".join, axis=1)
    pos_b = pd.Series(np.arange(len(tr_b)), index=kb)
    rows = []
    for ia, key in enumerate(ka):
        if key not in pos_b.index:
            continue
        ib = pos_b[key]
        for k in range(NT):
            na, nb = n_a[ia, k], n_b[ib, k]
            if not (np.isfinite(na) and np.isfinite(nb)):
                continue
            if max_nfe is not None and na > max_nfe:
                continue
            rows.append((tr_a.at[ia, "alg"], int(tr_a.at[ia, "dim"]), int(tr_a.at[ia, "fun"]), int(tr_a.at[ia, "inst"]), k,
                         na, nb, w_a[ia, k], w_b[ib, k], tr_a.at[ia, "speed"], tr_b.at[ib, "speed"],
                         tr_a.at[ia, "c_insitu"], tr_b.at[ib, "c_insitu"]))
    df = pd.DataFrame(rows, columns=["alg", "dim", "fun", "inst", "tidx", "n_a", "n_b", "w_a", "w_b",
                                     "speed_a", "speed_b", "c_a", "c_b"])
    df["same_nfe"] = df["n_a"] == df["n_b"]
    if min_wall is not None:
        df = df[df["w_a"] >= min_wall]
    return df
