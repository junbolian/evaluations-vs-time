"""Analyses beyond the single-objective study on the first machine: inference for
reversals, efficient sets, the bi-objective study, the second machine, the -O2 build
and the Python libraries. All functions take a data set loaded with load().
"""
import itertools
import os

import numpy as np
import pandas as pd

import tfanalysis
import tfinference
from tfdata import COCO_TIDX

SO = {"name": "so", "algs": ["pso", "de", "lshade", "cmaes", "sde"], "dims": (5, 10, 20), "tidx": np.asarray(COCO_TIDX),
      "label": {"pso": "PSO", "de": "DE", "lshade": "L-SHADE", "cmaes": "IPOP-CMA-ES", "sde": "S-DE"}}
MO = {"name": "mo", "algs": ["nsga2", "moead", "smsemoa"], "dims": (5, 10), "tidx": np.arange(51),
      "label": {"nsga2": "NSGA-II", "moead": "MOEA/D", "smsemoa": "SMS-EMOA"}}
US_PER_EVAL = 5e-6


def se(v):
    v = np.asarray(v, float)
    return v.std(ddof=1) / np.sqrt(len(v))


def load(path, suite):
    tr, n_hit, w_hit, _, p_ref = tfanalysis.load_runs(os.path.join(path, "d*", "*.csv"))
    S = {"tr": tr, "n": n_hit, "w": w_hit, "p_ref": p_ref, "suite": suite}
    S["arr"] = tfinference.trial_arrays(tr, n_hit, w_hit, algs=suite["algs"], tidx=suite["tidx"])
    S["native"] = tr.assign(cn=tr["c_insitu"] / tr["speed"]).groupby(["dim", "fun"])["cn"].median().to_dict()
    return S


# ----------------------------------------------------------------------------- algorithm time and targets reached
def algorithm_time(S):
    """Algorithm time per evaluation and evaluation cost (normalized ns): per function, then mean and SE over functions."""
    g, _ = tfanalysis.overhead_table(S["tr"])
    rows = []
    for d in S["suite"]["dims"]:
        for a in S["suite"]["algs"]:
            v = 1e9 * g.loc[(g["alg"] == a) & (g["dim"] == d), "ovh"]
            rows.append({"row": a, "dim": d, "mean_ns": v.mean(), "se_ns": se(v), "median_ns": v.median()})
        v = 1e9 * g[g["dim"] == d].groupby("fun")["evalc"].mean()
        rows.append({"row": "evaluation", "dim": d, "mean_ns": v.mean(), "se_ns": se(v), "median_ns": v.median()})
    return g, pd.DataFrame(rows)


def targets_reached(S):
    tr, n_hit, w_hit, tidx = S["tr"], S["n"], S["w"], S["suite"]["tidx"]
    rows = []
    for d in S["suite"]["dims"]:
        B, T = 10000 * d, US_PER_EVAL * 10000 * d
        for a in S["suite"]["algs"]:
            m = ((tr["alg"] == a) & (tr["dim"] == d)).to_numpy()
            fe = (n_hit[m][:, tidx] <= B).mean(axis=1)
            tt = (w_hit[m][:, tidx] <= T).mean(axis=1)
            rows.append({"alg": a, "dim": d, "B_pct": 100 * fe.mean(), "B_se": 100 * se(fe), "T_pct": 100 * tt.mean(),
                         "T_se": 100 * se(tt), "trials": int(m.sum()),
                         "evals_within_T_over_B": float((tr.loc[m, "n_T"].fillna(tr.loc[m, "n_end"]) / B).median())})
    out = pd.DataFrame(rows)
    for c in ("B_pct", "T_pct"):
        out["rank_" + c[0]] = out.groupby("dim")[c].rank(ascending=False).astype(int)
    return out


def paired_contrasts(S):
    """Differences in the share of targets reached, paired by function and instance; SE over functions."""
    tr, n_hit, w_hit, tidx, algs = S["tr"], S["n"], S["w"], S["suite"]["tidx"], S["suite"]["algs"]
    rows = []
    for d in S["suite"]["dims"]:
        B, T = 10000 * d, US_PER_EVAL * 10000 * d
        sh = {}
        for a in algs:
            sub = tr[(tr["alg"] == a) & (tr["dim"] == d)].sort_values(["fun", "inst"])
            ix = sub.index.to_numpy()
            sh[a] = (sub["fun"].to_numpy(), (n_hit[ix][:, tidx] <= B).mean(axis=1), (w_hit[ix][:, tidx] <= T).mean(axis=1))
        funs = sh[algs[0]][0]

        def contrast(x, y):
            dl = pd.Series(x - y).groupby(funs).mean()
            return 100 * dl.mean(), 100 * se(dl)
        for a, b in itertools.combinations(algs, 2):
            mB, sB = contrast(sh[a][1], sh[b][1])
            mT, sT = contrast(sh[a][2], sh[b][2])
            rows.append({"dim": d, "a": a, "b": b, "diff_B": mB, "se_B": sB, "t_B": mB / sB, "diff_T": mT, "se_T": sT, "t_T": mT / sT})
        for a in algs:
            m, s = contrast(sh[a][2], sh[a][1])
            rows.append({"dim": d, "a": a, "b": "T minus B", "diff_T": m, "se_T": s, "t_T": m / s})
    return pd.DataFrame(rows)


def time_budget_sensitivity(S, fractions=(0.2, 0.5, 1.0)):
    tr, w_hit, tidx, algs = S["tr"], S["w"], S["suite"]["tidx"], S["suite"]["algs"]
    rows = []
    for d in S["suite"]["dims"]:
        for fr in fractions:
            T = fr * US_PER_EVAL * 10000 * d
            m = {a: 100 * (w_hit[((tr["alg"] == a) & (tr["dim"] == d)).to_numpy()][:, tidx] <= T).mean() for a in algs}
            rows.append({"dim": d, "T_fraction": fr, **{a: round(m[a], 1) for a in algs}, "order": " > ".join(sorted(algs, key=lambda a: -m[a]))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- reversals and efficient sets
def reversals(S, B=1000, seed=1):
    native = {(d, f): S["native"][(d, f)] for d in S["suite"]["dims"] for f in S["arr"][d]["funs"]}
    return tfinference.reversal_inference(S["arr"], native, B=B, seed=seed, algs=S["suite"]["algs"])


def agreement_above(S, costs=(1e-5, 1e-4, 1e-3)):
    """Share of pairwise comparisons whose ranking by O + cN equals the ranking by N at every cost above each level."""
    tot, cross_above = 0, {c: 0 for c in costs}
    for d, arr in S["arr"].items():
        N, O = tfinference.point_NO(arr)
        for i, j in itertools.combinations(range(N.shape[0]), 2):
            fin = np.isfinite(N[i]) & np.isfinite(N[j])
            with np.errstate(invalid="ignore", divide="ignore"):
                cs = np.where(N[i] != N[j], (O[i] - O[j]) / (N[j] - N[i]), -np.inf)
            tot += fin.sum()
            for c in costs:
                cross_above[c] += (fin & (cs > c)).sum()
    return {f"{c:g}": 100 * (1 - cross_above[c] / tot) for c in costs}


def break_even_pairs(S):
    """Per pair of algorithms and dimension: share of comparisons without a reversal at any cost, share reversed
    at the native cost, and the median break-even cost of the comparisons that have one."""
    algs, rows = S["suite"]["algs"], []
    for d, arr in S["arr"].items():
        N, O = tfinference.point_NO(arr)
        c = np.array([S["native"][(d, f)] for f in arr["funs"]])[:, None]
        for i, j in itertools.combinations(range(len(algs)), 2):
            fin = np.isfinite(N[i]) & np.isfinite(N[j])
            with np.errstate(invalid="ignore", divide="ignore"):
                cross = fin & (((N[i] < N[j]) & (O[i] > O[j])) | ((N[j] < N[i]) & (O[j] > O[i])))
                cs = (O[i] - O[j]) / (N[j] - N[i])
            rows.append({"dim": d, "a": algs[i], "b": algs[j], "comparisons": int(fin.sum()),
                         "no_reversal_pct": 100 * (fin & ~cross).sum() / fin.sum(),
                         "reversed_at_native_pct": 100 * (cross & (cs > c)).sum() / fin.sum(),
                         "median_cstar_us": 1e6 * float(np.median(cs[cross])) if cross.any() else np.nan})
    return pd.DataFrame(rows)


def efficient_sets(S):
    algs = S["suite"]["algs"]
    rows, sizes = [], []
    for d, arr in S["arr"].items():
        N, O = tfinference.point_NO(arr)
        cls = tfinference.frontier(N, O)
        fin = (cls >= 0).sum(axis=0)
        ok = fin >= 2
        size = (cls == 2).sum(axis=0)[ok]
        sizes.append({"dim": d, "pairs": int(ok.sum()), "mean_size": float(size.mean()),
                      **{f"size_{k}": int((size == k).sum()) for k in range(1, len(algs) + 1)}})
        for i, a in enumerate(algs):
            rows.append({"dim": d, "alg": a, "efficient_pct": 100 * (cls[i][ok] == 2).mean(),
                         "nondominated_not_efficient_pct": 100 * (cls[i][ok] == 1).mean(), "dominated_pct": 100 * (cls[i][ok] == 0).mean(),
                         "not_reached_pct": 100 * (cls[i][ok] == -1).mean()})
    return pd.DataFrame(rows), pd.DataFrame(sizes)


def winners(S, cgrid):
    """Share of function-target pairs on which each algorithm has the smallest O + cN, per dimension."""
    out = {}
    for d, arr in S["arr"].items():
        N, O = tfinference.point_NO(arr)
        ok = np.isfinite(N).any(axis=0)
        Nm, Om = N[:, ok], O[:, ok]
        share = np.empty((len(cgrid), N.shape[0]))
        for ic, c in enumerate(cgrid):
            best = np.argmin(Om + c * Nm, axis=0)
            share[ic] = [(best == k).mean() for k in range(N.shape[0])]
        out[d] = share
    return out


def evaluation_winner_excess(S):
    """Excess time of the algorithm with the fewest evaluations over the fastest algorithm at the native cost,
    with the bound a/c of the paper, per function-target pair."""
    rows = []
    for d, arr in S["arr"].items():
        N, O = tfinference.point_NO(arr)
        c = np.array([S["native"][(d, f)] for f in arr["funs"]])[:, None]
        ok = np.isfinite(N).sum(axis=0) >= 2
        e = np.argmin(N, axis=0)
        Ne, Oe = np.take_along_axis(N, e[None], 0)[0], np.take_along_axis(O, e[None], 0)[0]
        with np.errstate(invalid="ignore"):
            best = np.min(O + c * N, axis=0)
            excess = (Oe + c * Ne) / best - 1
            bound = Oe / (c * Ne)
        rows.append({"dim": d, "pairs": int(ok.sum()), "median_excess_pct": 100 * np.median(excess[ok]),
                     "p90_excess_pct": 100 * np.quantile(excess[ok], .9), "evaluation_winner_fastest_pct": 100 * (excess[ok] <= 1e-12).mean(),
                     "median_bound_pct": 100 * np.median(bound[ok]), "bound_violations": int((excess[ok] > bound[ok] + 1e-9).sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- transfer between two platforms
def kappa(S1, S2):
    """Ratio of algorithm time per evaluation and of evaluation cost, platform 2 over platform 1, per function."""
    g1, _ = tfanalysis.overhead_table(S1["tr"])
    g2, _ = tfanalysis.overhead_table(S2["tr"])
    j = g1.merge(g2, on=["alg", "dim", "fun"], suffixes=("_1", "_2"))
    j["kappa"] = j["ovh_2"] / j["ovh_1"]
    j["kappa_eval"] = j["evalc_2"] / j["evalc_1"]
    rows = []
    for d in S1["suite"]["dims"]:
        for a in S1["suite"]["algs"]:
            v = j.loc[(j["alg"] == a) & (j["dim"] == d), "kappa"]
            rows.append({"row": a, "dim": d, "kappa_median": v.median(), "kappa_q25": v.quantile(.25), "kappa_q75": v.quantile(.75),
                         "kappa_of_means": j.loc[(j["alg"] == a) & (j["dim"] == d), "ovh_2"].mean() / j.loc[(j["alg"] == a) & (j["dim"] == d), "ovh_1"].mean()})
        v = j[j["dim"] == d].groupby("fun")["kappa_eval"].median()
        rows.append({"row": "evaluation", "dim": d, "kappa_median": v.median(), "kappa_q25": v.quantile(.25), "kappa_q75": v.quantile(.75),
                     "kappa_of_means": j.loc[j["dim"] == d, "evalc_2"].mean() / j.loc[j["dim"] == d, "evalc_1"].mean()})
    return pd.DataFrame(rows)


def same_paths(S1, S2):
    """Share of trials that reach every target within the evaluation budget at the same evaluation count on both platforms."""
    key = ["alg", "dim", "fun", "inst"]
    t1 = S1["tr"][key].assign(i1=np.arange(len(S1["tr"])))
    t2 = S2["tr"][key].assign(i2=np.arange(len(S2["tr"])))
    j = t1.merge(t2, on=key)
    B = (10000 * j["dim"]).to_numpy()[:, None]
    a = np.where(S1["n"][j["i1"].to_numpy()] <= B, S1["n"][j["i1"].to_numpy()], np.inf)
    b = np.where(S2["n"][j["i2"].to_numpy()] <= B, S2["n"][j["i2"].to_numpy()], np.inf)
    j["same"] = (a == b).all(axis=1)
    out = j.groupby(["alg", "dim"])["same"].mean().mul(100).rename("same_path_pct").reset_index()
    return out, 100 * float(j["same"].mean())


def transfer(S1, S2, K):
    """Break-even costs and rankings on platform 2 against predictions from platform 1.

    K: kappa table of kappa(S1, S2). Predictions of the ranking of two algorithms at the native cost of platform 2:
      evaluations  ranking by N of platform 1
      native_1     ranking by O + cN of platform 1 at its own native cost
      kappa        O of platform 1 times the kappa of each algorithm, at the native cost of platform 2
      common_kappa O of platform 1 times one kappa per dimension (median over algorithms)."""
    algs = S1["suite"]["algs"]
    rows, cst = [], []
    for d in S1["suite"]["dims"]:
        N1, O1 = tfinference.point_NO(S1["arr"][d])
        N2, O2 = tfinference.point_NO(S2["arr"][d])
        k = np.array([K.loc[(K["row"] == a) & (K["dim"] == d), "kappa_median"].iloc[0] for a in algs])
        kbar = float(np.median(k))
        c1 = np.array([S1["native"][(d, f)] for f in S1["arr"][d]["funs"]])[:, None]
        c2 = np.array([S2["native"][(d, f)] for f in S2["arr"][d]["funs"]])[:, None]
        agree = {p: 0 for p in ("evaluations", "native_1", "kappa", "common_kappa")}
        tot = 0
        for i, j in itertools.combinations(range(len(algs)), 2):
            fin = np.isfinite(N1[i]) & np.isfinite(N1[j]) & np.isfinite(N2[i]) & np.isfinite(N2[j])
            with np.errstate(invalid="ignore", divide="ignore"):
                actual = np.sign((O2[i] + c2 * N2[i]) - (O2[j] + c2 * N2[j]))
                pred = {"evaluations": np.sign(N1[i] - N1[j]),
                        "native_1": np.sign((O1[i] + c1 * N1[i]) - (O1[j] + c1 * N1[j])),
                        "kappa": np.sign((k[i] * O1[i] + c2 * N1[i]) - (k[j] * O1[j] + c2 * N1[j])),
                        "common_kappa": np.sign((kbar * O1[i] + c2 * N1[i]) - (kbar * O1[j] + c2 * N1[j]))}
                cs1 = (O1[i] - O1[j]) / (N1[j] - N1[i])
                cs2 = (O2[i] - O2[j]) / (N2[j] - N2[i])
            tot += fin.sum()
            for p in agree:
                agree[p] += (fin & (pred[p] == actual)).sum()
            both = fin & (cs1 > 0) & (cs2 > 0)
            cst.append(pd.DataFrame({"dim": d, "a": algs[i], "b": algs[j], "cstar_1": cs1[both], "cstar_2": cs2[both],
                                     "ratio": cs2[both] / cs1[both], "kbar": kbar}))
            rows.append({"dim": d, "a": algs[i], "b": algs[j], "comparisons": int(fin.sum()), "cross_1": int((fin & (cs1 > 0)).sum()),
                         "cross_both": int(both.sum()), "ratio_median": float(np.median(cs2[both] / cs1[both])) if both.any() else np.nan})
        rows.append({"dim": d, "a": "all", "b": "all", "comparisons": int(tot), "kbar": kbar,
                     **{"agree_" + p: 100 * agree[p] / tot for p in agree}})
    return pd.DataFrame(rows), pd.concat(cst, ignore_index=True)


# ----------------------------------------------------------------------------- Python libraries
PY = {"scipy_de": ("de", "SciPy differential evolution", SO), "pycma": ("cmaes", "pycma (IPOP)", SO),
      "pymoo_pso": ("pso", "pymoo PSO", SO), "pymoo_nsga2": ("nsga2", "pymoo NSGA-II", MO)}


def python_libraries(path, C_so, C_mo):
    """Algorithm time per evaluation of the Python implementations against the C implementations on the same machine,
    and evaluations to target against the C implementations on the same instances."""
    rows, checks = [], []
    for lib, (alg, label, suite) in PY.items():
        t = pd.read_csv(os.path.join(path, f"{lib}_trials.csv"))
        h = pd.read_csv(os.path.join(path, f"{lib}_hits.csv"))
        C = C_so if suite is SO else C_mo
        gC, _ = tfanalysis.overhead_table(C["tr"])
        insts = sorted(t["inst"].unique())
        tidx = suite["tidx"]
        for d in sorted(t["dim"].unique()):
            td = t[t["dim"] == d]
            per_f = td.assign(alg_s=td["wall_s"] - td["eval_s"]).groupby("fun").agg(a=("alg_s", "sum"), n=("nfe", "sum"), e=("eval_s", "sum"))
            a_py, e_py = 1e9 * per_f["a"] / per_f["n"], 1e9 * per_f["e"] / per_f["n"]
            a_c = 1e9 * gC.loc[(gC["alg"] == alg) & (gC["dim"] == d)].set_index("fun")["ovh"]
            e_c = 1e9 * gC.loc[(gC["alg"] == alg) & (gC["dim"] == d)].set_index("fun")["evalc"]
            rows.append({"lib": lib, "label": label, "c_alg": alg, "dim": d, "alg_ns_mean": a_py.mean(), "alg_ns_se": se(a_py),
                         "eval_ns_mean": e_py.mean(), "eval_ns_se": se(e_py), "c_alg_ns_mean": a_c.mean(), "c_eval_ns_mean": e_c.mean(),
                         "ratio_alg_time": a_py.mean() / a_c.mean(), "ratio_eval_cost": e_py.mean() / e_c.mean(),
                         "alg_over_eval_python": a_py.mean() / e_py.mean(), "trials": len(td)})
            # evaluations to target: Python against C on the same instances, truncated at the evaluation budget
            B = 10000 * d
            arr = C["arr"][d]
            ai, ii = suite["algs"].index(alg), [arr["insts"].index(i) for i in insts]
            for fi, f in enumerate(arr["funs"]):
                hp = h[(h["dim"] == d) & (h["fun"] == f)]
                npy = np.full((len(insts), 56), np.inf)
                npy[[insts.index(i) for i in hp["inst"]], hp["tidx"].to_numpy()] = hp["nfe"].to_numpy()
                npy = npy[:, tidx]
                sp = npy <= B
                with np.errstate(divide="ignore", invalid="ignore"):
                    Np = np.where(sp.sum(0) > 0, np.where(sp, npy, B).sum(0) / sp.sum(0), np.inf)
                    sc = arr["S"][ai, fi][ii]
                    Nc = np.where(sc.sum(0) > 0, np.where(sc, arr["Nj"][ai, fi][ii], B).sum(0) / sc.sum(0), np.inf)
                for k in range(len(tidx)):
                    checks.append((lib, d, f, int(tidx[k]), Np[k], Nc[k]))
    R = pd.DataFrame(rows)
    Cn = pd.DataFrame(checks, columns=["lib", "dim", "fun", "tidx", "N_python", "N_c"])
    both = Cn[np.isfinite(Cn["N_python"]) & np.isfinite(Cn["N_c"])].assign(lr=lambda x: np.log10(x["N_python"] / x["N_c"]))
    summ = both.groupby(["lib", "dim"]).agg(pairs=("lr", "size"), median_ratio=("lr", lambda v: 10 ** v.median()),
                                            q25=("lr", lambda v: 10 ** v.quantile(.25)), q75=("lr", lambda v: 10 ** v.quantile(.75)),
                                            within_factor_2_pct=("lr", lambda v: 100 * (v.abs() < np.log10(2)).mean())).reset_index()
    fin = Cn.assign(p=np.isfinite(Cn["N_python"]), c=np.isfinite(Cn["N_c"])).groupby(["lib", "dim"]).agg(reached_python=("p", "sum"), reached_c=("c", "sum")).reset_index()
    return R, summ.merge(fin, on=["lib", "dim"]), Cn
