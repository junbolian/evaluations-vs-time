"""Tables, statistics and figures for the parts of the paper beyond the single-objective
study on the first machine. Called by make_paper_results.py.

Inputs below DATA_DIR
  main, mo                        machine 1: bbob and bbob-biobj trials
  machine2/main, machine2/mo      machine 2: the same trials
  machine2/main_O2                machine 2: bbob trials of the -O2 build
  machine2/python                 machine 2: reference runs of the Python libraries
  machine2/noise                  machine 2: repeated trials with 1 to 16 concurrent workers
Outputs in OUT_DIR
  ext_*.csv, statistics_extended.json, fig_ecdf.pdf, fig_cost.pdf, fig_platforms.pdf
"""
import itertools
import json
import os

import numpy as np
import pandas as pd

import tfanalysis
import tfextended as X
import tfinference

STY = {"pso": dict(color="#E69F00", ls=(0, (1.2, 1.4)), lw=1.5, label="PSO"),
       "de": dict(color="#56B4E9", ls=(0, (5, 1.8, 1.2, 1.8)), lw=1.4, label="DE"),
       "lshade": dict(color="#009E73", ls=(0, (4.5, 1.8)), lw=1.4, label="L-SHADE"),
       "cmaes": dict(color="#0072B2", ls="-", lw=1.4, label="IPOP-CMA-ES"),
       "sde": dict(color="#D55E00", ls="-", lw=2.2, label="S-DE"),
       "nsga2": dict(color="#6A3D9A", ls="-", lw=1.4, label="NSGA-II"),
       "moead": dict(color="0.25", ls=(0, (4.5, 1.8)), lw=1.4, label="MOEA/D"),
       "smsemoa": dict(color="#CC79A7", ls="-", lw=2.2, label="SMS-EMOA")}
ORDER = {"so": ["cmaes", "lshade", "de", "sde", "pso"], "mo": ["nsga2", "smsemoa", "moead"]}
MARK = {"pso": "v", "de": "s", "lshade": "D", "cmaes": "o", "sde": "^", "nsga2": "o", "moead": "s", "smsemoa": "^"}


def tag(df, **kw):
    out = df.copy()
    for i, (k, v) in enumerate(kw.items()):
        out.insert(i, k, v)
    return out


# ----------------------------------------------------------------------------- Python libraries, cross-library ranking
def python_rankings(path, costs=(1e-5, 1e-4, 1e-3, 1e-2)):
    """Rankings among the three single-objective Python implementations. The trials record the algorithm time of a
    whole trial, so the algorithm time up to a target is taken proportional to the evaluations up to it."""
    libs = ["scipy_de", "pycma", "pymoo_pso"]
    T = {lib: pd.read_csv(os.path.join(path, f"{lib}_trials.csv")) for lib in libs}
    H = {lib: pd.read_csv(os.path.join(path, f"{lib}_hits.csv")) for lib in libs}
    tidx = np.asarray(X.SO["tidx"])
    rows, tot, rev, cross_above = [], 0, 0, {c: 0 for c in costs}
    for d in (5, 10, 20):
        B = 10000 * d
        NO = {}
        for lib in libs:
            t = T[lib][T[lib]["dim"] == d].sort_values(["fun", "inst"]).reset_index(drop=True)
            funs, insts = sorted(t["fun"].unique()), sorted(t["inst"].unique())
            n = np.full((len(funs), len(insts), 56), np.inf)
            h = H[lib][H[lib]["dim"] == d]
            n[[funs.index(f) for f in h["fun"]], [insts.index(i) for i in h["inst"]], h["tidx"].to_numpy()] = h["nfe"].to_numpy()
            n = n[:, :, tidx]
            abar = ((t["wall_s"] - t["eval_s"]) / t["nfe"]).to_numpy().reshape(len(funs), len(insts))[:, :, None]
            s = n <= B
            nj = np.where(s, n, np.minimum(t["nfe"].to_numpy().reshape(len(funs), len(insts))[:, :, None], B))
            with np.errstate(divide="ignore", invalid="ignore"):
                N = np.where(s.sum(1) > 0, nj.sum(1) / s.sum(1), np.inf)
                O = np.where(s.sum(1) > 0, (abar * nj).sum(1) / s.sum(1), np.inf)
            NO[lib] = (N, O)
        c_nat = np.median([np.median(T[lib].loc[T[lib]["dim"] == d, "eval_s"] / T[lib].loc[T[lib]["dim"] == d, "nfe"]) for lib in libs])
        for a, b in itertools.combinations(libs, 2):
            (Na, Oa), (Nb, Ob) = NO[a], NO[b]
            r, fin = tfinference.reversal(Na, Oa, Nb, Ob, c_nat)
            with np.errstate(invalid="ignore", divide="ignore"):
                cs = np.where(Na != Nb, (Oa - Ob) / (Nb - Na), -np.inf)
            rows.append({"dim": d, "a": a, "b": b, "comparisons": int(fin.sum()), "reversed_at_native_pct": 100 * r.sum() / fin.sum(),
                         "median_cstar_us": 1e6 * float(np.median(cs[fin & (cs > 0)])) if (fin & (cs > 0)).any() else np.nan,
                         "native_cost_us": 1e6 * c_nat})
            tot += fin.sum()
            rev += r.sum()
            for c in costs:
                cross_above[c] += (fin & (cs > c)).sum()
    totals = {"comparisons": int(tot), "reversed_at_native_pct": 100 * rev / tot,
              "agree_at_every_cost_above_s": {f"{c:g}": 100 * (1 - cross_above[c] / tot) for c in costs}}
    return pd.DataFrame(rows), totals


# ----------------------------------------------------------------------------- figures
def _ecdf(values, grid):
    v = np.sort(values[np.isfinite(values)])
    return np.searchsorted(v, grid, side="right") / values.size


def figure_ecdf(plt, S1, M1, path):
    fig, axes = plt.subplots(2, 5, figsize=(6.5, 3.55), sharey=True)
    cols = [(S1, 5), (S1, 10), (S1, 20), (M1, 5), (M1, 10)]
    for j, (S, d) in enumerate(cols):
        suite, tr = S["suite"], S["tr"]
        B, T = 1e4 * d, X.US_PER_EVAL * 1e4 * d
        xg, tg = np.logspace(np.log10(d), np.log10(B), 240), np.logspace(-5, np.log10(T), 240)
        for a in ORDER[suite["name"]]:
            m = ((tr["alg"] == a) & (tr["dim"] == d)).to_numpy()
            axes[0, j].plot(xg / d, _ecdf(S["n"][m][:, suite["tidx"]].ravel(), xg), **STY[a])
            axes[1, j].plot(tg, _ecdf(S["w"][m][:, suite["tidx"]].ravel(), tg), **STY[a])
        for i in range(2):
            axes[i, j].set_xscale("log")
            axes[i, j].set_ylim(0, 1.0)
            axes[i, j].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            axes[i, j].minorticks_off()
        axes[0, j].set_xlim(1, 1e4)
        axes[0, j].set_xticks([1, 100, 1e4])
        axes[1, j].set_xlim(1e-5, T)
        axes[1, j].set_xticks([1e-5, 1e-3, 1e-1])
        axes[0, j].set_title(("bbob" if suite["name"] == "so" else "bbob-biobj") + f", $d={d}$", loc="center")
        axes[0, j].set_xlabel("Evaluations / $d$")
        axes[1, j].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Fraction of targets")
    axes[1, 0].set_ylabel("Fraction of targets")
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.8, w_pad=0.5)
    h1 = [plt.Line2D([], [], **STY[a]) for a in ORDER["so"]]
    h2 = [plt.Line2D([], [], **STY[a]) for a in ORDER["mo"]]
    x0, x1 = axes[0, 0].get_position().x0, axes[0, 2].get_position().x1
    x2, x3 = axes[0, 3].get_position().x0, axes[0, 4].get_position().x1
    fig.legend(h1, [STY[a]["label"] for a in ORDER["so"]], loc="upper center", ncol=3, bbox_to_anchor=((x0 + x1) / 2, 1.0),
               handlelength=2.6, columnspacing=1.2, borderaxespad=0.1, labelspacing=0.3)
    fig.legend(h2, [STY[a]["label"] for a in ORDER["mo"]], loc="upper center", ncol=2, bbox_to_anchor=((x2 + x3) / 2, 1.0),
               handlelength=2.6, columnspacing=1.2, borderaxespad=0.1, labelspacing=0.3)
    fig.savefig(path)
    plt.close(fig)


def figure_cost(plt, S1, M1, path, example=(5, 2, 20)):
    """(a) expected running time against the evaluation cost and (b) the same algorithms in the (N, O) plane for one
    problem and target; (c) break-even costs of S-DE against DE; (d-h) share of function-target pairs won."""
    from matplotlib.gridspec import GridSpec
    d0, f0, k0 = example                                   # dimension, function, index into the 51 targets
    arr = S1["arr"][d0]
    N, O = tfinference.point_NO(arr)
    fi = arr["funs"].index(f0)
    kk = int(np.where(np.asarray(X.SO["tidx"]) == k0)[0][0])
    algs = X.SO["algs"]
    Nn, Oo = N[:, fi, kk], O[:, fi, kk]
    cls = tfinference.frontier(N, O)[:, fi, kk]
    c_nat = S1["native"][(d0, f0)]
    cc = np.logspace(-8, -4, 400)
    cgrid = np.logspace(-8, -2, 241)
    winS, winM = X.winners(S1, cgrid), X.winners(M1, cgrid)

    fig = plt.figure(figsize=(6.5, 4.75))
    gs = GridSpec(2, 60, figure=fig, height_ratios=[1.0, 0.9], hspace=0.6)
    axA, axB, axC = fig.add_subplot(gs[0, 0:18]), fig.add_subplot(gs[0, 24:41]), fig.add_subplot(gs[0, 47:60])
    axW = [fig.add_subplot(gs[1, s]) for s in (slice(0, 10), slice(12, 22), slice(24, 34), slice(38, 48), slice(50, 60))]
    # (a) lines
    vals = {a: Oo[i] + cc * Nn[i] for i, a in enumerate(algs)}
    axA.plot(cc, np.min(np.vstack(list(vals.values())), axis=0), color="#BBBBBB", lw=6, solid_capstyle="butt", zorder=1)
    for a in ORDER["so"]:
        axA.plot(cc, vals[a], zorder=2, **STY[a])
    eff = [i for i in np.argsort(-Nn) if cls[i] == 2]          # efficient set, decreasing N
    for i, l in zip(eff[:-1], eff[1:]):
        cs = (Oo[l] - Oo[i]) / (Nn[i] - Nn[l])
        axA.plot([cs], [Oo[i] + cs * Nn[i]], "o", ms=4.5, mfc="white", mec="black", mew=0.9, zorder=4)
    axA.axvline(c_nat, color="0.35", lw=0.8, ls=(0, (3, 2)), zorder=0)
    axA.set_xscale("log")
    axA.set_yscale("log")
    axA.set_xlim(1e-8, 1e-4)
    axA.set_ylim(5e-5, 1)
    axA.set_xlabel("Cost of one evaluation $c$ (s)")
    axA.set_ylabel(r"$\mathrm{ERT}_\mathrm{s}(c)$ (s)")
    # (b) the (N, O) plane with the lower-left boundary of the convex hull
    for i, l in zip(eff[:-1], eff[1:]):
        u = np.linspace(0, 1, 60)
        axB.plot(Nn[i] + u * (Nn[l] - Nn[i]), Oo[i] + u * (Oo[l] - Oo[i]), color="#BBBBBB", lw=4, solid_capstyle="round", zorder=1)
    for i, a in enumerate(algs):
        on = cls[i] == 2
        axB.plot([Nn[i]], [Oo[i]], MARK[a], ms=6, mfc=STY[a]["color"] if on else "white", mec=STY[a]["color"], mew=1.3, zorder=3)
    axB.set_xscale("log")
    axB.set_yscale("log")
    axB.set_xlabel("Evaluations $N$")
    axB.set_ylabel("Algorithm time $O$ (s)")
    axB.margins(0.22)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    lo_, hi_ = axB.get_xlim()
    axB.xaxis.set_major_locator(FixedLocator([t for t in (500, 1000, 2000, 5000, 10000, 20000) if lo_ <= t <= hi_]))
    axB.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    axB.xaxis.set_minor_formatter(NullFormatter())
    # (c) break-even costs of S-DE against DE
    rng = np.random.default_rng(7)
    i_s, i_d = algs.index("sde"), algs.index("de")
    medians = {}
    for j, d in enumerate(X.SO["dims"]):
        Nd, Od = tfinference.point_NO(S1["arr"][d])
        with np.errstate(invalid="ignore", divide="ignore"):
            ok = np.isfinite(Nd[i_s]) & np.isfinite(Nd[i_d]) & (Nd[i_s] < Nd[i_d]) & (Od[i_s] > Od[i_d])
            cs_ = 1e6 * ((Od[i_s] - Od[i_d]) / (Nd[i_d] - Nd[i_s]))[ok]
        nat = np.array([v for (dd, f), v in S1["native"].items() if dd == d])
        cn = (S1["tr"].loc[S1["tr"]["dim"] == d, "c_insitu"] / S1["tr"].loc[S1["tr"]["dim"] == d, "speed"])
        lo, md, hi = 1e6 * cn.quantile(.1), 1e6 * cn.median(), 1e6 * cn.quantile(.9)
        axC.add_patch(plt.Rectangle((j - 0.36, lo), 0.72, hi - lo, color="#E6E6E6", zorder=0, lw=0))
        axC.plot([j - 0.36, j + 0.36], [md, md], color="0.55", lw=1.0, zorder=1)
        axC.scatter(j + rng.uniform(-0.26, 0.26, len(cs_)), cs_, s=2.5, color=STY["sde"]["color"], alpha=0.35, lw=0, zorder=2)
        axC.plot([j - 0.32, j + 0.32], [np.median(cs_)] * 2, color="black", lw=1.8, zorder=3)
        medians[int(d)] = {"median_cstar_us": float(np.median(cs_)), "pairs": int(ok.sum()), "median_native_over_functions_us": 1e6 * float(np.median(nat))}
    axC.set_yscale("log")
    axC.set_xticks(range(3))
    axC.set_xticklabels([f"$d={d}$" for d in X.SO["dims"]])
    axC.set_xlim(-0.6, 2.6)
    axC.set_ylim(1e-2, 1e5)
    axC.set_ylabel(r"Break-even cost $c^\ast$ ($\mu$s)")
    # (d-h) winners
    panels = [(S1, winS, 5), (S1, winS, 10), (S1, winS, 20), (M1, winM, 5), (M1, winM, 10)]
    for j, (S, win, d) in enumerate(panels):
        ax, suite = axW[j], S["suite"]
        cn = (S["tr"].loc[S["tr"]["dim"] == d, "c_insitu"] / S["tr"].loc[S["tr"]["dim"] == d, "speed"])
        ax.axvspan(cn.quantile(.1), cn.quantile(.9), color="#E6E6E6", lw=0, zorder=0)
        ax.axvline(cn.median(), color="0.55", lw=0.8, zorder=0)
        for a in ORDER[suite["name"]]:
            ax.plot(cgrid, win[d][:, suite["algs"].index(a)], zorder=2, **STY[a])
        ax.set_xscale("log")
        ax.set_xlim(1e-8, 1e-2)
        ax.set_ylim(0, 1.0)
        ax.set_xticks([1e-8, 1e-5, 1e-2])
        ax.minorticks_off()
        ax.set_title(("bbob" if suite["name"] == "so" else "bbob-biobj") + f", $d={d}$", loc="center", fontsize=8)
        ax.set_xlabel("$c$ (s)")
        if j == 0:
            ax.set_ylabel("Share of pairs won")
        else:
            ax.set_yticklabels([])
    h1 = [plt.Line2D([], [], **STY[a]) for a in ORDER["so"]]
    h2 = [plt.Line2D([], [], **STY[a]) for a in ORDER["mo"]]
    fig.legend(h1 + h2, [STY[a]["label"] for a in ORDER["so"] + ORDER["mo"]], loc="upper center", ncol=8, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.0, columnspacing=0.9, borderaxespad=0.1, handletextpad=0.5)
    fig.subplots_adjust(top=0.9, bottom=0.095, left=0.085, right=0.99)
    for ax, s in zip([axA, axB, axC] + axW, "abcdefgh"):
        bb = ax.get_position()
        fig.text(max(bb.x0 - (0.07 if s in "abcd" else 0.033), 0.003), bb.y1 + 0.012, s, fontfamily="cmb10", fontsize=10, va="bottom", ha="left")
    fig.savefig(path)
    plt.close(fig)
    shares = {}
    for S, win, name in ((S1, winS, "bbob"), (M1, winM, "bbob-biobj")):
        for d in S["suite"]["dims"]:
            cn = float((S["tr"].loc[S["tr"]["dim"] == d, "c_insitu"] / S["tr"].loc[S["tr"]["dim"] == d, "speed"]).median())
            sel = {}
            for c in (1e-8, cn, 1e-5, 1e-2):
                ic = int(np.argmin(np.abs(np.log10(cgrid) - np.log10(c))))
                sel[f"{cgrid[ic]:.3g}"] = {a: round(float(win[d][ic, k]), 3) for k, a in enumerate(S["suite"]["algs"])}
            shares[f"{name}_d{d}"] = sel
    ex = {"dim": d0, "fun": f0, "target_index": k0, "N": {a: round(float(Nn[i]), 1) for i, a in enumerate(algs)},
          "O_us": {a: round(1e6 * float(Oo[i]), 1) for i, a in enumerate(algs)},
          "efficient_in_order_of_decreasing_N": [algs[i] for i in eff], "native_cost_us": 1e6 * c_nat}
    return shares, ex, medians


def figure_platforms(plt, K_so, K_mo, K_o2, Rpy, loops, path):
    """(a) algorithm time on machine 2 relative to machine 1, (b) -O2 relative to -O3, (c) Python against C."""
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.55), gridspec_kw={"width_ratios": [1.45, 1.0, 1.25], "wspace": 0.5})
    dm = {5: "o", 10: "s", 20: "^"}

    def kappa_panel(ax, rows, tables):
        for x, (key, label, K, color) in enumerate(rows):
            sub = K[K["row"] == key]
            for d, v in zip(sub["dim"], sub["kappa_median"]):
                ax.plot([x + {5: -0.2, 10: 0.0, 20: 0.2}[d]], [v], dm[d], ms=4.2, mfc=color, mec=color, mew=0.6, zorder=3)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([r[1] for r in rows], rotation=50, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(rows) - 0.4)
    rowsA = [(a, STY[a]["label"].replace("IPOP-", ""), K_so, STY[a]["color"]) for a in X.SO["algs"]] + [("evaluation", "bbob", K_so, "black")] \
        + [(a, STY[a]["label"], K_mo, STY[a]["color"]) for a in X.MO["algs"]] + [("evaluation", "bbob-biobj", K_mo, "black")]
    kappa_panel(axes[0], rowsA, None)
    axes[0].axhline(loops, color="0.45", lw=0.9, ls=(0, (3, 2)), zorder=1)
    axes[0].axvline(5.5, color="0.8", lw=0.6)
    axes[0].set_ylabel("Time on machine 2\n/ time on machine 1")
    axes[0].set_ylim(0.5, 0.9)
    rowsB = [(a, STY[a]["label"].replace("IPOP-", ""), K_o2, STY[a]["color"]) for a in X.SO["algs"]] + [("evaluation", "bbob", K_o2, "black")]
    kappa_panel(axes[1], rowsB, None)
    axes[1].axhline(1.0, color="0.8", lw=0.6, zorder=0)
    axes[1].set_ylabel(r"Time with $-$O2 / $-$O3")
    axes[1].set_ylim(0.9, 1.7)
    ax = axes[2]
    libs = [("scipy_de", "DE"), ("pycma", "CMA-ES"), ("pymoo_pso", "PSO"), ("pymoo_nsga2", "NSGA-II")]
    for x, (lib, label) in enumerate(libs):
        sub = Rpy[Rpy["lib"] == lib]
        color = STY[sub["c_alg"].iloc[0]]["color"]
        for d, ap, ac in zip(sub["dim"], sub["alg_ns_mean"], sub["c_alg_ns_mean"]):
            xx = x + {5: -0.2, 10: 0.0, 20: 0.2}[d]
            ax.plot([xx, xx], [1e-9 * ac, 1e-9 * ap], color=color, lw=0.9, zorder=2)
            ax.plot([xx], [1e-9 * ac], dm[d], ms=4.2, mfc=color, mec=color, mew=0.6, zorder=3)
            ax.plot([xx], [1e-9 * ap], dm[d], ms=4.2, mfc="white", mec=color, mew=1.0, zorder=3)
    ax.axhspan(1e-9 * Rpy["c_eval_ns_mean"].min(), 1e-9 * Rpy["c_eval_ns_mean"].max(), color="#E6E6E6", lw=0, zorder=0)
    ax.axhspan(1e-9 * Rpy["eval_ns_mean"].min(), 1e-9 * Rpy["eval_ns_mean"].max(), color="#CFCFCF", lw=0, zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(1e-8, 1e-4)
    ax.set_xticks(range(len(libs)))
    ax.set_xticklabels([l[1] for l in libs], rotation=50, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(libs) - 0.4)
    ax.set_ylabel("Algorithm time\nper evaluation (s)")
    hd = [plt.Line2D([], [], ls="", marker=dm[d], ms=4.2, mfc="0.3", mec="0.3") for d in (5, 10, 20)]
    hi = [plt.Line2D([], [], ls="", marker="o", ms=4.2, mfc="0.3", mec="0.3"), plt.Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec="0.3", mew=1.0)]
    fig.legend(hd + hi, ["$d=5$", "$d=10$", "$d=20$", "C", "Python"], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.4, handletextpad=0.3, borderaxespad=0.1)
    fig.subplots_adjust(top=0.86, bottom=0.3, left=0.105, right=0.99)
    for a_, s in zip(axes, "abc"):
        bb = a_.get_position()
        fig.text(max(bb.x0 - 0.098, 0.003), bb.y1 + 0.015, s, fontfamily="cmb10", fontsize=10, va="bottom", ha="left")
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def run(D, OUT, plt=None, S1=None, bootstrap=1000):
    S1 = S1 or X.load(os.path.join(D, "main"), X.SO)
    M1 = X.load(os.path.join(D, "mo"), X.MO)
    S2 = X.load(os.path.join(D, "machine2", "main"), X.SO)
    M2 = X.load(os.path.join(D, "machine2", "mo"), X.MO)
    S2o = X.load(os.path.join(D, "machine2", "main_O2"), X.SO)
    sets = {"bbob_machine1": S1, "biobj_machine1": M1, "bbob_machine2": S2, "biobj_machine2": M2, "bbob_machine2_O2": S2o}
    save = lambda df, name: df.to_csv(os.path.join(OUT, name), index=False)
    stats = {"reference_loop_ms": {k: 1e3 * S["p_ref"] for k, S in sets.items()}}

    save(pd.concat([tag(X.algorithm_time(S)[1], data=k) for k, S in sets.items()]), "ext_algorithm_time.csv")
    save(pd.concat([tag(X.targets_reached(S), data=k) for k, S in sets.items()]), "ext_targets_reached.csv")
    save(pd.concat([tag(X.paired_contrasts(S), data=k) for k, S in sets.items() if "O2" not in k]), "ext_paired_contrasts.csv")
    save(pd.concat([tag(X.time_budget_sensitivity(S), data=k) for k, S in sets.items() if "machine1" in k]), "ext_time_budget_sensitivity.csv")

    rev_pairs, eff, sizes = [], [], []
    for k, S in sets.items():
        P, tot = X.reversals(S, B=bootstrap)
        P = X.break_even_pairs(S).merge(P.drop(columns=["comparisons"]), on=["dim", "a", "b"])
        P["resolved_reversed_pct"] = 100 * P["resolved_reversed"] / P["comparisons"]
        E, Z = X.efficient_sets(S)
        rev_pairs.append(tag(P, data=k))
        eff.append(tag(E, data=k))
        sizes.append(tag(Z, data=k))
        suite = S["suite"]
        stats[k] = {"reversals_at_native_cost": tot, "agree_at_every_cost_above_s": X.agreement_above(S),
                    "evaluation_winner": X.evaluation_winner_excess(S).to_dict(orient="records"),
                    "native_cost_us_median_over_functions": {int(d): 1e6 * float(np.median([v for (dd, f), v in S["native"].items() if dd == d]))
                                                             for d in suite["dims"]},
                    "evaluations_within_T_over_B": {a: {int(d): float(x) for d, x in zip(g["dim"], g["evals_within_T_over_B"])}
                                                    for a, g in X.targets_reached(S).groupby("alg")}}
        if suite["name"] == "so":
            stats[k]["cstar_sde_vs_de_us"] = {}
            for d in suite["dims"]:
                m, s_, lo, hi = tfinference.cstar_median_ci(S["arr"][d], "sde", "de", B=bootstrap, seed=1 + d, algs=suite["algs"])
                stats[k]["cstar_sde_vs_de_us"][int(d)] = {"median": 1e6 * m, "se": 1e6 * s_}
    save(pd.concat(rev_pairs), "ext_break_even_pairs.csv")
    save(pd.concat(eff), "ext_efficient_sets.csv")
    save(pd.concat(sizes), "ext_efficient_set_sizes.csv")

    K, TR, SP = {}, [], []
    for name, A, Bb in (("bbob_machine2_over_machine1", S1, S2), ("biobj_machine2_over_machine1", M1, M2), ("bbob_O2_over_O3_machine2", S2, S2o)):
        K[name] = X.kappa(A, Bb)
        sp, allp = X.same_paths(A, Bb)
        T, cs = X.transfer(A, Bb, K[name])
        rel = cs["ratio"] / cs["kbar"]
        per_alg = K[name][K[name]["row"] != "evaluation"]
        stats[name] = {"same_search_path_pct": allp,
                       "kappa_algorithms_min_max": [float(per_alg["kappa_median"].min()), float(per_alg["kappa_median"].max())],
                       "kappa_spread_within_dimension_max": float(per_alg.groupby("dim")["kappa_median"].agg(lambda v: v.max() / v.min()).max()),
                       "kappa_evaluation_min_max": [float(K[name].loc[K[name]["row"] == "evaluation", "kappa_median"].min()),
                                                    float(K[name].loc[K[name]["row"] == "evaluation", "kappa_median"].max())],
                       "break_even_ratio_median": float(cs["ratio"].median()),
                       "break_even_ratio_over_common_kappa": {"median": float(rel.median()), "q25": float(rel.quantile(.25)), "q75": float(rel.quantile(.75)),
                                                              "pairs": int(len(rel))},
                       "ranking_agreement_at_native_cost_pct": T[T["a"] == "all"].drop(columns=["a", "b", "cross_1", "cross_both", "ratio_median"]).to_dict(orient="records")}
        TR.append(tag(T, comparison=name))
        SP.append(tag(sp, comparison=name))
    save(pd.concat([tag(k_, comparison=n) for n, k_ in K.items()]), "ext_kappa.csv")
    save(pd.concat(TR), "ext_transfer.csv")
    save(pd.concat(SP), "ext_same_paths.csv")

    Rpy, chk, _ = X.python_libraries(os.path.join(D, "machine2", "python"), S2, M2)
    save(Rpy, "ext_python_libraries.csv")
    save(chk, "ext_python_evaluations_check.csv")
    pr, ptot = python_rankings(os.path.join(D, "machine2", "python"))
    save(pr, "ext_python_rankings.csv")
    stats["python"] = {"rankings_three_single_objective_libraries": ptot,
                       "algorithm_time_us_min_max": [1e-3 * float(Rpy["alg_ns_mean"].min()), 1e-3 * float(Rpy["alg_ns_mean"].max())],
                       "evaluation_cost_us_min_max": [1e-3 * float(Rpy["eval_ns_mean"].min()), 1e-3 * float(Rpy["eval_ns_mean"].max())],
                       "ratio_to_c_min_max": [float(Rpy["ratio_alg_time"].min()), float(Rpy["ratio_alg_time"].max())],
                       "algorithm_time_over_evaluation_cost_min_max": [float(Rpy["alg_over_eval_python"].min()), float(Rpy["alg_over_eval_python"].max())]}
    noise = pd.read_csv(os.path.join(D, "machine2", "noise", "noise_by_workers.csv"))
    save(noise, "ext_noise_machine2.csv")
    stats["reference_loop_ratio_machine2_over_machine1"] = S2["p_ref"] / S1["p_ref"]
    # restart of machine 1 during the bi-objective experiment
    tr = M1["tr"].sort_values("t_abs")
    gap = tr["t_abs"].diff()
    late = tr["t_abs"] >= tr.loc[gap.idxmax(), "t_abs"]
    stats["biobj_machine1_interruption"] = {"trials_before": int((~late).sum()), "trials_after": int(late.sum()),
                                            "reference_loop_ms_before_after": [1e3 * float(tr.loc[~late, "probe"].median()), 1e3 * float(tr.loc[late, "probe"].median())],
                                            "evaluation_cost_ns_before_after": [1e9 * float(tr.loc[~late, "c_insitu"].median()), 1e9 * float(tr.loc[late, "c_insitu"].median())]}
    if plt is not None:
        figure_ecdf(plt, S1, M1, os.path.join(OUT, "fig_ecdf.pdf"))
        shares, ex, med = figure_cost(plt, S1, M1, os.path.join(OUT, "fig_cost.pdf"))
        stats["winner_shares"], stats["example"], stats["cstar_sde_vs_de_figure"] = shares, ex, med
        figure_platforms(plt, K["bbob_machine2_over_machine1"], K["biobj_machine2_over_machine1"], K["bbob_O2_over_O3_machine2"], Rpy,
                         stats["reference_loop_ratio_machine2_over_machine1"], os.path.join(OUT, "fig_platforms.pdf"))
    with open(os.path.join(OUT, "statistics_extended.json"), "w") as fh:
        json.dump(stats, fh, indent=1, default=float)
    return stats
