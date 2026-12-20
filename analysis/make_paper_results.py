"""Reproduce the tables, figures and statistics of the paper from the event logs.

usage: python3 -I analysis/make_paper_results.py [--data DATA_DIR] [--out OUT_DIR] [--no-figures]

Inputs (relative to the repository root by default; data/logs_machine1.tar.gz and
data/logs_machine2.tar.gz are unpacked into data/ on first use)
  data/main/dDD/*.csv     machine 1: 5,400 bbob trials
  data/mo/dDD/*.csv       machine 1: 4,950 bbob-biobj trials
  data/solo/rep1, rep2    machine 1: identical replays, one process at a time
  data/solo/rep16, stream machine 1: replays with extra work in every evaluation
  data/solo/calibw.csv    isolated cost of the two workloads
  data/calib/t0_*.csv     T0 of the CEC procedure before and after the runs
  data/machine2/...       machine 2: the same trials, the -O2 build, the Python libraries (see extended_results.py)

Outputs (OUT_DIR, default results/)
  table_algorithm_time.csv, table_runs_per_trial.csv, table_targets_reached.csv
  table_noise_and_validation.csv, table_break_even_pairs.csv
  workload_algorithm_time_ratio.csv, ert_N_O.csv
  statistics.json         numbers quoted in the text, machine 1 and bbob
  ext_*.csv, statistics_extended.json   inference, efficient sets, bbob-biobj, machine 2, -O2, Python
  fig_ecdf.pdf, fig_cost.pdf, fig_platforms.pdf
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extended_results  # noqa: E402
import tfanalysis  # noqa: E402
import tfextended  # noqa: E402
import tfdata  # noqa: E402
from tfdata import ALGS, COCO_TIDX  # noqa: E402

DIMS = (5, 10, 20)
KEY = ["alg", "fun", "dim", "inst"]
SAMPLE_CAP = 65536          # in-situ samples stored per trial by src/bench.c
US_PER_EVAL = 5e-6          # time budget T = 5 us x B
LAB = tfdata.LABEL


def budget(d):
    return 10000 * d


def time_budget(d):
    return US_PER_EVAL * budget(d)


# ----------------------------------------------------------------------------- Table 2
def table2(tr, ev):
    g, ovh = tfanalysis.overhead_table(tr)
    pooled_f = g.groupby(["dim", "fun"])["evalc"].mean().reset_index()
    pooled = pooled_f.groupby("dim")["evalc"].agg(mean="mean", se=lambda v: v.std(ddof=1) / np.sqrt(len(v)))
    rows = []
    for a in ALGS:
        for d in DIMS:
            r = ovh[(ovh["alg"] == a) & (ovh["dim"] == d)].iloc[0]
            rows.append({"row": LAB[a], "dim": d, "mean_ns": 1e9 * r["ovh_mean"], "se_ns": 1e9 * r["ovh_se"]})
    for d in DIMS:
        rows.append({"row": "bbob evaluation", "dim": d, "mean_ns": 1e9 * pooled.loc[d, "mean"], "se_ns": 1e9 * pooled.loc[d, "se"]})
    t_time = pd.DataFrame(rows)

    # runs started within B evaluations and within T seconds; every run ends with an R event
    R = ev[ev["kind"] == "R"][KEY + ["nfe", "wall", "restart"]].copy()
    E = ev[ev["kind"] == "E"][KEY + ["restart"]].rename(columns={"restart": "last_run"})
    R = R.merge(E, on=KEY)
    starts = R[R["restart"] < R["last_run"]].copy()          # run ends that start a new run
    starts["B"] = budget(starts["dim"])
    starts["T"] = time_budget(starts["dim"])
    sB = starts[starts["nfe"] < starts["B"]].groupby(KEY).size().rename("sB")
    sT = starts[starts["wall"] < starts["T"]].groupby(KEY).size().rename("sT")
    t = E[KEY].merge(sB, on=KEY, how="left").merge(sT, on=KEY, how="left").fillna({"sB": 0, "sT": 0})
    t["runs_B"] = 1 + t["sB"]
    t["runs_T"] = 1 + t["sT"]
    runs = t.groupby(["alg", "dim"]).agg(runs_B=("runs_B", "mean"), runs_T=("runs_T", "mean"),
                                         se_B=("runs_B", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
                                         se_T=("runs_T", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
                                         trials=("runs_B", "size")).reset_index()
    return t_time, runs, g


# ----------------------------------------------------------------------------- Table 3
def table3(tr, n_hit, w_hit):
    rows = []
    H = {d: tfanalysis.time_horizon(tr, d) for d in DIMS}
    for d in DIMS:
        T = time_budget(d)
        unsolved = (tr["dim"] == d) & (~tr["final_hit"])
        assert (tr.loc[unsolved, "w_end"] >= T - 1e-6).all(), "an unsolved trial ended before T"
        for a in ALGS:
            m = ((tr["alg"] == a) & (tr["dim"] == d)).to_numpy()
            fe = (n_hit[m][:, COCO_TIDX] <= budget(d)).mean(axis=1)
            tt = (w_hit[m][:, COCO_TIDX] <= T).mean(axis=1)
            th = ((w_hit[m][:, COCO_TIDX] / tr.loc[m, "speed"].to_numpy()[:, None]) <= H[d]).mean(axis=1)
            se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
            rows.append({"alg": a, "dim": d, "B_pct": 100 * fe.mean(), "B_se": 100 * se(fe),
                         "T_pct": 100 * tt.mean(), "T_se": 100 * se(tt),
                         "normalized_horizon_pct": 100 * th.mean(), "normalized_horizon_s": H[d], "trials": int(m.sum())})
    out = pd.DataFrame(rows)
    for c in ("B_pct", "T_pct", "normalized_horizon_pct"):
        out["rank_" + c[:-4]] = out.groupby("dim")[c].rank(ascending=False).astype(int)
    return out, H


# ----------------------------------------------------------------------------- break-even costs
def break_even_tables(tr, ert):
    nat_f = tr.assign(cn=tr["c_insitu"] / tr["speed"]).groupby(["dim", "fun"])["cn"].median()
    rows = []
    for d in DIMS:
        for a, b in itertools.combinations(ALGS, 2):
            be = tfanalysis.break_even(ert, d, a, b)
            cr = be["case"] == "cross"
            cnat = np.array([nat_f[(d, f)] for f in be["fun"]])
            rows.append({"dim": d, "pair": f"{LAB[a]}--{LAB[b]}", "comparisons": len(be),
                         "no_reversal": int((~cr).sum()), "cross": int(cr.sum()),
                         "reversed_at_native": int((cr & (be["cstar"] > cnat)).sum()),
                         "cross_above_10us": int((cr & (be["cstar"] > 1e-5)).sum()),
                         "cross_above_100us": int((cr & (be["cstar"] > 1e-4)).sum()),
                         "median_cstar_us": 1e6 * be.loc[cr, "cstar"].median() if cr.any() else np.nan})
    P = pd.DataFrame(rows)
    P["no_reversal_pct"] = 100 * P["no_reversal"] / P["comparisons"]
    P["reversed_at_native_pct"] = 100 * P["reversed_at_native"] / P["comparisons"]
    n = P["comparisons"].sum()
    totals = {"comparisons": int(n),
              "no_reversal_pct": 100 * P["no_reversal"].sum() / n,
              "reversed_at_native_pct": 100 * P["reversed_at_native"].sum() / n,
              "reversed_at_native_pct_by_dim": {int(d): 100 * x["reversed_at_native"].sum() / x["comparisons"].sum()
                                                for d, x in P.groupby("dim")},
              "agree_at_every_cost_above_10us_pct": 100 * (1 - P["cross_above_10us"].sum() / n),
              "agree_at_every_cost_above_100us_pct": 100 * (1 - P["cross_above_100us"].sum() / n)}
    # S-DE against DE
    sde_de = {}
    native = native_costs(tr)
    for d in DIMS:
        be = tfanalysis.break_even(ert, d, "sde", "de")
        cr = be[(be["case"] == "cross") & (be["above"] == "sde")]
        med_native_f = float(nat_f.xs(d, level="dim").median())
        sde_de[int(d)] = {"pairs": len(be), "sde_fewer_evals_more_time": len(cr),
                          "sde_fewer_evals_more_time_pct": 100 * len(cr) / len(be),
                          "de_dominates": int((be["case"] == "b_dominates").sum()),
                          "median_cstar_us": 1e6 * cr["cstar"].median(),
                          "q25_cstar_us": 1e6 * cr["cstar"].quantile(.25), "q75_cstar_us": 1e6 * cr["cstar"].quantile(.75),
                          "median_native_cost_over_functions_us": 1e6 * med_native_f,
                          "median_native_cost_over_trials_us": 1e6 * native[d][1],
                          "ratio_to_median_native_over_functions": cr["cstar"].median() / med_native_f}
    return P, totals, sde_de, nat_f


def native_costs(tr):
    out = {}
    for d in DIMS:
        cn = tr.loc[tr["dim"] == d, "c_insitu"] / tr.loc[tr["dim"] == d, "speed"]
        out[d] = (float(cn.quantile(.1)), float(cn.median()), float(cn.quantile(.9)))
    return out


# ----------------------------------------------------------------------------- replays
def load_set(D, name, p_ref):
    t, n, w, c, _ = tfanalysis.load_runs(os.path.join(D, "solo", name, "d*", "*.csv"), p_ref=p_ref)
    return t, n, w, c


def noise_pairs(A, B, label, min_wall=1e-3):
    ta, na, wa, _ = A
    tb, nb, wb, _ = B
    p = tfanalysis.hit_pairs(ta, na, wa, tb, nb, wb, min_wall=None)
    assert p["same_nfe"].all(), f"{label}: replays did not reach targets at the same evaluation"
    p = p[p["w_a"] >= min_wall].copy()
    p["r_raw"] = p["w_b"] / p["w_a"] - 1
    p["r_norm"] = (p["w_b"] / p["speed_b"]) / (p["w_a"] / p["speed_a"]) - 1
    return p


def validation_pairs(D, V, ref, wk, label, p_ref):
    cal = pd.read_csv(os.path.join(D, "solo", "calibw.csv"))
    cal["speed"] = 0.5 * (cal["probe0_s"] + cal["probe1_s"]) / p_ref
    cal["delta_norm_s"] = 1e-9 * cal["ns_median"] / cal["speed"]
    delta = cal.groupby(["work_kind", "dim", "fun"])["delta_norm_s"].mean()
    tv, nv, wv, _ = V
    ta, na, wa, _ = ref
    p = tfanalysis.hit_pairs(tv, nv, wv, ta, na, wa, min_wall=None)
    assert p["same_nfe"].all(), f"{label}: the search path changed under the workload"
    p = p.rename(columns={"w_a": "w_v", "w_b": "w_ref", "speed_a": "s_v", "speed_b": "s_ref",
                          "c_a": "c_v", "c_b": "c_ref", "n_a": "n"})
    p["d_iso"] = [delta[(wk, d, f)] for d, f in zip(p["dim"], p["fun"])]
    p["meas"] = p["w_v"] / p["s_v"]
    p["pred_iso"] = p["w_ref"] / p["s_ref"] + p["d_iso"] * p["n"]
    p["pred_insitu"] = p["w_ref"] / p["s_ref"] + (p["c_v"] / p["s_v"] - p["c_ref"] / p["s_ref"]) * p["n"]
    p = p[p["w_ref"] >= 1e-3].copy()
    p["e_iso"] = p["meas"] / p["pred_iso"] - 1
    p["e_insitu"] = p["meas"] / p["pred_insitu"] - 1
    p["workload"] = label
    return p


def table4(p_solo, p_conc, pv):
    def st(v):
        return len(v), 100 * v.abs().median(), 100 * v.abs().quantile(.9), 100 * v.median()
    rows = [("Two replays, one process at a time", "raw time", *st(p_solo["r_raw"])),
            ("", "normalized time", *st(p_solo["r_norm"])),
            ("Main run against replay", "raw time", *st(p_conc["r_raw"])),
            ("", "normalized time", *st(p_conc["r_norm"]))]
    for wl, name in (("compute", "Compute workload"), ("memory", "Memory workload")):
        sub = pv[pv["workload"] == wl]
        rows.append((name, "in-situ cost", *st(sub["e_insitu"])))
        rows.append(("", "isolated cost", *st(sub["e_iso"])))
    return pd.DataFrame(rows, columns=["comparison", "variant", "n", "median_abs_pct", "p90_abs_pct", "median_signed_pct"])


def workload_algorithm_time(pv):
    q = pv[pv["n"] >= 2000].copy()
    q["a_v"] = q["meas"] - (q["c_v"] / q["s_v"]) * q["n"]
    q["a_ref"] = q["w_ref"] / q["s_ref"] - (q["c_ref"] / q["s_ref"]) * q["n"]
    q["a_ratio"] = q["a_v"] / q["a_ref"]
    q["a_share"] = q["a_ref"] / q["pred_insitu"]
    last = q.sort_values("n").groupby(["workload", "alg", "dim", "fun", "inst"]).tail(1)
    return last.groupby(["workload", "alg", "dim"]).agg(
        trials=("a_ratio", "size"), a_ratio_median=("a_ratio", "median"),
        a_ratio_q25=("a_ratio", lambda v: v.quantile(.25)), a_ratio_q75=("a_ratio", lambda v: v.quantile(.75)),
        alg_share_of_time=("a_share", "median")).reset_index()


# ----------------------------------------------------------------------------- timing statistics
def timing_statistics(D, tr, ev, H, native):
    S = ev[ev["kind"] == "S"][KEY + ["nfe", "wall"]].rename(columns={"nfe": "kept", "wall": "sum_kept"})
    Q = ev[ev["kind"] == "Q"][KEY + ["nfe", "wall"]].rename(columns={"nfe": "all", "wall": "sum_all"})
    sq = S.merge(Q, on=KEY)
    sq["stored"] = np.minimum(sq["all"], SAMPLE_CAP)
    sq["discarded_share"] = 1 - sq["kept"] / sq["stored"]
    within = sq[(sq["all"] <= SAMPLE_CAP) & (sq["all"] > sq["kept"])]
    mean_discarded = (within["sum_all"] - within["sum_kept"]) / (within["all"] - within["kept"])
    mean_kept = within["sum_kept"] / within["kept"]
    high = sq[sq["discarded_share"] > .05]
    f1 = (tr[tr["fun"] == 1].assign(cn=1e9 * tr["c_insitu"] / tr["speed"])
          .groupby(["dim", "alg"])["cn"].median().unstack())
    others = f1[["pso", "de", "lshade"]].mean(axis=1)
    t0 = {}
    for k in ("main_start", "main_end", "solo_start", "solo_end"):
        f = os.path.join(D, "calib", f"t0_{k}.csv")
        if os.path.exists(f):
            t0[k + "_ms"] = 1e3 * float(pd.read_csv(f)["T0_median_s"].iloc[0])
    return {
        "clock_read_ns_median_trial": 1e9 * float(tr["clk"].median()),
        "reference_loop_median_ms": 1e3 * float(tr["probe"].median()),
        "speed_factor_quantiles": {str(k): round(float(v), 3) for k, v in tr["speed"].quantile([0, .05, .5, .95, 1]).items()},
        "speed_factor_above_1.2_pct": 100 * float((tr["speed"] > 1.2).mean()),
        "T0_ms": t0,
        "samples_per_trial_median": int(sq["all"].median()),
        "trials_beyond_sample_buffer": int((sq["all"] > SAMPLE_CAP).sum()),
        "trials_beyond_sample_buffer_by_alg": sq[sq["all"] > SAMPLE_CAP].groupby("alg").size().to_dict(),
        "discarded_share_median_pct": 100 * float(sq["discarded_share"].median()),
        "discarded_share_overall_pct": 100 * float(1 - sq["kept"].sum() / sq["stored"].sum()),
        "trials_discarding_over_5pct": int(len(high)),
        "trials_discarding_over_5pct_max_samples": int(high["stored"].max()) if len(high) else 0,
        "trials_discarding_over_5pct_by_function": high.groupby("fun").size().to_dict(),
        "mean_discarded_sample_us_median_trial": 1e6 * float(mean_discarded.median()),
        "mean_discarded_sample_us_max_trial": 1e6 * float(mean_discarded.max()),
        "mean_retained_sample_us_median_trial": 1e6 * float(mean_kept.median()),
        "f1_insitu_ns_median_by_alg": {int(d): {a: round(float(v), 1) for a, v in r.items()} for d, r in f1.iterrows()},
        "f1_slowdown_vs_pso_de_lshade_pct": {int(d): {a: round(100 * (f1.loc[d, a] / others[d] - 1), 1) for a in ("cmaes", "sde")}
                                              for d in DIMS},
        "normalized_common_horizon_s": {int(d): round(H[d], 3) for d in DIMS},
        "native_cost_trials_us_p10_median_p90": {int(d): [round(1e6 * x, 3) for x in native[d]] for d in DIMS},
    }


# ----------------------------------------------------------------------------- figures
def figure_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "pdf.fonttype": 42,
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titleweight": "normal", "savefig.dpi": 400, "savefig.bbox": "tight"})
    return plt


# ----------------------------------------------------------------------------- main
def unpack_logs(D):
    """Unpack the event logs of each machine on first use."""
    import tarfile
    for name, probe in (("logs_machine1.tar.gz", "main"), ("logs_machine2.tar.gz", "machine2")):
        path = os.path.join(D, name)
        if os.path.exists(path) and not os.path.isdir(os.path.join(D, probe)):
            with tarfile.open(path) as tf:
                tf.extractall(D, filter="data")
            print(f"unpacked {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    D, OUT = os.path.abspath(args.data), os.path.abspath(args.out)
    os.makedirs(OUT, exist_ok=True)
    unpack_logs(D)

    ev = tfdata.load_events(os.path.join(D, "main", "d*", "*.csv"))
    ev["alg"] = ev["alg"].astype(str)
    ev["kind"] = ev["kind"].astype(str)
    tr, n_hit, w_hit, _, p_ref = tfanalysis.load_runs(os.path.join(D, "main", "d*", "*.csv"))
    print(f"main experiment: {len(tr)} trials, median reference loop {1e3 * p_ref:.4f} ms")

    t_time, runs, _ = table2(tr, ev)
    t_time.to_csv(os.path.join(OUT, "table_algorithm_time.csv"), index=False)
    runs.to_csv(os.path.join(OUT, "table_runs_per_trial.csv"), index=False)
    t3, H = table3(tr, n_hit, w_hit)
    t3.to_csv(os.path.join(OUT, "table_targets_reached.csv"), index=False)

    ert = tfanalysis.ert_table(tr, n_hit, w_hit)
    ert.to_csv(os.path.join(OUT, "ert_N_O.csv"), index=False)
    P, totals, sde_de, _ = break_even_tables(tr, ert)
    P.to_csv(os.path.join(OUT, "table_break_even_pairs.csv"), index=False)
    native = native_costs(tr)

    r1, r2 = load_set(D, "rep1", p_ref), load_set(D, "rep2", p_ref)
    v16, vst = load_set(D, "rep16", p_ref), load_set(D, "stream", p_ref)
    p_solo = noise_pairs(r1, r2, "two replays")
    p_conc = noise_pairs(r1, (tr, n_hit, w_hit, None), "main against replay")
    pv = pd.concat([validation_pairs(D, v16, r1, 2, "compute", p_ref),
                    validation_pairs(D, vst, r1, 3, "memory", p_ref)], ignore_index=True)
    t4 = table4(p_solo, p_conc, pv)
    t4.to_csv(os.path.join(OUT, "table_noise_and_validation.csv"), index=False)
    wat = workload_algorithm_time(pv)
    wat.to_csv(os.path.join(OUT, "workload_algorithm_time_ratio.csv"), index=False)

    stats = {"break_even_all_pairs": totals, "break_even_sde_vs_de": sde_de,
             "timing": timing_statistics(D, tr, ev, H, native),
             "replays": {"trials_repeated": int(p_solo[KEY].drop_duplicates().shape[0]),
                         "targets_matched_repeats": int(len(p_solo)),
                         "targets_matched_workloads": int(len(pv)),
                         "trials_workloads": {wl: int(x[KEY].drop_duplicates().shape[0]) for wl, x in pv.groupby("workload")}}}
    with open(os.path.join(OUT, "statistics.json"), "w") as fh:
        json.dump(stats, fh, indent=1, default=float)
    S1 = {"tr": tr, "n": n_hit, "w": w_hit, "p_ref": p_ref, "suite": tfextended.SO}
    S1["arr"] = extended_results.tfinference.trial_arrays(tr, n_hit, w_hit, algs=tfextended.SO["algs"], tidx=tfextended.SO["tidx"])
    S1["native"] = tr.assign(cn=tr["c_insitu"] / tr["speed"]).groupby(["dim", "fun"])["cn"].median().to_dict()
    extended_results.run(D, OUT, plt=None if args.no_figures else figure_style(), S1=S1)
    print("wrote tables, statistics and figures to", OUT)


if __name__ == "__main__":
    main()
