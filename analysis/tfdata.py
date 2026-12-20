"""Parsing and summary helpers for the benchmarking study.

Event file columns: alg,fun,dim,inst,kind,tidx,restart,nfe,wall,cpu,best
  H  target tidx first reached (nfe, wall, cpu at that evaluation)
  F  FE budget reached          T  time budget reached
  R  end of one independent run E  end of the trial
  S  nfe = evaluations timed in situ and kept (samples above 4 x median + 1 us,
     i.e. preemptions, are left out), wall = their summed time,
     cpu = cost of an empty pair of clock reads, best = trial start (monotonic s)
  Q  nfe = all evaluations timed in situ, wall = their summed time, cpu = median sample
  P  tidx 0/1: reference-kernel probe before/after the trial (wall, cpu in s)
Targets: tidx k <-> 10**(3 - k/5); k = 5..55 are the 51 COCO targets 1e2..1e-8.
"""
import glob
import os
import numpy as np
import pandas as pd

ALGS = ["pso", "de", "lshade", "cmaes", "sde"]
LABEL = {"pso": "PSO", "de": "DE", "lshade": "L-SHADE", "cmaes": "IPOP-CMA-ES", "sde": "S-DE"}
NT = 56
COCO_TIDX = np.arange(5, 56)          # 51 targets 1e2 ... 1e-8


def target_value(k):
    return 10.0 ** (3.0 - np.asarray(k) / 5.0)


def load_events(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    frames = [pd.read_csv(f, dtype={"alg": "category", "kind": "category"}) for f in files]
    return pd.concat(frames, ignore_index=True)


def trial_table(ev):
    """One row per trial with budget events, in-situ evaluation cost and probe speed."""
    key = ["alg", "fun", "dim", "inst"]
    g = ev.groupby(key, observed=True)
    out = g.size().rename("nevents").reset_index()[key]

    def pick(kind, cols, rename, tidx=None):
        sel = ev[ev["kind"] == kind]
        if tidx is not None:
            sel = sel[sel["tidx"] == tidx]
        return sel[key + cols].rename(columns=rename)

    out = out.merge(pick("E", ["nfe", "wall", "cpu"], {"nfe": "n_end", "wall": "w_end", "cpu": "c_end"}), on=key, how="left")
    out = out.merge(pick("F", ["nfe", "wall"], {"nfe": "n_F", "wall": "w_F"}), on=key, how="left")
    out = out.merge(pick("T", ["nfe", "wall"], {"nfe": "n_T", "wall": "w_T"}), on=key, how="left")
    s = pick("S", ["nfe", "wall", "cpu", "best"], {"nfe": "samp_n", "wall": "samp_sum", "cpu": "clk", "best": "t_abs"})
    out = out.merge(s, on=key, how="left")
    q = pick("Q", ["nfe", "wall", "cpu"], {"nfe": "samp_all", "wall": "samp_sum_all", "cpu": "samp_median"})
    out = out.merge(q, on=key, how="left")
    p0 = pick("P", ["wall"], {"wall": "probe0"}, tidx=0)
    p1 = pick("P", ["wall"], {"wall": "probe1"}, tidx=1)
    out = out.merge(p0, on=key, how="left").merge(p1, on=key, how="left")
    out["c_insitu"] = (out["samp_sum"] - out["samp_n"] * out["clk"]) / out["samp_n"]
    out["probe"] = 0.5 * (out["probe0"] + out["probe1"])
    nrun = ev[ev["kind"] == "R"].groupby(key, observed=True).size().rename("nruns").reset_index()
    out = out.merge(nrun, on=key, how="left")
    return out


def hit_table(ev):
    """First-hit (nfe, wall) per trial and target index, wide arrays."""
    h = ev[ev["kind"] == "H"][["alg", "fun", "dim", "inst", "tidx", "nfe", "wall"]]
    return h
