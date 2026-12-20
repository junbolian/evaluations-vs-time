"""Compare evaluation counts of our PSO, DE and IPOP-CMA-ES with data sets of the COCO archive.

usage: python3 -I analysis/coco_archive_check.py [--data DATA_DIR] [--out OUT_DIR] [--cache DIR]

For every function, dimension (5, 10, 20) and target, the expected running time
in evaluations (ERT) of our trials, truncated at 10^4 d evaluations, is divided
by the ERT of an archived data set truncated at the same budget. The paper uses
the IPOP-CMA-ES data set of Ros (2010). The archived DE and PSO data sets use
other parameter values than ours and are listed for reference only.

Requires the Python package cocopp and network access to numbbo.github.io. The
archives are downloaded to --cache and verified against the SHA-256 values of
the archive definition.

Output: OUT_DIR/coco_archive_check.csv (one row per algorithm, dimension,
function and target) and a summary on standard output.
"""
import argparse
import ast
import hashlib
import os
import sys
import urllib.request
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tfanalysis  # noqa: E402
import tfdata  # noqa: E402

BASE = "https://numbbo.github.io/data-archive/data-archive/bbob/"
ARCHIVES = {"cmaes": "2010/IPOP-CMA-ES_ros_noiseless.tgz",
            "de": "2018/DE-rand_Vodopija.tgz",
            "pso": "2009/PSO_el-abd_noiseless.tgz"}
DIMS = (5, 10, 20)
BOOTSTRAP = 300


def ert_truncated(ev, budget):
    """ERT of runs with evaluation counts ev (inf or nan: target not reached), truncated at budget."""
    reached = ev <= budget
    s = reached.sum()
    return np.where(reached, ev, budget).sum() / s if s > 0 else np.inf


def load_archives(cache):
    import cocopp
    os.makedirs(cache, exist_ok=True)
    text = urllib.request.urlopen(BASE + "coco_archive_definition.txt", timeout=30).read().decode()
    sha = {d[0]: d[1] for d in ast.literal_eval(text)}
    loaded = {}
    for alg, name in ARCHIVES.items():
        path = os.path.join(cache, os.path.basename(name))
        if not os.path.exists(path):
            with open(path, "wb") as fh:
                fh.write(urllib.request.urlopen(BASE + name, timeout=120).read())
        with open(path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        if digest != sha[name]:
            raise RuntimeError(f"checksum mismatch for {name}")
        loaded[alg] = cocopp.load(path)
    return loaded


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--cache", default=os.path.join(HERE, "..", "new_data", "coco_archive"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    loaded = load_archives(os.path.abspath(args.cache))
    tr, n_hit, _, _, _ = tfanalysis.load_runs(os.path.join(os.path.abspath(args.data), "main", "d*", "*.csv"))
    targets = 10.0 ** (3 - tfdata.COCO_TIDX / 5.0)
    rng = np.random.default_rng(3)
    rows = []
    for alg, data_sets in loaded.items():
        for ds in data_sets:
            d, f = ds.dim, ds.funcId
            if d not in DIMS:
                continue
            budget = 1e4 * d
            ev_arch = np.array(ds.detEvals(targets))                       # (target, run)
            ev_arch = np.where(np.isnan(ev_arch), np.inf, ev_arch)
            short = (np.asarray(ds.maxevals) < budget) & np.isinf(ev_arch[-1])
            m = ((tr.alg == alg) & (tr.dim == d) & (tr.fun == f)).to_numpy()
            ev_ours = n_hit[m][:, tfdata.COCO_TIDX].T                      # (target, run)
            for k in range(len(targets)):
                eo, ea = ev_ours[k], ev_arch[k]
                ours, arch = ert_truncated(eo, budget), ert_truncated(ea, budget)
                row = {"alg": alg, "dim": d, "fun": f, "k": k, "ours": ours, "arch": arch,
                       "short_runs": int(short.sum())}
                if np.isfinite(ours) and np.isfinite(arch):
                    reps = []
                    for _ in range(BOOTSTRAP):
                        x = ert_truncated(rng.choice(eo, len(eo)), budget)
                        y = ert_truncated(rng.choice(ea, len(ea)), budget)
                        if np.isfinite(x) and np.isfinite(y):
                            reps.append(np.log10(x / y))
                    lo, hi = np.percentile(reps, [2.5, 97.5]) if len(reps) > 50 else (np.nan, np.nan)
                    row.update(log_ratio=np.log10(ours / arch), lo=lo, hi=hi)
                rows.append(row)
    V = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    V.to_csv(os.path.join(args.out, "coco_archive_check.csv"), index=False)

    both = V.dropna(subset=["log_ratio"])
    summary = both.groupby(["alg", "dim"]).apply(lambda x: pd.Series({
        "pairs": len(x),
        "median_ratio": 10 ** x["log_ratio"].median(),
        "q25": 10 ** x["log_ratio"].quantile(.25),
        "q75": 10 ** x["log_ratio"].quantile(.75),
        "within_factor_2_pct": 100 * (x["log_ratio"].abs() < np.log10(2)).mean()}), include_groups=False)
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
