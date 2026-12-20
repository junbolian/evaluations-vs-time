"""Reference runs with widely used Python implementations.

Each trial runs one library implementation on one COCO problem for 1e4*d
evaluations (or until the final target), counts evaluations to each target,
and measures the algorithm time per evaluation: wall-clock time of the trial
minus the time spent inside the objective function, divided by the number of
evaluations. Nothing is timed inside a library; the objective wrapper reads
the clock when it is entered and when it returns.

libraries (--lib):
  scipy_de     scipy.optimize.differential_evolution, strategy rand1bin,
               population 10*d, F = 0.5, CR = 0.9, deferred updating (bbob)
  pycma        cma.CMAEvolutionStrategy with IPOP restarts, start point uniform
               in [-4, 4]^d, initial step size 2 (bbob)
  pymoo_pso    pymoo PSO, swarm 40, w = 0.7298, c1 = c2 = 1.49618 (bbob)
  pymoo_nsga2  pymoo NSGA2, population 100, SBX (0.9, index 20), polynomial
               mutation (index 20) (bbob-biobj; needs build/bench_mo for the
               ideal point, nadir point and reference hypervolume)

scipy_de and pymoo_pso restart with the stagnation rule of the C code (no
improvement of the run's best value by more than 1e-12 * max(1, |f|) during
1000*d evaluations).

usage:
  python3 py_reference.py --lib scipy_de --repo DIR --out DIR
                          [--dims 5,10,20] [--funs 1-24] [--insts 1-5]
                          [--workers N] [--cpus 0,2,4]
output: DIR/<lib>_hits.csv (target index, evaluation count) and
        DIR/<lib>_trials.csv (one row per trial)
"""
import argparse
import bisect
import concurrent.futures as cf
import csv
import multiprocessing as mp
import os
import subprocess
import tempfile
import time
from time import perf_counter_ns

import numpy as np

LIBS = {"scipy_de": ("bbob", 1), "pycma": ("bbob", 2), "pymoo_pso": ("bbob", 3), "pymoo_nsga2": ("bbob-biobj", 4)}
SO_TARGETS = [10.0 ** (3.0 - k / 5.0) for k in range(56)]      # index k as in the C event logs
MO_TARGETS = [10.0 ** (-k / 10.0) for k in range(51)]


class Stop(Exception):
    pass


class Restart(Exception):
    pass


class Objective:
    """Single-objective COCO problem with evaluation counting, target hits and timing."""

    def __init__(self, problem, fopt, d, budget, restart_rule):
        self.problem, self.fopt, self.d, self.budget = problem, fopt, d, budget
        self.restart_rule = restart_rule
        self.nfe, self.best, self.next_t, self.hits, self.t_obj, self.runs = 0, float("inf"), 0, [], 0, 0
        self.new_run()

    def new_run(self):
        self.ref, self.ref_nfe, self.runs = float("inf"), self.nfe, self.runs + 1

    def _one(self, x):
        y = self.problem(x)
        self.nfe += 1
        df = y - self.fopt
        if df < self.best:
            self.best = df
            while self.next_t < 56 and df <= SO_TARGETS[self.next_t]:
                self.hits.append((self.next_t, self.nfe))
                self.next_t += 1
        if y < self.ref - 1e-12 * max(1.0, abs(y)):
            self.ref, self.ref_nfe = y, self.nfe
        return y

    def _check(self):
        if self.next_t >= 56 or self.nfe >= self.budget:
            raise Stop
        if self.restart_rule and self.nfe - self.ref_nfe >= 1000 * self.d:
            raise Restart

    def __call__(self, x):
        t0 = perf_counter_ns()
        y = self._one(x)
        self.t_obj += perf_counter_ns() - t0
        self._check()
        return y

    def batch(self, X):
        t0 = perf_counter_ns()
        out = np.empty((len(X), 1))
        try:
            for i, x in enumerate(X):
                out[i, 0] = self._one(x)
                if self.next_t >= 56 or self.nfe >= self.budget:
                    raise Stop
        finally:
            self.t_obj += perf_counter_ns() - t0
        self._check()
        return out


def run_scipy_de(obj, d, rng):
    from scipy.optimize import differential_evolution
    while True:
        try:
            differential_evolution(obj, [(-5.0, 5.0)] * d, strategy="rand1bin", maxiter=10 ** 9, popsize=10, tol=1e-12,
                                   atol=0.0, mutation=0.5, recombination=0.9, rng=np.random.default_rng(int(rng.integers(2 ** 31))),
                                   polish=False, init="random", updating="deferred")
        except Restart:
            pass
        obj.new_run()


def run_pycma(obj, d, rng):
    import cma
    r = 0
    while True:
        lam = (4 + int(3.0 * np.log(d))) << min(r, 8)
        es = cma.CMAEvolutionStrategy(rng.uniform(-4.0, 4.0, d), 2.0,
                                      {"popsize": lam, "verbose": -9, "seed": int(rng.integers(1, 2 ** 31 - 1))})
        while not es.stop():
            X = es.ask()
            es.tell(X, [obj(x) for x in X])
        r += 1
        obj.new_run()


def run_pymoo_pso(obj, d, rng):
    from pymoo.algorithms.soo.nonconvex.pso import PSO
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    class P(Problem):
        def __init__(self):
            super().__init__(n_var=d, n_obj=1, xl=-5.0, xu=5.0)

        def _evaluate(self, X, out, *args, **kwargs):
            out["F"] = obj.batch(X)

    while True:
        try:
            minimize(P(), PSO(pop_size=40, w=0.7298, c1=1.49618, c2=1.49618, adaptive=False, initial_velocity="random",
                              max_velocity_rate=1.0, pertube_best=False),
                     ("n_eval", 10 ** 9), seed=int(rng.integers(1, 2 ** 31 - 1)), verbose=False)
        except Restart:
            pass
        obj.new_run()


def hv_hits(F, ideal, nadir, hv_ref):
    """Evaluation counts at which COCO's hypervolume indicator reaches each target (same rule as bench_mo.c)."""
    ax, ay, hv, pen, nxt, hits = [], [], 0.0, float("inf"), 0, []
    s0, s1 = 1.0 / (nadir[0] - ideal[0]), 1.0 / (nadir[1] - ideal[1])
    for n, (y0, y1) in enumerate(F, start=1):
        a, b = max(0.0, (y0 - ideal[0]) * s0), max(0.0, (y1 - ideal[1]) * s1)
        if a < 1.0 and b < 1.0:
            i = bisect.bisect_left(ax, a)
            if not (i > 0 and ay[i - 1] <= b) and not (i < len(ax) and ax[i] == a and ay[i] <= b):
                j, xcur, h = i, a, (ay[i - 1] if i > 0 else 1.0)
                while j < len(ax) and ay[j] >= b:
                    hv += (ax[j] - xcur) * (h - b)
                    xcur, h = ax[j], ay[j]
                    j += 1
                hv += ((ax[j] if j < len(ax) else 1.0) - xcur) * (h - b)
                ax[i:j] = [a]
                ay[i:j] = [b]
        elif hv <= 0.0:
            d0, d1 = a - 1.0, b - 1.0
            pen = min(pen, (d0 * d0 + d1 * d1) ** 0.5 if d0 > 0.0 and d1 > 0.0 else (d0 if d0 > 0.0 else d1))
        v = hv_ref - hv if hv > 0.0 else hv_ref + pen
        while nxt < 51 and v <= MO_TARGETS[nxt]:
            hits.append((nxt, n))
            nxt += 1
    return hits, (hv_ref - hv if hv > 0.0 else hv_ref + pen)


def trial_mo(problem, d, budget, seed, info):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.optimize import minimize
    F = np.empty((budget + 200, 2))
    state = {"n": 0, "t": 0}

    class P(Problem):
        def __init__(self):
            super().__init__(n_var=d, n_obj=2, xl=np.asarray(problem.lower_bounds), xu=np.asarray(problem.upper_bounds))

        def _evaluate(self, X, out, *args, **kwargs):
            t0 = perf_counter_ns()
            n = state["n"]
            for i, x in enumerate(X):
                F[n + i] = problem(x)
            state["n"] = n + len(X)
            out["F"] = F[n:n + len(X)].copy()
            state["t"] += perf_counter_ns() - t0

    t0 = perf_counter_ns()
    minimize(P(), NSGA2(pop_size=100, crossover=SBX(prob=0.9, eta=20), mutation=PM(prob=1.0, eta=20), eliminate_duplicates=False),
             ("n_eval", budget), seed=seed, verbose=False)
    wall = perf_counter_ns() - t0
    n = min(state["n"], budget)
    hits, final = hv_hits(F[:n], info[0:2], info[2:4], info[4])
    return hits, {"nfe": state["n"], "runs": 1, "wall_s": wall * 1e-9, "eval_s": state["t"] * 1e-9, "final": final}


def trial(task):
    lib, repo, d, f, inst = task
    import cocoex
    suite_name, lib_id = LIBS[lib]
    suite = cocoex.Suite(suite_name, "instances: 1-15", "")
    problem = suite.get_problem_by_function_dimension_instance(f, d, inst)
    budget = 10000 * d
    seed = ((1000003 * lib_id + 10007 * f + 101 * d) * 1000003 + inst) % (2 ** 31 - 1)
    if suite_name == "bbob-biobj":
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "info.csv")
            subprocess.run([os.path.join(repo, "build", "bench_mo"), "info", "--dim", str(d), "--fun", str(f), "--inst", str(inst),
                            "--out", path], check=True)
            info = [float(v) for v in open(path).read().splitlines()[1].split(",")[3:]]
        hits, row = trial_mo(problem, d, budget, seed, info)
    else:
        rng = np.random.default_rng(seed)
        if lib == "scipy_de":                      # imports are not part of a trial's time
            import scipy.optimize  # noqa: F401
        elif lib == "pycma":
            import cma  # noqa: F401
        else:
            import pymoo.algorithms.soo.nonconvex.pso  # noqa: F401
            import pymoo.optimize  # noqa: F401
        obj = Objective(problem, problem._best_value, d, budget, restart_rule=lib in ("scipy_de", "pymoo_pso"))
        t0 = perf_counter_ns()
        try:
            {"scipy_de": run_scipy_de, "pycma": run_pycma, "pymoo_pso": run_pymoo_pso}[lib](obj, d, rng)
        except Stop:
            pass
        wall = perf_counter_ns() - t0
        hits = obj.hits
        row = {"nfe": obj.nfe, "runs": obj.runs, "wall_s": wall * 1e-9, "eval_s": obj.t_obj * 1e-9, "final": obj.best}
    row.update(lib=lib, fun=f, dim=d, inst=inst,
               alg_ns_per_eval=1e9 * (row["wall_s"] - row["eval_s"]) / row["nfe"], eval_ns_per_call=1e9 * row["eval_s"] / row["nfe"])
    return [(lib, f, d, inst, k, n) for k, n in hits], row


def bind(queue):
    if queue is not None:
        os.sched_setaffinity(0, {queue.get()})


def span(text):
    lo, _, hi = text.partition("-")
    return int(lo), int(hi or lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True, choices=sorted(LIBS))
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dims", default="")
    ap.add_argument("--funs", default="")
    ap.add_argument("--insts", default="1-5")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cpus", default="")
    a = ap.parse_args()
    mo = LIBS[a.lib][0] == "bbob-biobj"
    dims = [int(x) for x in a.dims.split(",")] if a.dims else ([5, 10] if mo else [5, 10, 20])
    f_lo, f_hi = span(a.funs) if a.funs else ((1, 55) if mo else (1, 24))
    i_lo, i_hi = span(a.insts)
    repo = os.path.abspath(a.repo)
    tasks = [(a.lib, repo, d, f, i) for d in dims for f in range(f_lo, f_hi + 1) for i in range(i_lo, i_hi + 1)]
    cpus = [int(x) for x in a.cpus.split(",")] if a.cpus else []
    queue = None
    if cpus:
        queue = mp.Queue()
        for c in cpus[:a.workers]:
            queue.put(c)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    hits, rows = [], []
    with cf.ProcessPoolExecutor(max_workers=a.workers, initializer=bind, initargs=(queue,)) as ex:
        for h, r in ex.map(trial, tasks, chunksize=1):
            hits += h
            rows.append(r)
    with open(os.path.join(a.out, f"{a.lib}_hits.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lib", "fun", "dim", "inst", "tidx", "nfe"])
        w.writerows(hits)
    cols = ["lib", "fun", "dim", "inst", "nfe", "runs", "wall_s", "eval_s", "alg_ns_per_eval", "eval_ns_per_call", "final"]
    with open(os.path.join(a.out, f"{a.lib}_trials.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{a.lib}: {len(rows)} trials in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
