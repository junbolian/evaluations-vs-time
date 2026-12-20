"""Run the timed trials of the study.

Every (dimension, function, instance) block runs all algorithms of a suite
back to back in a random order, so that slow changes in machine speed affect
the algorithms of a block alike. Blocks are processed in a random order by
worker processes, each bound to one logical CPU when --cpus is given.

usage:
  python3 -I run_trials.py --repo DIR --out DIR --suite so|mo
                           [--workers N] [--cpus 2,8,14] [--build build]
                           [--dims 5,10,20] [--funs 1-24] [--insts 1-15] [--resume]

  so : bbob, algorithms pso de lshade cmaes sde, 24 functions, dimensions 5 10 20
  mo : bbob-biobj, algorithms nsga2 moead smsemoa, 55 functions, dimensions 5 10
The time budget of a trial is 5 microseconds times the evaluation budget 1e4*d.
--resume skips the blocks whose log files are complete and appends to progress.log.
"""
import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import platform
import random
import subprocess
import time

SUITES = {
    "so": {"algs": ["pso", "de", "lshade", "cmaes", "sde"], "dims": [5, 10, 20], "funs": (1, 24), "bench": "bench"},
    "mo": {"algs": ["nsga2", "moead", "smsemoa"], "dims": [5, 10], "funs": (1, 55), "bench": "bench_mo"},
}
US_PER_EVAL = 5.0
SEED = 20261220


def time_budget(d):
    return 1e4 * d * US_PER_EVAL * 1e-6


def bind(queue):
    if queue is not None:
        os.sched_setaffinity(0, {queue.get()})


def run_block(args):
    exe, suite, out, d, f, i, order = args
    rec = []
    for a in order:
        path = os.path.join(out, f"d{d:02d}", f"{a}_f{f:02d}_i{i:02d}.csv")
        cmd = [exe, "run", "--alg", a, "--dim", str(d), "--out", path, "--mode", "main", "--T", repr(time_budget(d))]
        cmd += ["--funs", str(f), "--inst", str(i)] if suite == "so" else ["--fun", str(f), "--inst", str(i)]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        rec.append((a, r.returncode, round(time.time() - t0, 3), r.stderr[-200:]))
    return d, f, i, rec


def complete(path):
    """A trial log is complete when its last line is the last event the driver writes."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 400))
            last = fh.read().decode().strip().splitlines()[-1].split(",")
    except (OSError, IndexError):
        return False
    return len(last) == 11 and (last[4] == "V" or (last[4] == "P" and last[5] == "1"))


def span(text):
    lo, _, hi = text.partition("-")
    return int(lo), int(hi or lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite", required=True, choices=sorted(SUITES))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cpus", default="")
    ap.add_argument("--build", default="build")
    ap.add_argument("--dims", default="")
    ap.add_argument("--funs", default="")
    ap.add_argument("--insts", default="1-15")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = SUITES[a.suite]
    repo, out = os.path.abspath(a.repo), os.path.abspath(a.out)
    exe = os.path.join(repo, a.build, cfg["bench"])
    dims = [int(x) for x in a.dims.split(",")] if a.dims else cfg["dims"]
    f_lo, f_hi = span(a.funs) if a.funs else cfg["funs"]
    i_lo, i_hi = span(a.insts)
    cpus = [int(x) for x in a.cpus.split(",")] if a.cpus else []
    if cpus and len(cpus) < a.workers:
        raise SystemExit("--cpus needs at least one CPU per worker")
    rng = random.Random(SEED)
    blocks = []
    for d in dims:
        os.makedirs(os.path.join(out, f"d{d:02d}"), exist_ok=True)
        for f in range(f_lo, f_hi + 1):
            for i in range(i_lo, i_hi + 1):
                order = cfg["algs"][:]
                rng.shuffle(order)
                blocks.append((exe, a.suite, out, d, f, i, order))
    rng.shuffle(blocks)
    n_all = len(blocks)
    if a.resume:
        blocks = [b for b in blocks
                  if not all(complete(os.path.join(out, f"d{b[3]:02d}", f"{alg}_f{b[4]:02d}_i{b[5]:02d}.csv")) for alg in cfg["algs"])]
    manifest = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "suite": a.suite, "executable": os.path.relpath(exe, repo),
        "workers": a.workers, "cpus": cpus[:a.workers], "dims": dims, "functions": [f_lo, f_hi], "instances": [i_lo, i_hi],
        "algorithms": cfg["algs"], "fe_budget": {d: int(1e4 * d) for d in dims},
        "time_budget_s": {d: time_budget(d) for d in dims}, "block_order_seed": SEED,
        "platform": platform.platform(), "python": platform.python_version(),
    }
    if a.resume and os.path.exists(os.path.join(out, "manifest.json")):
        with open(os.path.join(out, "manifest.json")) as fh:
            first = json.load(fh)
        manifest["started"] = first.get("started", manifest["started"])
        manifest["resumed"] = first.get("resumed", []) + [{"at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "blocks_left": len(blocks)}]
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    queue = None
    if cpus:
        queue = mp.Queue()
        for c in cpus[:a.workers]:
            queue.put(c)
    log = open(os.path.join(out, "progress.log"), "a" if a.resume else "w")
    t_start, done, failures = time.time(), n_all - len(blocks), 0
    with cf.ProcessPoolExecutor(max_workers=a.workers, initializer=bind, initargs=(queue,)) as ex:
        for d, f, i, rec in ex.map(run_block, blocks, chunksize=1):
            done += 1
            bad = [r for r in rec if r[1] != 0]
            failures += len(bad)
            log.write(f"{time.time() - t_start:9.1f} s  block {done:4d}/{n_all}  d={d} f={f} i={i}  "
                      + " ".join(f"{alg}:{s}" for alg, _, s, _ in rec)
                      + ("  FAIL " + repr(bad) if bad else "") + "\n")
            log.flush()
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    manifest["elapsed_s"] = round(time.time() - t_start, 1)
    manifest["failed_trials"] = failures
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"finished {len(blocks)} blocks in {manifest['elapsed_s']} s, failed trials: {failures}")


if __name__ == "__main__":
    main()
