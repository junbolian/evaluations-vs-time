"""Main experiment of the benchmarking study.

Every (dimension, function, instance) block runs the five algorithms back to
back in a random order, so that slow changes in machine speed affect all
algorithms of a block alike. Blocks are processed in a random order by two
worker processes (one per core of the test machine).

usage: python3 -I run_main.py <repo_dir> <out_dir> [n_workers]
"""
import concurrent.futures as cf
import json
import os
import platform
import random
import subprocess
import sys
import time

ALGS = ["pso", "de", "lshade", "cmaes", "sde"]
DIMS = [5, 10, 20]
FUNS = range(1, 25)
INSTS = range(1, 16)
US_PER_EVAL = 5.0            # time budget T = FE budget x 5 microseconds


def time_budget(d):
    return 1e4 * d * US_PER_EVAL * 1e-6


def run_block(args):
    repo, out, d, f, i, order = args
    rec = []
    for a in order:
        path = os.path.join(out, f"d{d:02d}", f"{a}_f{f:02d}_i{i:02d}.csv")
        t0 = time.time()
        r = subprocess.run([os.path.join(repo, "build", "bench"), "run", "--alg", a, "--dim", str(d),
                            "--out", path, "--funs", str(f), "--inst", str(i),
                            "--mode", "main", "--T", repr(time_budget(d))],
                           capture_output=True, text=True)
        rec.append((a, r.returncode, round(time.time() - t0, 3), r.stderr[-200:]))
    return d, f, i, rec


def main():
    repo, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    rng = random.Random(20261220)
    blocks = []
    for d in DIMS:
        os.makedirs(os.path.join(out, f"d{d:02d}"), exist_ok=True)
        for f in FUNS:
            for i in INSTS:
                order = ALGS[:]
                rng.shuffle(order)
                blocks.append((repo, out, d, f, i, order))
    rng.shuffle(blocks)
    manifest = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "workers": nw, "dims": DIMS, "functions": list(FUNS), "instances": list(INSTS),
        "algorithms": ALGS, "fe_budget": {d: int(1e4 * d) for d in DIMS},
        "time_budget_s": {d: time_budget(d) for d in DIMS}, "mode": "main",
        "block_order_seed": 20261220, "platform": platform.platform(),
        "python": platform.python_version(),
    }
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    log = open(os.path.join(out, "progress.log"), "w")
    t_start, done, failures = time.time(), 0, 0
    with cf.ProcessPoolExecutor(max_workers=nw) as ex:
        for d, f, i, rec in ex.map(run_block, blocks, chunksize=1):
            done += 1
            bad = [r for r in rec if r[1] != 0]
            failures += len(bad)
            log.write(f"{time.time() - t_start:9.1f} s  block {done:4d}/{len(blocks)}  d={d} f={f} i={i}  "
                      + " ".join(f"{a}:{s}" for a, _, s, _ in rec)
                      + ("  FAIL " + repr(bad) if bad else "") + "\n")
            log.flush()
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    manifest["elapsed_s"] = round(time.time() - t_start, 1)
    manifest["failed_trials"] = failures
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"finished {done} blocks in {manifest['elapsed_s']} s, failed trials: {failures}")


if __name__ == "__main__":
    main()
