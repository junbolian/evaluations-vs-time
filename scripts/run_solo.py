"""Single-process experiments of the benchmarking study.

  repeat    identical trials (same seeds, FE mode, full FE budget) run twice,
            one process at a time; together with the main experiment (two
            concurrent processes) they measure timing noise.
  validate  the same trials with extra work injected after every evaluation
            (rep:K repeats the evaluation K more times, stream:B walks a buffer
            of B bytes), on a reduced FE budget; their wall-clock times are
            predicted from the repeat runs with the additive cost model.

usage: python3 -I run_solo.py <repo_dir> <out_dir> repeat|validate
"""
import json
import os
import random
import subprocess
import sys
import time

ALGS = ["pso", "de", "lshade", "cmaes", "sde"]
DIMS = [10, 20]
FUNS = [1, 8, 10, 15, 21]
INSTS = [1, 2]
WORKLOADS = [("rep16", "rep:16", 2000, FUNS), ("stream", "stream:2621440", 1000, [1, 15, 21])]


def bench(repo, args):
    # runs use the binary of the main experiment; the workload calibration (calibw with
    # reference-loop probes) uses a separate binary so that build/bench stays unchanged
    exe = "bench_cal" if args[0] == "calibw" else "bench"
    r = subprocess.run([os.path.join(repo, "build", exe)] + args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(" ".join(args) + "\n" + r.stderr)


def blocks(funs, seed):
    rng = random.Random(seed)
    out = []
    for d in DIMS:
        for f in funs:
            for i in INSTS:
                order = ALGS[:]
                rng.shuffle(order)
                out.append((d, f, i, order))
    rng.shuffle(out)
    return out


def main():
    repo, out, what = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
    t_start = time.time()
    log = {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "what": what}
    if what == "repeat":
        for rep in (1, 2):
            for d, f, i, order in blocks(FUNS, 100 + rep):
                os.makedirs(os.path.join(out, f"rep{rep}", f"d{d:02d}"), exist_ok=True)
                for a in order:
                    bench(repo, ["run", "--alg", a, "--dim", str(d), "--funs", str(f), "--inst", str(i), "--mode", "fe",
                                 "--out", os.path.join(out, f"rep{rep}", f"d{d:02d}", f"{a}_f{f:02d}_i{i:02d}.csv")])
            log[f"rep{rep}_done_s"] = round(time.time() - t_start, 1)
            print(f"repeat {rep} done after {log[f'rep{rep}_done_s']} s", flush=True)
    elif what == "validate":
        cal = os.path.join(out, "calibw.csv")
        with open(cal, "w") as fh:
            fh.write("fun,dim,work_kind,work_arg,ns_median,ns_min,probe0_s,probe1_s\n")
        for name, spec, mult, funs in WORKLOADS:
            for d in DIMS:
                for f in funs:
                    bench(repo, ["calibw", "--dim", str(d), "--fun", str(f), "--work", spec, "--out", cal])
            for d, f, i, order in blocks(funs, 200 + len(name)):
                os.makedirs(os.path.join(out, name, f"d{d:02d}"), exist_ok=True)
                for a in order:
                    bench(repo, ["run", "--alg", a, "--dim", str(d), "--funs", str(f), "--inst", str(i), "--mode", "fe",
                                 "--budget", str(mult * d), "--work", spec,
                                 "--out", os.path.join(out, name, f"d{d:02d}", f"{a}_f{f:02d}_i{i:02d}.csv")])
            for d in DIMS:
                for f in funs:
                    bench(repo, ["calibw", "--dim", str(d), "--fun", str(f), "--work", spec, "--out", cal])
            log[f"{name}_done_s"] = round(time.time() - t_start, 1)
            print(f"{name} done after {log[f'{name}_done_s']} s", flush=True)
    else:
        raise SystemExit("unknown experiment " + what)
    log["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    with open(os.path.join(out, f"manifest_{what}.json"), "w") as fh:
        json.dump(log, fh, indent=1)


if __name__ == "__main__":
    main()
