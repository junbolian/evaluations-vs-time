# When do rankings by evaluations and by time agree?

Code, event logs, and analysis scripts for

> Junbo Jacob Lian, Yujun Zhang, and Rui Zhong. *When Do Rankings by Evaluations and by Time Agree? A Cost Model for Benchmarking Metaheuristics.* arXiv:2509.08986, 2026.

Metaheuristics are usually compared at equal numbers of function evaluations. This leaves out the time an algorithm spends between evaluations. The study measures that time inside the runs and models the wall-clock time of a trial as algorithm time plus evaluation time. When every evaluation costs c seconds, the expected running time to a target is O + cN, where N is the expected running time in evaluations and O the expected algorithm time. The pairs (N, O) give the ranking of the algorithms at every evaluation cost, a break-even cost for every pair of algorithms, and the set of algorithms that are fastest at some cost.

The experiments cover

* five single-objective algorithms in C (PSO, DE, L-SHADE, IPOP-CMA-ES, and S-DE, a DE variant with surrogate pre-screening) on the 24 bbob functions of COCO in dimensions 5, 10, and 20;
* three multiobjective algorithms in C (NSGA-II, MOEA/D, SMS-EMOA) on the 55 bbob-biobj functions in dimensions 5 and 10;
* two machines, and two optimization levels of the compiler on the second machine;
* four Python implementations of the same algorithms (SciPy DE, pycma, pymoo PSO, pymoo NSGA-II).

Every trial runs until it has used both an evaluation budget of 10^4 d evaluations and a wall-clock budget of 5 microseconds per evaluation of that budget, so the comparison at equal evaluations and the comparison at equal time come from the same trials.

![ECDFs over evaluations and over wall-clock time](docs/fig_ecdf.png)

*Figure 1 of the paper. Share of the 51 targets reached over all trials of each algorithm, over evaluations (top) and over wall-clock time (bottom).*

![Rankings as a function of the evaluation cost](docs/fig_cost.png)

*Figure 2 of the paper. (a) Expected running time O + cN of five algorithms on one function and target. (b) The same algorithms as points (N, O). (c) Break-even costs of S-DE against DE. (d to h) Share of function-target pairs on which each algorithm is fastest, as a function of the evaluation cost.*

![Machines, compiler levels, and Python implementations](docs/fig_platforms.png)

*Figure 3 of the paper. (a) Algorithm time and evaluation cost on machine 2 relative to machine 1. (b) Times compiled at -O2 relative to -O3. (c) Algorithm time per evaluation of the C and the Python implementations.*

## Requirements

* Linux with gcc (the experiments used gcc 13.3).
* Python 3.10 or later with numpy, pandas 2.2 or later, and matplotlib for the analysis.
* For the Python implementations only: scipy, cma, pymoo, and coco-experiment.
* For `analysis/coco_archive_check.py` only: cocopp and network access.

## Reproduce the tables, figures, and statistics from the logs

```sh
python3 -I analysis/make_paper_results.py
```

On first use, the script unpacks `data/logs_machine1.tar.gz` and `data/logs_machine2.tar.gz` into `data/`. It then reads the logs and writes to `results/` in about two minutes:

| File | Content |
| --- | --- |
| `table_algorithm_time.csv`, `ext_algorithm_time.csv` | algorithm time per evaluation (Table 2) |
| `table_targets_reached.csv`, `ext_targets_reached.csv`, `ext_paired_contrasts.csv` | targets reached within each budget (Table 3) and paired differences |
| `ext_kappa.csv`, `ext_transfer.csv`, `ext_same_paths.csv` | ratios between machines and between compiler levels, and agreement of rankings across them (Section 4.4) |
| `ext_python_libraries.csv`, `ext_python_rankings.csv`, `ext_python_evaluations_check.csv` | Python implementations (Table 4) |
| `table_noise_and_validation.csv`, `workload_algorithm_time_ratio.csv`, `ext_noise_machine2.csv` | timing noise and test of the cost model (Table 5) |
| `table_break_even_pairs.csv`, `ext_break_even_pairs.csv` | break-even costs and reversals for every pair of algorithms (Table C.1) |
| `ext_efficient_sets.csv`, `ext_efficient_set_sizes.csv` | algorithms that are fastest at some evaluation cost |
| `table_runs_per_trial.csv` | runs started per trial (Table C.2) |
| `ext_time_budget_sensitivity.csv` | targets reached with half and a fifth of the time budget |
| `ert_N_O.csv` | N and O for every single-objective algorithm, dimension, function, and target on machine 1 |
| `statistics.json`, `statistics_extended.json` | the other numbers quoted in the text |
| `fig_ecdf.pdf`, `fig_cost.pdf`, `fig_platforms.pdf` | Figures 1 to 3 |

`results/coco_archive_check.csv` compares the evaluation counts of our IPOP-CMA-ES with the data set of Ros (2010) in the COCO archive. `python3 -I analysis/coco_archive_check.py` downloads the archived data sets and writes it again.

## Rerun the experiments

```sh
sh build.sh                                   # build/bench and build/bench_mo at -O3 -march=native

# single-objective trials (5,400) and bi-objective trials (4,950), one worker per listed CPU
python3 -I scripts/run_trials.py --repo . --out new_data/main --suite so --workers 6 --cpus 1,5,9,13,17,21
python3 -I scripts/run_trials.py --repo . --out new_data/mo   --suite mo --workers 6 --cpus 1,5,9,13,17,21

# a second build at another optimization level
TF_OPT="-O2 -march=native" TF_BUILD=build_O2 sh build.sh
python3 -I scripts/run_trials.py --repo . --out new_data/main_O2 --suite so --build build_O2 --workers 6 --cpus 1,5,9,13,17,21

# Python implementations, instances 1 to 5
for lib in scipy_de pycma pymoo_pso pymoo_nsga2; do
  python3 scripts/py_reference.py --lib $lib --repo . --out new_data/python --workers 6 --cpus 1,5,9,13,17,21
done

# replays of single trials, one process at a time, and replays with extra work in every evaluation
python3 -I scripts/run_solo.py . new_data/solo repeat
python3 -I scripts/run_solo.py . new_data/solo validate
```

With six workers, the three sets of C trials took 6, 11, and 7 minutes on machine 2. On machine 1, the single-objective trials ran with `scripts/run_main.py` on two cores in about 20 minutes. Wall-clock results depend on the machine. The evaluation counts depend on the seeds and, through floating-point rounding, on the instruction set that `-march=native` selects: the two machines of the study evaluated identical points in 73% of the bbob trials and 98% of the bbob-biobj trials. The headers of `src/bench.c` and `src/bench_mo.c` describe all commands and options.

## Layout

| Path | Content |
| --- | --- |
| `src/bench.c` | single-objective driver: trials, budgets, targets, timing of evaluations inside the runs, reference loop, added workloads |
| `src/algs.c` | PSO, DE, S-DE (DE with a cubic radial basis function surrogate), L-SHADE |
| `src/cma_run.c` | IPOP-CMA-ES on top of the reference C implementation of CMA-ES |
| `src/bench_mo.c`, `src/mo.h` | bi-objective driver: timed pass, second pass for the hypervolume indicator, targets |
| `src/algs_mo.c` | NSGA-II, MOEA/D, SMS-EMOA |
| `src/coco_ext.c` | COCO compiled with accessors for the ideal point, the nadir point, and the reference hypervolume |
| `src/common.h` | trial context, event records, random numbers (xoshiro256** seeded by splitmix64), restart rule |
| `third_party/coco` | C code of the test functions from coco-experiment 2.8.4 |
| `third_party/c-cmaes` | c-cmaes at commit 4450d3d, with the change listed in `PATCHES.md` |
| `scripts/run_trials.py`, `scripts/run_main.py`, `scripts/run_solo.py` | runners of the timed trials and of the replays |
| `scripts/py_reference.py` | trials of the Python implementations |
| `analysis/` | log parser (`tfdata.py`), analysis functions (`tfanalysis.py`, `tfinference.py`, `tfextended.py`), figures (`extended_results.py`), reproduction script |
| `data/logs_machine1.tar.gz` | machine 1: `main` (bbob), `mo` (bbob-biobj), `solo` (replays), `calib` (isolated evaluation costs and reference loop) |
| `data/logs_machine2.tar.gz` | machine 2: `machine2/main`, `machine2/mo`, `machine2/main_O2`, `machine2/python`, `machine2/noise`, and `machine2/machine.txt` |
| `data/machine.txt` | processor, caches, kernel, compiler, and library versions of machine 1 |

## Event logs

Every trial writes one CSV file with the columns `alg,fun,dim,inst,kind,tidx,restart,nfe,wall,cpu,best`, where `wall` and `cpu` are wall-clock and thread processor seconds since the start of the trial and `restart` is the index of the current run. The kinds of events are

* `H`: target `tidx` first reached. On bbob, the target value is 10^(3 - tidx/5), and `tidx` 5 to 55 are the 51 COCO targets 10^2 to 10^-8. On bbob-biobj, target `tidx` is the indicator value 10^(-tidx/10) for `tidx` 0 to 50;
* `F`: evaluation budget reached; `T`: time budget reached; `R`: end of one run; `E`: end of the trial;
* `S`: timing of evaluations inside the run after discarding interruptions (`nfe` retained samples, `wall` their summed time, `cpu` the cost of one clock read);
* `Q`: the same timing before discarding (`nfe` all samples, `wall` their summed time, `cpu` the median sample);
* `P`: duration of the reference loop before (`tidx` 0) and after (`tidx` 1) the trial;
* `V` (bi-objective trials): agreement of the timed pass and the indicator pass in the number of evaluations and in the sum of all objective values.

## Notes

* A single-objective trial can be replayed with another budget or with extra work in every evaluation, and on the same machine it evaluates the same points in the same order. `analysis/make_paper_results.py` asserts this for every matched target of the replays.
* A bi-objective trial is executed twice with the same seed. The first pass is timed and computes no indicator. The second pass maintains the archive of nondominated points and records the evaluation count at which each target is reached, so the cost of the hypervolume indicator does not enter a measured time.
* S-DE was constructed for this study as an algorithm that saves evaluations at a high cost in algorithm time. pymoo PSO differs from the C implementation in its update rules and serves as a measurement of algorithm time only.

## Third-party code

`third_party/coco` is distributed under the 3-clause BSD license and `third_party/c-cmaes` under the licenses listed in its `LICENSE` file.

## Citation

```bibtex
@misc{Lian2025EvaluationsTime,
  title         = {When Do Rankings by Evaluations and by Time Agree? {A} Cost Model for Benchmarking Metaheuristics},
  author        = {Lian, Junbo Jacob and Zhang, Yujun and Zhong, Rui},
  year          = {2025},
  eprint        = {2509.08986},
  archivePrefix = {arXiv},
  primaryClass  = {cs.NE},
  doi           = {10.48550/arXiv.2509.08986}
}
```
