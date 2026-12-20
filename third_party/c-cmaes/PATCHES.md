# Changes to the reference c-cmaes sources

Source: https://github.com/CMA-ES/c-cmaes, commit 4450d3deccf2aacb6aa955d8216cfc4461699c60 (20 Feb 2026).
Files copied unchanged except for one edit in `cmaes.c`:

* `ERRORMESSAGE()` no longer opens, appends to and closes `errcmaes.err` for every
  warning. It increments the counter `cmaes_message_count` instead. The original
  behaviour performs file I/O inside the optimisation loop whenever the population
  has equal function values (plateaus, convergence), which would be timed as
  algorithm overhead.

Two further settings are changed at run time in `src/cma_run.c`, without editing the
library: the parameter-file name is set to "non" (stops `cmaes_init_final()` from
writing `actparcmaes.par` at every restart), and `updateCmode.maxtime = 1` (switches
off the rule that skips eigendecompositions according to measured CPU time, so that
the search path depends on the seed only).
