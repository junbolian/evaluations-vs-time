/* mo.h -- shared definitions for the bi-objective part of the study. */
#ifndef TF_MO_H
#define TF_MO_H
#include "common.h"

typedef struct {
  void *prob;                 /* coco_problem_t* (bbob-biobj) */
  int d;
  const double *lo, *hi;      /* search box of the problem */
  long nfe;                   /* evaluations so far */
  long nfe_budget;            /* evaluation budget, 1e4*d */
  long nfe_stop;              /* indicator pass: stop after this many evaluations */
  double t0, T;               /* trial start (wall clock), time budget in seconds */
  int timed;                  /* 1: timed pass, 0: indicator pass */
  int need_time;              /* 1: stop needs t >= T and nfe >= budget */
  int fe_done, t_done;
  int stop;                   /* set by evaluate_mo(); algorithms must return */
  double chk;                 /* running sum of all objective values (replay check) */
  long samp_n; double samp_sum;
} moctx_t;

void evaluate_mo(moctx_t *c, const double *x, double *y);

/* algorithms: one run each; they return when c->stop is set */
void run_nsga2(moctx_t *c, rng_t *g);
void run_moead(moctx_t *c, rng_t *g);
void run_smsemoa(moctx_t *c, rng_t *g);

#endif
