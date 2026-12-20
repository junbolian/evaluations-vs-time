/* bench.c -- driver for the single-objective part of the study (COCO bbob).
 *
 *   bench run    --alg A --dim D --out FILE [--funs a-b] [--inst a-b]
 *                [--mode main|fe] [--T seconds] [--budget N] [--work SPEC]
 *   bench calib  --dim D --out FILE
 *   bench calibw --dim D --fun F --work SPEC --out FILE
 *
 * A trial is a sequence of independent runs of algorithm A (pso, de, lshade,
 * cmaes, sde) on one problem instance; a new run starts whenever the previous
 * one stops by its own rule. A trial ends when the final target 1e-8 is hit or
 *   mode main : both the time budget T and the FE budget are used up,
 *   mode fe   : the FE budget is used up.
 * The FE budget defaults to 1e4*D. The search path depends on the seed only,
 * so two trials with the same (A, D, function, instance) evaluate the same
 * points in the same order whatever the mode, budget or workload.
 *
 * SPEC injects extra work after every evaluation (validation experiments):
 *   none          no extra work (default)
 *   spin:NS       busy-wait NS nanoseconds
 *   rep:K         evaluate the same point K more times
 *   stream:BYTES  read-modify-write one byte in every 64-byte line of a
 *                 buffer of BYTES bytes (evicts the caches when BYTES is large)
 * calib  measures the isolated cost of one evaluation per function/instance;
 * calibw measures the isolated cost of one call of the injected workload.     */
#include <stdio.h>
#include <string.h>
#include "common.h"
#include "coco.h"

extern double coco_problem_get_best_value(const coco_problem_t *problem);

/* ------------------------------------------------ injected workload */
enum { W_NONE = 0, W_SPIN, W_REP, W_STREAM };
static int work_kind = W_NONE;
static long work_arg = 0;
static unsigned char *work_buf = NULL;
volatile double work_sink = 0.0;

static int parse_work(const char *s) {
  if (!strcmp(s, "none")) { work_kind = W_NONE; return 0; }
  if (!strncmp(s, "spin:", 5)) { work_kind = W_SPIN; work_arg = atol(s + 5); return work_arg > 0 ? 0 : -1; }
  if (!strncmp(s, "rep:", 4)) { work_kind = W_REP; work_arg = atol(s + 4); return work_arg > 0 ? 0 : -1; }
  if (!strncmp(s, "stream:", 7)) {
    work_kind = W_STREAM; work_arg = atol(s + 7);
    if (work_arg < 64) return -1;
    work_buf = calloc((size_t)work_arg, 1);
    return work_buf ? 0 : -1;
  }
  return -1;
}

static inline void do_work(coco_problem_t *p, const double *x) {
  if (work_kind == W_SPIN) {
    const double t = now_wall() + 1e-9 * (double)work_arg;
    while (now_wall() < t) { }
  } else if (work_kind == W_REP) {
    double y;
    for (long k = 0; k < work_arg; k++) { coco_evaluate_function(p, x, &y); work_sink += y; }
  } else if (work_kind == W_STREAM) {
    for (long i = 0; i < work_arg; i += 64) work_buf[i]++;
  }
}

/* ------------------------------------------------ evaluation and events */
/* one evaluation in 2^(64-samp_shift) is timed in situ; TF_SAMPLE_SHIFT overrides (64: all) */
static int samp_shift = 59;
/* timed samples of the current trial; a sample longer than 4 x median + 1 us is
 * treated as a preemption of the process and left out of the trimmed mean    */
#define SAMP_CAP 65536
static double samp_buf[SAMP_CAP];
static long samp_cnt = 0;

static void push(ctx_t *c, char kind, int tidx, double w, double cp) {
  if (c->nev >= MAX_EVENTS) return;
  event_t *e = &c->ev[c->nev++];
  e->kind = kind; e->tidx = tidx; e->restart = c->restart; e->nfe = c->nfe;
  e->wall = w; e->cpu = cp; e->best = c->best;
}

double evaluate(ctx_t *c, const double *x) {
  double y;
  /* time one evaluation in 32, chosen by a hash of the evaluation index so that the
   * sample does not alias with population sizes; replays sample the same positions */
  if (samp_shift >= 64 || (((uint64_t)c->nfe * 0x9E3779B97F4A7C15ULL) >> samp_shift) == 0) {
    const double ta = now_wall();
    coco_evaluate_function((coco_problem_t *)c->prob, x, &y);
    if (work_kind != W_NONE) do_work((coco_problem_t *)c->prob, x);
    const double dt = now_wall() - ta;
    c->samp_sum += dt; c->samp_n++;
    if (samp_cnt < SAMP_CAP) samp_buf[samp_cnt++] = dt;
  } else {
    coco_evaluate_function((coco_problem_t *)c->prob, x, &y);
    if (work_kind != W_NONE) do_work((coco_problem_t *)c->prob, x);
  }
  c->nfe++;
  {
    const double df = y - c->fopt;
    if (df < c->best) {
      c->best = df;
      if (c->next_t < NT && df <= c->targets[c->next_t]) {
        const double w = now_wall() - c->t0, cp = now_cpu() - c->c0;
        while (c->next_t < NT && df <= c->targets[c->next_t]) { push(c, 'H', c->next_t, w, cp); c->next_t++; }
        if (c->next_t >= NT) c->stop = 1;
      }
    }
  }
  if (c->nfe == c->nfe_budget) { push(c, 'F', -1, now_wall() - c->t0, now_cpu() - c->c0); c->fe_done = 1; }
  if (c->need_time && !c->t_done && (c->nfe & 15) == 0) {
    const double w = now_wall() - c->t0;
    if (w >= c->T) { push(c, 'T', -1, w, now_cpu() - c->c0); c->t_done = 1; }
  }
  if (c->fe_done && (c->t_done || !c->need_time)) c->stop = 1;
  return y;
}

/* ------------------------------------------------ helpers */
static int dim_index(int d) {
  switch (d) { case 2: return 0; case 3: return 1; case 5: return 2; case 10: return 3; case 20: return 4; case 40: return 5; }
  return -1;
}
static void parse_range(const char *s, int *lo, int *hi) {
  const char *m = strchr(s, '-');
  *lo = atoi(s); *hi = m ? atoi(m + 1) : *lo;
}
static coco_problem_t *get_problem(coco_suite_t *suite, int fun, int d, int inst) {
  size_t pi = coco_suite_encode_problem_index(suite, (size_t)(fun - 1), (size_t)dim_index(d), (size_t)(inst - 1));
  coco_problem_t *p = coco_suite_get_problem(suite, pi);
  if ((int)coco_problem_get_dimension(p) != d) { fprintf(stderr, "dimension mismatch for %s\n", coco_problem_get_id(p)); exit(1); }
  return p;
}
static int cmp_dbl(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double median(double *v, int n) {
  qsort(v, (size_t)n, sizeof(double), cmp_dbl);
  return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* ------------------------------------------------ speed probe */
/* The reference loop of the CEC 2017 complexity procedure (T0 uses 1e6
 * iterations). A probe runs PROBE_ITERS iterations before and after every
 * trial; its duration tracks the momentary speed of the machine.          */
#define PROBE_ITERS 100000L
volatile double probe_sink = 0.0;
static void probe(double *wall, double *cpu, long iters) {
  double x, acc = 0.0, w0 = now_wall(), c0 = now_cpu();
  for (long i = 1; i <= iters; i++) {
    x = 0.55 + (double)i;
    x = x + x; x = x / 2.0; x = x * x; x = sqrt(x); x = log(x); x = exp(x); x = x / (x + 2.0);
    acc += x;
  }
  *wall = now_wall() - w0; *cpu = now_cpu() - c0;
  probe_sink += acc;
}
/* cost of one empty pair of clock reads, subtracted from in-situ samples */
static double clock_pair_cost(void) {
  double t[63];
  for (int k = 0; k < 63; k++) { const double a = now_wall(); t[k] = now_wall() - a; }
  return median(t, 63);
}

/* ------------------------------------------------ calibration */
static int calib(int d, const char *path) {
  coco_suite_t *suite = coco_suite("bbob", "instances: 1-15", "");
  FILE *fo = fopen(path, "w");
  const int M = 1024, REPS = 5; const long N = 10000;
  double *pts = malloc(sizeof(double) * M * d), t[5];
  rng_t g; rng_seed(&g, 12345);
  if (!fo) { perror(path); return 1; }
  fprintf(fo, "fun,dim,inst,id,ns_median,ns_min\n");
  for (int fun = 1; fun <= 24; fun++) for (int inst = 1; inst <= 15; inst++) {
    coco_problem_t *p = get_problem(suite, fun, d, inst);
    double y, acc = 0.0;
    for (int i = 0; i < M * d; i++) pts[i] = LO + (HI - LO) * rng_u(&g);
    for (int r = 0; r < REPS; r++) {
      double t0 = now_wall();
      for (long n = 0; n < N; n++) { coco_evaluate_function(p, pts + (n % M) * d, &y); acc += y; }
      t[r] = (now_wall() - t0) / (double)N * 1e9;
    }
    { double mn = t[0]; for (int r = 1; r < REPS; r++) if (t[r] < mn) mn = t[r];
      fprintf(fo, "%d,%d,%d,%s,%.3f,%.3f\n", fun, d, inst, coco_problem_get_id(p), median(t, REPS), mn); }
    if (acc != acc) fprintf(stderr, "nan in calibration f%d\n", fun);
    coco_problem_free(p);
  }
  fclose(fo); free(pts); coco_suite_free(suite);
  return 0;
}

static int t0cmd(const char *path) {
  FILE *fo = fopen(path, "w"); double t[11], c;
  if (!fo) { perror(path); return 1; }
  for (int r = 0; r < 11; r++) probe(&t[r], &c, 1000000L);
  fprintf(fo, "T0_median_s,T0_min_s\n");
  { double mn = t[0]; for (int r = 1; r < 11; r++) if (t[r] < mn) mn = t[r];
    fprintf(fo, "%.6f,%.6f\n", median(t, 11), mn); }
  fclose(fo); return 0;
}

static int calibw(int d, int fun, const char *path) {
  coco_suite_t *suite = coco_suite("bbob", "instances: 1-15", "");
  coco_problem_t *p = get_problem(suite, fun, d, 1);
  FILE *fo = fopen(path, "a");
  const int NP = 201, BATCH = 8;
  double *x = malloc(sizeof(double) * d), *t = malloc(sizeof(double) * NP), y;
  rng_t g; rng_seed(&g, 777);
  double pw0, pc0, pw1, pc1;
  if (!fo) { perror(path); return 1; }
  probe(&pw0, &pc0, PROBE_ITERS);
  for (int k = 0; k < NP; k++) {
    for (int j = 0; j < d; j++) x[j] = LO + (HI - LO) * rng_u(&g);
    coco_evaluate_function(p, x, &y);
    double t0 = now_wall();
    for (int b = 0; b < BATCH; b++) do_work(p, x);
    t[k] = (now_wall() - t0) / BATCH * 1e9;
  }
  probe(&pw1, &pc1, PROBE_ITERS);
  { double mn = t[0]; for (int k = 1; k < NP; k++) if (t[k] < mn) mn = t[k];
    fprintf(fo, "%d,%d,%d,%ld,%.3f,%.3f,%.9f,%.9f\n", fun, d, work_kind, work_arg, median(t, NP), mn, pw0, pw1); }
  fclose(fo); free(x); free(t); coco_problem_free(p); coco_suite_free(suite);
  return 0;
}

/* ------------------------------------------------ main */
int main(int argc, char **argv) {
  const char *cmd, *alg = NULL, *out = NULL, *mode = "main", *work = "none";
  int d = 0, f_lo = 1, f_hi = 24, i_lo = 1, i_hi = 15, fun = 1, alg_id = 0;
  double T = 0.0; long budget = 0;
  coco_set_log_level("warning");
  if (getenv("TF_SAMPLE_SHIFT")) samp_shift = atoi(getenv("TF_SAMPLE_SHIFT"));
  if (argc < 2) { fprintf(stderr, "usage: see the header of bench.c\n"); return 2; }
  cmd = argv[1];
  for (int k = 2; k + 1 < argc; k += 2) {
    const char *o = argv[k], *v = argv[k + 1];
    if (!strcmp(o, "--alg")) alg = v;
    else if (!strcmp(o, "--dim")) d = atoi(v);
    else if (!strcmp(o, "--out")) out = v;
    else if (!strcmp(o, "--funs")) parse_range(v, &f_lo, &f_hi);
    else if (!strcmp(o, "--inst")) parse_range(v, &i_lo, &i_hi);
    else if (!strcmp(o, "--fun")) fun = atoi(v);
    else if (!strcmp(o, "--mode")) mode = v;
    else if (!strcmp(o, "--T")) T = atof(v);
    else if (!strcmp(o, "--budget")) budget = atol(v);
    else if (!strcmp(o, "--work")) work = v;
    else { fprintf(stderr, "unknown option %s\n", o); return 2; }
  }
  if (dim_index(d) < 0 || !out) { fprintf(stderr, "need --dim in {2,3,5,10,20,40} and --out\n"); return 2; }
  if (parse_work(work)) { fprintf(stderr, "bad --work %s\n", work); return 2; }
  if (!strcmp(cmd, "calib")) return calib(d, out);
  if (!strcmp(cmd, "calibw")) return calibw(d, fun, out);
  if (!strcmp(cmd, "t0")) return t0cmd(out);
  if (strcmp(cmd, "run")) { fprintf(stderr, "unknown command %s\n", cmd); return 2; }

  if (!alg) { fprintf(stderr, "need --alg\n"); return 2; }
  if (!strcmp(alg, "pso")) alg_id = 1; else if (!strcmp(alg, "de")) alg_id = 2;
  else if (!strcmp(alg, "lshade")) alg_id = 3; else if (!strcmp(alg, "cmaes")) alg_id = 4;
  else if (!strcmp(alg, "sde")) alg_id = 5;
  else { fprintf(stderr, "unknown algorithm %s\n", alg); return 2; }
  if (budget <= 0) budget = 10000L * d;
  {
    const int need_time = strcmp(mode, "fe") != 0;
    coco_suite_t *suite = coco_suite("bbob", "instances: 1-15", "");
    FILE *fo = fopen(out, "w");
    ctx_t *c = malloc(sizeof(ctx_t));
    if (!fo) { perror(out); return 1; }
    if (need_time && !(T > 0.0)) { fprintf(stderr, "mode main needs --T > 0\n"); return 2; }
    fprintf(fo, "alg,fun,dim,inst,kind,tidx,restart,nfe,wall,cpu,best\n");
    for (int f = f_lo; f <= f_hi; f++) for (int inst = i_lo; inst <= i_hi; inst++) {
      coco_problem_t *p = get_problem(suite, f, d, inst);
      memset(c, 0, sizeof(ctx_t));
      c->prob = p; c->d = d; c->fopt = coco_problem_get_best_value(p);
      c->nfe_budget = budget; c->T = T; c->need_time = need_time;
      c->best = INFINITY;
      for (int k = 0; k < NT; k++) c->targets[k] = pow(10.0, 3.0 - k / 5.0);
      double pw0, pc0, pw1, pc1, clk = clock_pair_cost(), tabs;
      samp_cnt = 0;
      probe(&pw0, &pc0, PROBE_ITERS);
      c->t0 = now_wall(); c->c0 = now_cpu(); tabs = c->t0;
      for (int r = 0; !c->stop; r++) {
        rng_t g; uint64_t s = 1000003ULL * (uint64_t)alg_id + 10007ULL * (uint64_t)f + 101ULL * (uint64_t)d;
        s = s * 1000003ULL + (uint64_t)inst; s = s * 1000003ULL + (uint64_t)r;
        rng_seed(&g, s);
        c->restart = r;
        switch (alg_id) {
          case 1: run_pso(c, &g); break;
          case 2: run_de(c, &g); break;
          case 3: run_lshade(c, &g); break;
          case 4: run_cmaes(c, &g, r); break;
          case 5: run_sde(c, &g); break;
        }
        if (c->nev < MAX_EVENTS - 80) push(c, 'R', -1, now_wall() - c->t0, now_cpu() - c->c0);
      }
      push(c, 'E', -1, now_wall() - c->t0, now_cpu() - c->c0);
      probe(&pw1, &pc1, PROBE_ITERS);
      double smed = 0.0, skeep = 0.0; long nkeep = 0;
      if (samp_cnt > 0) {
        double *tmp = malloc(sizeof(double) * samp_cnt);
        memcpy(tmp, samp_buf, sizeof(double) * samp_cnt);
        smed = median(tmp, (int)samp_cnt);
        free(tmp);
        for (long k = 0; k < samp_cnt; k++) if (samp_buf[k] <= 4.0 * smed + 1e-6) { skeep += samp_buf[k]; nkeep++; }
      }
      /* S: nfe = kept timed evaluations, wall = their summed time, cpu = clock-pair cost, best = trial start (monotonic s)
       * Q: nfe = all timed evaluations, wall = their summed time, cpu = median timed evaluation
       * P: tidx 0/1 = probe before/after the trial, wall/cpu = probe durations                                       */
      { event_t *e;
        e = &c->ev[c->nev++]; e->kind = 'S'; e->tidx = -1; e->restart = 0; e->nfe = nkeep; e->wall = skeep; e->cpu = clk; e->best = tabs;
        e = &c->ev[c->nev++]; e->kind = 'Q'; e->tidx = -1; e->restart = 0; e->nfe = c->samp_n; e->wall = c->samp_sum; e->cpu = smed; e->best = 0.0;
        e = &c->ev[c->nev++]; e->kind = 'P'; e->tidx = 0; e->restart = 0; e->nfe = PROBE_ITERS; e->wall = pw0; e->cpu = pc0; e->best = 0.0;
        e = &c->ev[c->nev++]; e->kind = 'P'; e->tidx = 1; e->restart = 0; e->nfe = PROBE_ITERS; e->wall = pw1; e->cpu = pc1; e->best = 0.0; }
      for (int k = 0; k < c->nev; k++) {
        const event_t *e = &c->ev[k];
        fprintf(fo, "%s,%d,%d,%d,%c,%d,%d,%ld,%.9f,%.9f,%.9e\n", alg, f, d, inst, e->kind, e->tidx,
                e->restart, e->nfe, e->wall, e->cpu, e->best);
      }
      fflush(fo);
      coco_problem_free(p);
    }
    fclose(fo); free(c); coco_suite_free(suite);
  }
  return 0;
}
