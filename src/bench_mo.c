/* bench_mo.c -- driver for the bi-objective part of the study (COCO bbob-biobj).
 *
 *   bench_mo run   --alg A --dim D --fun F --inst I --out FILE
 *                  [--mode main|fe] [--T seconds] [--budget N]
 *   bench_mo check --alg A --dim D --fun F --inst I --out FILE
 *   bench_mo info  --dim D --fun F --inst I --out FILE
 *
 * A trial is one run of algorithm A (nsga2, moead, smsemoa). It ends when
 *   mode main : both the time budget T and the evaluation budget are used,
 *   mode fe   : the evaluation budget is used.
 * The evaluation budget defaults to 1e4*D.
 *
 * Quality is COCO's hypervolume indicator: objectives are normalised by the
 * ideal and nadir points, HV is the hypervolume, with respect to the nadir, of
 * all points evaluated so far, and the indicator value is HV_ref - HV, where
 * HV_ref is the reference value shipped with COCO. Before a point dominates
 * the nadir, the value is HV_ref plus the smallest distance of an evaluated
 * point to the region dominating the nadir. Target k is the value 10^(-k/10),
 * k = 0..50.
 *
 * Every trial is executed twice with the same seed. The first pass is timed
 * and computes no indicator: it records the clock at a grid of evaluation
 * counts (every count up to 128, then steps of 1/128 of the count). The second
 * pass repeats the same evaluations without timing, maintains the archive and
 * records the evaluation count at which each target is reached. The time of a
 * target is read from the first pass by linear interpolation in the grid, so
 * the cost of the indicator never enters a measured time. The two passes must
 * agree in the number of evaluations and in the sum of all objective values.
 *
 * `check` compares the hypervolume of this file with COCO's own archive
 * code on the points of one evaluation-budget run. `info` writes the ideal
 * point, the nadir point and the reference hypervolume of a problem.        */
#include <stdio.h>
#include <string.h>
#include "mo.h"
#include "coco.h"

extern const double *tf_biobj_ideal(const coco_problem_t *p);
extern const double *tf_biobj_nadir(const coco_problem_t *p);
extern double tf_biobj_reference_hv(const coco_problem_t *p);

#define NT_MO 51
#define CK_CAP 16384
#define SAMP_CAP 65536
#define PROBE_ITERS 100000L

static int samp_shift = 59;
static double samp_buf[SAMP_CAP];
static long samp_cnt = 0;

/* first pass: clock at a grid of evaluation counts, and the two budget events */
static long ck_n[CK_CAP]; static double ck_w[CK_CAP]; static int nck = 0; static long next_ck = 1;
static long F_n = -1, T_n = -1; static double F_w = 0.0, T_w = 0.0;

/* second pass: archive of nondominated normalised points, sorted by the first objective */
static double *ax = NULL, *ay = NULL; static int an = 0, acap = 0;
static double hv = 0.0, pen = INFINITY, hv_ref = 1.0, ideal[2], nadir[2];
static int next_t = 0; static long hit_n[NT_MO]; static double hit_v[NT_MO], targets[NT_MO];
static coco_archive_t *chk_arch = NULL;       /* `check` only */

static inline void checkpoint(moctx_t *c, double w) {
  if (nck < CK_CAP) { ck_n[nck] = c->nfe; ck_w[nck] = w; nck++; }
}

static void archive_add(double a, double b) {
  int lo = 0, hi = an, i, j;
  while (lo < hi) { const int m = (lo + hi) / 2; if (ax[m] < a) lo = m + 1; else hi = m; }
  i = lo;
  if (i > 0 && ay[i - 1] <= b) return;                    /* dominated by its left neighbour */
  if (i < an && ax[i] == a && ay[i] <= b) return;
  j = i;
  {
    double gain = 0.0, xcur = a, h = i > 0 ? ay[i - 1] : 1.0;
    while (j < an && ay[j] >= b) { gain += (ax[j] - xcur) * (h - b); xcur = ax[j]; h = ay[j]; j++; }
    gain += ((j < an ? ax[j] : 1.0) - xcur) * (h - b);
    hv += gain;
  }
  if (an - (j - i) + 1 > acap) {
    acap = acap ? 2 * acap : 1024;
    ax = realloc(ax, sizeof(double) * acap); ay = realloc(ay, sizeof(double) * acap);
  }
  if (j != i + 1) {
    memmove(ax + i + 1, ax + j, sizeof(double) * (an - j));
    memmove(ay + i + 1, ay + j, sizeof(double) * (an - j));
  }
  ax[i] = a; ay[i] = b; an += 1 - (j - i);
}

static void indicator_update(moctx_t *c, const double *y) {
  double a = (y[0] - ideal[0]) / (nadir[0] - ideal[0]), b = (y[1] - ideal[1]) / (nadir[1] - ideal[1]), v;
  if (a < 0.0) a = 0.0;
  if (b < 0.0) b = 0.0;
  if (a < 1.0 && b < 1.0) archive_add(a, b);
  else if (hv <= 0.0) {
    const double d0 = a - 1.0, d1 = b - 1.0, dist = (d0 > 0.0 && d1 > 0.0) ? sqrt(d0 * d0 + d1 * d1) : (d0 > 0.0 ? d0 : d1);
    if (dist < pen) pen = dist;
  }
  v = hv > 0.0 ? hv_ref - hv : hv_ref + (pen < INFINITY ? pen : 1e30);
  while (next_t < NT_MO && v <= targets[next_t]) { hit_n[next_t] = c->nfe; hit_v[next_t] = v; next_t++; }
}

void evaluate_mo(moctx_t *c, const double *x, double *y) {
  coco_problem_t *p = (coco_problem_t *)c->prob;
  if (c->timed) {
    if (samp_shift >= 64 || (((uint64_t)c->nfe * 0x9E3779B97F4A7C15ULL) >> samp_shift) == 0) {
      const double ta = now_wall();
      coco_evaluate_function(p, x, y);
      const double dt = now_wall() - ta;
      c->samp_sum += dt; c->samp_n++;
      if (samp_cnt < SAMP_CAP) samp_buf[samp_cnt++] = dt;
    } else coco_evaluate_function(p, x, y);
    c->nfe++;
    c->chk += y[0] + y[1];
    if (c->nfe == next_ck) {
      checkpoint(c, now_wall() - c->t0);
      next_ck += next_ck < 128 ? 1 : (next_ck >> 7);
    }
    if (c->nfe == c->nfe_budget) {
      F_n = c->nfe; F_w = now_wall() - c->t0; c->fe_done = 1;
      if (nck == 0 || ck_n[nck - 1] != c->nfe) checkpoint(c, F_w);
    }
    if (c->need_time && !c->t_done && (c->nfe & 15) == 0) {
      const double w = now_wall() - c->t0;
      if (w >= c->T) { T_n = c->nfe; T_w = w; c->t_done = 1; }
    }
    if (c->fe_done && (c->t_done || !c->need_time)) c->stop = 1;
  } else {
    coco_evaluate_function(p, x, y);
    c->nfe++;
    c->chk += y[0] + y[1];
    indicator_update(c, y);
    if (chk_arch) coco_archive_add_solution(chk_arch, y[0], y[1], "");
    if (c->nfe == c->nfe_stop) c->stop = 1;
  }
}

/* wall-clock time of the first pass at evaluation count n */
static double time_at(long n) {
  int lo = 0, hi = nck - 1;
  if (n <= ck_n[0]) return ck_w[0] * (double)n / (double)ck_n[0];
  while (hi - lo > 1) { const int m = (lo + hi) / 2; if (ck_n[m] <= n) lo = m; else hi = m; }
  if (ck_n[hi] == ck_n[lo]) return ck_w[lo];
  return ck_w[lo] + (ck_w[hi] - ck_w[lo]) * (double)(n - ck_n[lo]) / (double)(ck_n[hi] - ck_n[lo]);
}

static int dim_index(int d) {
  switch (d) { case 2: return 0; case 3: return 1; case 5: return 2; case 10: return 3; case 20: return 4; case 40: return 5; }
  return -1;
}
static int cmp_dbl(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double median(double *v, int n) {
  qsort(v, (size_t)n, sizeof(double), cmp_dbl);
  return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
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
static double clock_pair_cost(void) {
  double t[63];
  for (int k = 0; k < 63; k++) { const double a = now_wall(); t[k] = now_wall() - a; }
  return median(t, 63);
}

static void run_alg(int alg_id, moctx_t *c, uint64_t seed) {
  rng_t g; rng_seed(&g, seed);
  switch (alg_id) {
    case 1: run_nsga2(c, &g); break;
    case 2: run_moead(c, &g); break;
    case 3: run_smsemoa(c, &g); break;
  }
}

int main(int argc, char **argv) {
  const char *cmd, *alg = NULL, *out = NULL, *mode = "main";
  int d = 0, fun = 0, inst = 0, alg_id = 0, check, info;
  double T = 0.0; long budget = 0;
  coco_set_log_level("warning");
  if (getenv("TF_SAMPLE_SHIFT")) samp_shift = atoi(getenv("TF_SAMPLE_SHIFT"));
  if (argc < 2) { fprintf(stderr, "usage: see the header of bench_mo.c\n"); return 2; }
  cmd = argv[1];
  for (int k = 2; k + 1 < argc; k += 2) {
    const char *o = argv[k], *v = argv[k + 1];
    if (!strcmp(o, "--alg")) alg = v;
    else if (!strcmp(o, "--dim")) d = atoi(v);
    else if (!strcmp(o, "--out")) out = v;
    else if (!strcmp(o, "--fun")) fun = atoi(v);
    else if (!strcmp(o, "--inst")) inst = atoi(v);
    else if (!strcmp(o, "--mode")) mode = v;
    else if (!strcmp(o, "--T")) T = atof(v);
    else if (!strcmp(o, "--budget")) budget = atol(v);
    else { fprintf(stderr, "unknown option %s\n", o); return 2; }
  }
  check = !strcmp(cmd, "check");
  info = !strcmp(cmd, "info");
  if (info) alg = "nsga2";
  if (strcmp(cmd, "run") && !check && !info) { fprintf(stderr, "unknown command %s\n", cmd); return 2; }
  if (dim_index(d) < 0 || !out || !alg || fun < 1 || fun > 55 || inst < 1 || inst > 15) {
    fprintf(stderr, "need --alg, --dim in {2,3,5,10,20,40}, --fun 1..55, --inst 1..15 and --out\n"); return 2;
  }
  if (!strcmp(alg, "nsga2")) alg_id = 1; else if (!strcmp(alg, "moead")) alg_id = 2;
  else if (!strcmp(alg, "smsemoa")) alg_id = 3;
  else { fprintf(stderr, "unknown algorithm %s\n", alg); return 2; }
  if (budget <= 0) budget = 10000L * d;
  if (check) mode = "fe";
  {
    const int need_time = strcmp(mode, "fe") != 0;
    coco_suite_t *suite = coco_suite("bbob-biobj", "instances: 1-15", "");
    coco_problem_t *p = coco_suite_get_problem(suite,
        coco_suite_encode_problem_index(suite, (size_t)(fun - 1), (size_t)dim_index(d), (size_t)(inst - 1)));
    FILE *fo = fopen(out, "w");
    moctx_t c1, c2;
    uint64_t s = 1000003ULL * (uint64_t)(alg_id + 10) + 10007ULL * (uint64_t)fun + 101ULL * (uint64_t)d;
    double pw0, pc0, pw1, pc1, clk, tabs, w_end, c0, c_end, smed = 0.0, skeep = 0.0; long nkeep = 0;
    s = s * 1000003ULL + (uint64_t)inst; s = s * 1000003ULL;
    if (!fo) { perror(out); return 1; }
    if ((int)coco_problem_get_dimension(p) != d || coco_problem_get_number_of_objectives(p) != 2) {
      fprintf(stderr, "unexpected problem %s\n", coco_problem_get_id(p)); return 1;
    }
    if (need_time && !info && !(T > 0.0)) { fprintf(stderr, "mode main needs --T > 0\n"); return 2; }
    for (int k = 0; k < 2; k++) { ideal[k] = tf_biobj_ideal(p)[k]; nadir[k] = tf_biobj_nadir(p)[k]; }
    hv_ref = tf_biobj_reference_hv(p);
    for (int k = 0; k < NT_MO; k++) targets[k] = pow(10.0, -k / 10.0);
    if (info) {
      fprintf(fo, "fun,dim,inst,ideal1,ideal2,nadir1,nadir2,hv_ref\n%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g\n",
              fun, d, inst, ideal[0], ideal[1], nadir[0], nadir[1], hv_ref);
      fclose(fo); coco_problem_free(p); coco_suite_free(suite);
      return 0;
    }

    /* first pass: timed, no indicator */
    memset(&c1, 0, sizeof c1);
    c1.prob = p; c1.d = d; c1.lo = coco_problem_get_smallest_values_of_interest(p);
    c1.hi = coco_problem_get_largest_values_of_interest(p);
    c1.nfe_budget = budget; c1.T = T; c1.need_time = need_time; c1.timed = 1;
    clk = clock_pair_cost();
    probe(&pw0, &pc0, PROBE_ITERS);
    c1.t0 = now_wall(); c0 = now_cpu(); tabs = c1.t0;
    run_alg(alg_id, &c1, s);
    w_end = now_wall() - c1.t0; c_end = now_cpu() - c0;
    probe(&pw1, &pc1, PROBE_ITERS);
    if (nck == 0 || ck_n[nck - 1] != c1.nfe) checkpoint(&c1, w_end);
    if (samp_cnt > 0) {
      double *tmp = malloc(sizeof(double) * samp_cnt);
      memcpy(tmp, samp_buf, sizeof(double) * samp_cnt);
      smed = median(tmp, (int)samp_cnt); free(tmp);
      for (long k = 0; k < samp_cnt; k++) if (samp_buf[k] <= 4.0 * smed + 1e-6) { skeep += samp_buf[k]; nkeep++; }
    }

    /* second pass: the same evaluations, with the indicator */
    c2 = c1; c2.nfe = 0; c2.chk = 0.0; c2.stop = 0; c2.fe_done = c2.t_done = 0; c2.timed = 0; c2.nfe_stop = c1.nfe;
    if (check) chk_arch = coco_archive("bbob-biobj", (size_t)fun, (size_t)d, (size_t)inst);
    run_alg(alg_id, &c2, s);
    if (c2.nfe != c1.nfe || c2.chk != c1.chk) {
      fprintf(stderr, "replay mismatch for %s: %ld vs %ld evaluations, checksums %.17g vs %.17g\n",
              coco_problem_get_id(p), c1.nfe, c2.nfe, c1.chk, c2.chk);
      return 3;
    }
    if (check) {
      const double hv_coco = coco_archive_get_hypervolume(chk_arch);
      fprintf(fo, "alg,fun,dim,inst,nfe,hv,hv_coco,archive,archive_coco,hv_ref\n%s,%d,%d,%d,%ld,%.15g,%.15g,%d,%ld,%.15g\n",
              alg, fun, d, inst, c2.nfe, hv, hv_coco, an, (long)coco_archive_get_number_of_solutions(chk_arch), hv_ref);
      coco_archive_free(chk_arch); fclose(fo); coco_problem_free(p); coco_suite_free(suite);
      return 0;
    }

    /* events, in the format of bench.c (restart is always 0):
     *   H  tidx = target, nfe = evaluation count of the hit, wall = first-pass time at that count, best = indicator value
     *   F, T, E  budget and end events of the first pass;  E: best = final indicator value
     *   S, Q, P  in-situ evaluation timing and speed probes, as in bench.c
     *   V  nfe = evaluations repeated in the second pass, wall = final hypervolume, cpu = archive size, best = reference hypervolume */
    fprintf(fo, "alg,fun,dim,inst,kind,tidx,restart,nfe,wall,cpu,best\n");
#define EV(kind, tidx, nfe, wall, cpu, best) \
    fprintf(fo, "%s,%d,%d,%d,%c,%d,0,%ld,%.9f,%.9f,%.9e\n", alg, fun, d, inst, kind, tidx, (long)(nfe), (double)(wall), (double)(cpu), (double)(best))
    for (int k = 0; k < next_t; k++) EV('H', k, hit_n[k], time_at(hit_n[k]), 0.0, hit_v[k]);
    if (F_n >= 0) EV('F', -1, F_n, F_w, 0.0, 0.0);
    if (T_n >= 0) EV('T', -1, T_n, T_w, 0.0, 0.0);
    EV('E', -1, c1.nfe, w_end, c_end, hv > 0.0 ? hv_ref - hv : hv_ref + (pen < INFINITY ? pen : 1e30));
    EV('S', -1, nkeep, skeep, clk, tabs);
    EV('Q', -1, c1.samp_n, c1.samp_sum, smed, 0.0);
    EV('P', 0, PROBE_ITERS, pw0, pc0, 0.0);
    EV('P', 1, PROBE_ITERS, pw1, pc1, 0.0);
    EV('V', -1, c2.nfe, hv, (double)an, hv_ref);
    fclose(fo); coco_problem_free(p); coco_suite_free(suite);
  }
  return 0;
}
