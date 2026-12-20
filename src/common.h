/* common.h -- shared definitions of the benchmark drivers.
 * All algorithms call evaluate() for every objective evaluation; the harness
 * counts evaluations, reads the clock, and records events in memory.       */
#ifndef TF_COMMON_H
#define TF_COMMON_H
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define NT 56                 /* targets 10^(3 - k/5), k = 0..55 : 1e3 ... 1e-8 */
#define FINAL_TARGET 1e-8
#define MAX_EVENTS 4096
#define LO (-5.0)
#define HI (5.0)

typedef struct {
  char kind;                  /* H target hit, F FE budget reached, T time budget
                                 reached, R end of an independent run, E end of trial */
  int tidx;                   /* target index for H, else -1 */
  int restart;                /* index of the independent run in progress */
  long nfe;                   /* evaluations used so far in the trial */
  double wall, cpu;           /* seconds since the trial started */
  double best;                /* best f - f_opt so far in the trial */
} event_t;

typedef struct {
  void *prob;                 /* coco_problem_t* */
  int d;
  double fopt;
  long nfe;                   /* evaluations in the trial (all runs) */
  long nfe_budget;            /* conventional FE budget, 1e4*d */
  double t0, c0;              /* wall / cpu clock at trial start */
  double T;                   /* wall-clock budget in seconds */
  int need_time;              /* 1: stop needs t>=T and nfe>=budget; 0: FE only */
  int fe_done, t_done;
  double best;                /* best f - f_opt in the trial */
  int next_t;
  int restart;
  int stop;                   /* set by evaluate(); algorithms must return */
  long samp_n;                /* evaluations timed in situ (one in 32) */
  double samp_sum;            /* summed wall time of the timed evaluations */
  double targets[NT];
  event_t ev[MAX_EVENTS];
  int nev;
} ctx_t;

double evaluate(ctx_t *c, const double *x);

static inline double now_wall(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static inline double now_cpu(void) {
  struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* ---------- random numbers: xoshiro256**, seeded by splitmix64 ---------- */
typedef struct { uint64_t s[4]; int has; double spare; } rng_t;
static inline uint64_t splitmix64(uint64_t *x) {
  uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
static inline void rng_seed(rng_t *g, uint64_t seed) {
  for (int i = 0; i < 4; i++) g->s[i] = splitmix64(&seed);
  g->has = 0; g->spare = 0.0;
}
static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(rng_t *g) {
  uint64_t *s = g->s, r = rotl64(s[1] * 5, 7) * 9, t = s[1] << 17;
  s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl64(s[3], 45);
  return r;
}
static inline double rng_u(rng_t *g) { return (double)(rng_next(g) >> 11) * (1.0 / 9007199254740992.0); }
static inline int rng_int(rng_t *g, int n) { int k = (int)(rng_u(g) * n); return k < n ? k : n - 1; }
static inline double rng_n(rng_t *g) {
  if (g->has) { g->has = 0; return g->spare; }
  double u, v, s;
  do { u = 2.0 * rng_u(g) - 1.0; v = 2.0 * rng_u(g) - 1.0; s = u * u + v * v; } while (s >= 1.0 || s == 0.0);
  s = sqrt(-2.0 * log(s) / s);
  g->spare = v * s; g->has = 1;
  return u * s;
}
static inline double rng_cauchy(rng_t *g, double loc, double scale) {
  return loc + scale * tan(M_PI * (rng_u(g) - 0.5));
}

/* ---------- stagnation rule shared by PSO, DE, L-SHADE, S-DE ----------
 * A run ends when its best value has not improved by more than
 * 1e-12*max(1,|f|) during the last 1000*d evaluations.                    */
typedef struct { double ref; long ref_nfe; long window; } stag_t;
static inline void stag_init(stag_t *s, int d, long nfe) { s->ref = INFINITY; s->ref_nfe = nfe; s->window = 1000L * d; }
static inline int stag_check(stag_t *s, double run_best, long nfe) {
  double tol = 1e-12 * fmax(1.0, fabs(run_best));
  if (run_best < s->ref - tol) { s->ref = run_best; s->ref_nfe = nfe; return 0; }
  return (nfe - s->ref_nfe) >= s->window;
}

/* algorithms: one independent run each; return when finished or c->stop */
void run_pso(ctx_t *c, rng_t *g);
void run_de(ctx_t *c, rng_t *g);
void run_sde(ctx_t *c, rng_t *g);
void run_lshade(ctx_t *c, rng_t *g);
void run_cmaes(ctx_t *c, rng_t *g, int restart_index);

#endif
