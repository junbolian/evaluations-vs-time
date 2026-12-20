/* algs_mo.c -- NSGA-II, MOEA/D and SMS-EMOA for two objectives.
 * All three use simulated binary crossover (probability 0.9, index 20) and
 * polynomial mutation (probability 1/d per variable, index 20) in the bounded
 * form of Deb's NSGA-II code, a population of 100, and a uniform random
 * initial population in the search box of the problem. None of them has a
 * stopping rule of its own; a run ends when the harness sets c->stop.      */
#include <string.h>
#include "mo.h"

#define MU 100
#define ETA_C 20.0
#define ETA_M 20.0
#define P_CROSS 0.9

/* ------------------------------------------------------------ operators */
static void sbx(const double *p1, const double *p2, double *c1, double *c2, const moctx_t *c, rng_t *g) {
  const int d = c->d;
  if (rng_u(g) <= P_CROSS) {
    for (int j = 0; j < d; j++) {
      if (rng_u(g) <= 0.5 && fabs(p1[j] - p2[j]) > 1e-14) {
        const double y1 = p1[j] < p2[j] ? p1[j] : p2[j], y2 = p1[j] < p2[j] ? p2[j] : p1[j];
        const double yl = c->lo[j], yu = c->hi[j], r = rng_u(g);
        double beta, alpha, betaq, a, b;
        beta = 1.0 + 2.0 * (y1 - yl) / (y2 - y1);
        alpha = 2.0 - pow(beta, -(ETA_C + 1.0));
        betaq = r <= 1.0 / alpha ? pow(r * alpha, 1.0 / (ETA_C + 1.0)) : pow(1.0 / (2.0 - r * alpha), 1.0 / (ETA_C + 1.0));
        a = 0.5 * ((y1 + y2) - betaq * (y2 - y1));
        beta = 1.0 + 2.0 * (yu - y2) / (y2 - y1);
        alpha = 2.0 - pow(beta, -(ETA_C + 1.0));
        betaq = r <= 1.0 / alpha ? pow(r * alpha, 1.0 / (ETA_C + 1.0)) : pow(1.0 / (2.0 - r * alpha), 1.0 / (ETA_C + 1.0));
        b = 0.5 * ((y1 + y2) + betaq * (y2 - y1));
        if (a < yl) a = yl; else if (a > yu) a = yu;
        if (b < yl) b = yl; else if (b > yu) b = yu;
        if (rng_u(g) <= 0.5) { c1[j] = b; c2[j] = a; } else { c1[j] = a; c2[j] = b; }
      } else { c1[j] = p1[j]; c2[j] = p2[j]; }
    }
  } else {
    memcpy(c1, p1, sizeof(double) * d); memcpy(c2, p2, sizeof(double) * d);
  }
}

static void pmut(double *x, const moctx_t *c, rng_t *g) {
  const int d = c->d; const double pm = 1.0 / d;
  for (int j = 0; j < d; j++) {
    if (rng_u(g) <= pm) {
      const double yl = c->lo[j], yu = c->hi[j], r = rng_u(g);
      double y = x[j], dq;
      if (r <= 0.5) {
        const double xy = 1.0 - (y - yl) / (yu - yl);
        dq = pow(2.0 * r + (1.0 - 2.0 * r) * pow(xy, ETA_M + 1.0), 1.0 / (ETA_M + 1.0)) - 1.0;
      } else {
        const double xy = 1.0 - (yu - y) / (yu - yl);
        dq = 1.0 - pow(2.0 * (1.0 - r) + 2.0 * (r - 0.5) * pow(xy, ETA_M + 1.0), 1.0 / (ETA_M + 1.0));
      }
      y += dq * (yu - yl);
      if (y < yl) y = yl; else if (y > yu) y = yu;
      x[j] = y;
    }
  }
}

static void random_point(double *x, const moctx_t *c, rng_t *g) {
  for (int j = 0; j < c->d; j++) x[j] = c->lo[j] + (c->hi[j] - c->lo[j]) * rng_u(g);
}

/* --------------------------------------- nondominated sorting, 2 objectives */
/* f holds (f1, f2) per point. order[] is a permutation of 0..n-1 and is sorted
 * here by (f1, f2) with an insertion sort, which takes linear time when the
 * array is already nearly sorted. rank[] receives the front index (0 = best).
 * Fronts are found in one sweep: a point belongs to the first front whose
 * last member does not dominate it (binary search over the fronts).        */
static int nds2(const double *f, int n, int *order, int *rank, double *t1, double *t2) {
  int nf = 0;
  for (int i = 1; i < n; i++) {
    const int v = order[i]; const double a = f[2 * v], b = f[2 * v + 1];
    int j = i - 1;
    while (j >= 0 && (f[2 * order[j]] > a || (f[2 * order[j]] == a && f[2 * order[j] + 1] > b))) { order[j + 1] = order[j]; j--; }
    order[j + 1] = v;
  }
  for (int i = 0; i < n; i++) {
    const int v = order[i]; const double a = f[2 * v], b = f[2 * v + 1];
    int lo = 0, hi = nf;                       /* first front whose tail does not dominate (a, b) */
    while (lo < hi) {
      const int m = (lo + hi) / 2;
      if (t2[m] < b || (t2[m] == b && t1[m] < a)) lo = m + 1; else hi = m;
    }
    rank[v] = lo; t1[lo] = a; t2[lo] = b;
    if (lo == nf) nf++;
  }
  return nf;
}

/* ---------------------------------------------------------------- NSGA-II */
/* Deb, Pratap, Agarwal and Meyarivan (2002). Binary tournaments on (rank,
 * crowding distance) over two random permutations, as in the authors' code. */
static int tourn(int a, int b, const int *rank, const double *crowd, rng_t *g) {
  if (rank[a] != rank[b]) return rank[a] < rank[b] ? a : b;
  if (crowd[a] != crowd[b]) return crowd[a] > crowd[b] ? a : b;
  return rng_u(g) <= 0.5 ? a : b;
}
static void shuffle(int *p, int n, rng_t *g) {
  for (int i = 0; i < n; i++) p[i] = i;
  for (int i = n - 1; i > 0; i--) { const int j = rng_int(g, i + 1), t = p[i]; p[i] = p[j]; p[j] = t; }
}
static const double *crowd_key;
static int cmp_crowd_desc(const void *a, const void *b) {
  const double x = crowd_key[*(const int *)a], y = crowd_key[*(const int *)b];
  return (x < y) - (x > y);
}

void run_nsga2(moctx_t *c, rng_t *g) {
  const int d = c->d, N = MU, M = 2 * MU;
  double *x = malloc(sizeof(double) * M * d), *f = malloc(sizeof(double) * M * 2);
  double *nx = malloc(sizeof(double) * N * d), *nf = malloc(sizeof(double) * N * 2);
  double *crowd = malloc(sizeof(double) * M), *t1 = malloc(sizeof(double) * M), *t2 = malloc(sizeof(double) * M);
  int *rank = malloc(sizeof(int) * M), *order = malloc(sizeof(int) * M), *perm = malloc(sizeof(int) * N);
  int *front = malloc(sizeof(int) * M), *keep = malloc(sizeof(int) * N);
  int i, n = N, first = 1;
  for (i = 0; i < N; i++) {
    random_point(x + i * d, c, g);
    evaluate_mo(c, x + i * d, f + 2 * i);
    if (c->stop) goto done;
  }
  for (;;) {
    /* rank and crowding distance of the n points (n = N at the start, 2N afterwards) */
    int nfr, kept = 0;
    for (i = 0; i < n; i++) { order[i] = i; crowd[i] = 0.0; }
    nfr = nds2(f, n, order, rank, t1, t2);
    for (int r = 0; r < nfr && kept < N; r++) {
      int m = 0;
      for (i = 0; i < n; i++) if (rank[order[i]] == r) front[m++] = order[i];      /* ascending f1 */
      {
        const double r1 = f[2 * front[m - 1]] - f[2 * front[0]], r2 = f[2 * front[0] + 1] - f[2 * front[m - 1] + 1];
        crowd[front[0]] = INFINITY; crowd[front[m - 1]] = INFINITY;
        for (i = 1; i < m - 1; i++) {
          double cd = 0.0;
          if (r1 > 0.0) cd += (f[2 * front[i + 1]] - f[2 * front[i - 1]]) / r1;
          if (r2 > 0.0) cd += (f[2 * front[i - 1] + 1] - f[2 * front[i + 1] + 1]) / r2;
          crowd[front[i]] = cd;
        }
      }
      if (kept + m <= N) { for (i = 0; i < m; i++) keep[kept++] = front[i]; }
      else {
        crowd_key = crowd;
        qsort(front, (size_t)m, sizeof(int), cmp_crowd_desc);
        for (i = 0; kept < N; i++) keep[kept++] = front[i];
      }
    }
    if (!first) {
      /* survivors move to the first N slots */
      for (i = 0; i < N; i++) {
        memcpy(nx + i * d, x + keep[i] * d, sizeof(double) * d);
        nf[2 * i] = f[2 * keep[i]]; nf[2 * i + 1] = f[2 * keep[i] + 1];
        t1[i] = crowd[keep[i]]; front[i] = rank[keep[i]];
      }
      memcpy(x, nx, sizeof(double) * N * d); memcpy(f, nf, sizeof(double) * N * 2);
      for (i = 0; i < N; i++) { crowd[i] = t1[i]; rank[i] = front[i]; }
    }
    first = 0; n = M;
    /* N offspring into slots N..2N-1 */
    {
      int made = 0;
      for (int rep = 0; rep < 2; rep++) {
        shuffle(perm, N, g);
        for (i = 0; i + 3 < N; i += 4) {
          const int p1 = tourn(perm[i], perm[i + 1], rank, crowd, g), p2 = tourn(perm[i + 2], perm[i + 3], rank, crowd, g);
          double *c1 = x + (N + made) * d, *c2 = x + (N + made + 1) * d;
          sbx(x + p1 * d, x + p2 * d, c1, c2, c, g);
          pmut(c1, c, g); pmut(c2, c, g);
          made += 2;
        }
      }
      for (i = N; i < M; i++) {
        evaluate_mo(c, x + i * d, f + 2 * i);
        if (c->stop) goto done;
      }
    }
  }
done:
  free(x); free(f); free(nx); free(nf); free(crowd); free(t1); free(t2);
  free(rank); free(order); free(perm); free(front); free(keep);
}

/* ----------------------------------------------------------------- MOEA/D */
/* Zhang and Li (2007) with the Tchebycheff aggregation, 100 uniformly spread
 * weight vectors, neighbourhoods of the 20 closest weight vectors, and
 * objectives used without normalisation, as in the original algorithm.     */
#define NB 20
static inline double tcheb(const double *f, const double *w, const double *z) {
  const double a = w[0] * fabs(f[0] - z[0]), b = w[1] * fabs(f[1] - z[1]);
  return a > b ? a : b;
}
void run_moead(moctx_t *c, rng_t *g) {
  const int d = c->d, N = MU;
  double *x = malloc(sizeof(double) * N * d), *f = malloc(sizeof(double) * N * 2), *w = malloc(sizeof(double) * N * 2);
  double *c1 = malloc(sizeof(double) * d), *c2 = malloc(sizeof(double) * d), z[2] = {INFINITY, INFINITY}, fc[2];
  int *nb = malloc(sizeof(int) * N * NB), i, j;
  for (i = 0; i < N; i++) {
    w[2 * i] = (double)i / (N - 1); w[2 * i + 1] = 1.0 - w[2 * i];
    if (w[2 * i] < 1e-4) w[2 * i] = 1e-4;
    if (w[2 * i + 1] < 1e-4) w[2 * i + 1] = 1e-4;
  }
  for (i = 0; i < N; i++) {               /* weights lie on a line: the NB closest are a window of indices */
    int lo = i - NB / 2; if (lo < 0) lo = 0; if (lo + NB > N) lo = N - NB;
    for (j = 0; j < NB; j++) nb[i * NB + j] = lo + j;
  }
  for (i = 0; i < N; i++) {
    random_point(x + i * d, c, g);
    evaluate_mo(c, x + i * d, f + 2 * i);
    if (f[2 * i] < z[0]) z[0] = f[2 * i];
    if (f[2 * i + 1] < z[1]) z[1] = f[2 * i + 1];
    if (c->stop) goto done;
  }
  for (;;) {
    for (i = 0; i < N; i++) {
      const int *B = nb + i * NB; int k = B[rng_int(g, NB)], l;
      do l = B[rng_int(g, NB)]; while (l == k);
      sbx(x + k * d, x + l * d, c1, c2, c, g);
      pmut(c1, c, g);
      evaluate_mo(c, c1, fc);
      if (fc[0] < z[0]) z[0] = fc[0];
      if (fc[1] < z[1]) z[1] = fc[1];
      for (j = 0; j < NB; j++) {
        const int q = B[j];
        if (tcheb(fc, w + 2 * q, z) <= tcheb(f + 2 * q, w + 2 * q, z)) {
          memcpy(x + q * d, c1, sizeof(double) * d); f[2 * q] = fc[0]; f[2 * q + 1] = fc[1];
        }
      }
      if (c->stop) goto done;
    }
  }
done:
  free(x); free(f); free(w); free(c1); free(c2); free(nb);
}

/* --------------------------------------------------------------- SMS-EMOA */
/* Beume, Naujoks and Emmerich (2007), steady state (mu + 1). After each
 * evaluation the population of mu + 1 points is sorted into fronts. With more
 * than one front, the member of the last front that is dominated by the most
 * points is removed; with a single front, the member with the smallest
 * hypervolume contribution is removed and the two extreme points are kept.  */
void run_smsemoa(moctx_t *c, rng_t *g) {
  const int d = c->d, N = MU, M = MU + 1;
  double *x = malloc(sizeof(double) * M * d), *f = malloc(sizeof(double) * M * 2);
  double *c2 = malloc(sizeof(double) * d), *t1 = malloc(sizeof(double) * M), *t2 = malloc(sizeof(double) * M);
  int *rank = malloc(sizeof(int) * M), *order = malloc(sizeof(int) * M), *front = malloc(sizeof(int) * M);
  int i, slot = N;                        /* slot: index that receives the next offspring */
  for (i = 0; i < N; i++) {
    random_point(x + i * d, c, g);
    evaluate_mo(c, x + i * d, f + 2 * i);
    if (c->stop) goto done;
  }
  for (i = 0; i < M; i++) order[i] = i;
  for (;;) {
    int p1, p2, nfr, m = 0, worst;
    do p1 = rng_int(g, M); while (p1 == slot);
    do p2 = rng_int(g, M); while (p2 == slot || p2 == p1);
    sbx(x + p1 * d, x + p2 * d, x + slot * d, c2, c, g);
    pmut(x + slot * d, c, g);
    evaluate_mo(c, x + slot * d, f + 2 * slot);
    if (c->stop) goto done;
    nfr = nds2(f, M, order, rank, t1, t2);
    for (i = 0; i < M; i++) if (rank[order[i]] == nfr - 1) front[m++] = order[i];   /* ascending f1 */
    if (nfr > 1) {
      int most = -1; worst = front[0];
      for (i = 0; i < m; i++) {
        const int s = front[i]; int cnt = 0;
        for (int q = 0; q < M; q++)
          if (f[2 * q] <= f[2 * s] && f[2 * q + 1] <= f[2 * s + 1] && (f[2 * q] < f[2 * s] || f[2 * q + 1] < f[2 * s + 1])) cnt++;
        if (cnt > most) { most = cnt; worst = s; }
      }
    } else {
      double least = INFINITY; worst = front[m / 2];
      for (i = 1; i < m - 1; i++) {
        const double hv = (f[2 * front[i + 1]] - f[2 * front[i]]) * (f[2 * front[i - 1] + 1] - f[2 * front[i] + 1]);
        if (hv < least) { least = hv; worst = front[i]; }
      }
    }
    slot = worst;
  }
done:
  free(x); free(f); free(c2); free(t1); free(t2); free(rank); free(order); free(front);
}
