/* algs.c -- PSO, DE/rand/1/bin, S-DE (DE with RBF pre-screening), L-SHADE.
 * Each function performs one independent run on the box [LO,HI]^d and returns
 * when its own stopping rule fires or when the harness sets c->stop.        */
#include <string.h>
#include "common.h"

/* ------------------------------------------------------------------ PSO */
/* Global-best PSO with constriction-equivalent coefficients
 * (w = 0.7298, c1 = c2 = 1.49618), swarm size 40, synchronous update.     */
void run_pso(ctx_t *c, rng_t *g) {
  const int d = c->d, N = 40;
  const double w = 0.7298, c1 = 1.49618, c2 = 1.49618;
  double *x = malloc(sizeof(double) * N * d), *v = malloc(sizeof(double) * N * d);
  double *p = malloc(sizeof(double) * N * d), *pf = malloc(sizeof(double) * N);
  double *gb = malloc(sizeof(double) * d), gf = INFINITY;
  int i, j, gi = 0;
  stag_t st;
  for (i = 0; i < N; i++) {
    for (j = 0; j < d; j++) {
      x[i * d + j] = LO + (HI - LO) * rng_u(g);
      v[i * d + j] = 0.5 * ((LO + (HI - LO) * rng_u(g)) - x[i * d + j]);
    }
    pf[i] = evaluate(c, x + i * d);
    memcpy(p + i * d, x + i * d, sizeof(double) * d);
    if (c->stop) goto done;
  }
  for (i = 0; i < N; i++) if (pf[i] < gf) { gf = pf[i]; gi = i; }
  memcpy(gb, p + gi * d, sizeof(double) * d);
  stag_init(&st, d, c->nfe);
  for (;;) {
    for (i = 0; i < N; i++) {
      double *xi = x + i * d, *vi = v + i * d, *pi = p + i * d, f;
      for (j = 0; j < d; j++) {
        vi[j] = w * vi[j] + c1 * rng_u(g) * (pi[j] - xi[j]) + c2 * rng_u(g) * (gb[j] - xi[j]);
        xi[j] += vi[j];
        if (xi[j] < LO) { xi[j] = LO; vi[j] = 0.0; }
        else if (xi[j] > HI) { xi[j] = HI; vi[j] = 0.0; }
      }
      f = evaluate(c, xi);
      if (f < pf[i]) { pf[i] = f; memcpy(pi, xi, sizeof(double) * d); }
      if (c->stop) goto done;
    }
    {
      double pworst = -INFINITY;
      for (i = 0; i < N; i++) { if (pf[i] < gf) { gf = pf[i]; gi = i; } if (pf[i] > pworst) pworst = pf[i]; }
      memcpy(gb, p + gi * d, sizeof(double) * d);
      if (stag_check(&st, gf, c->nfe)) break;
      if (pworst - gf <= 1e-12 * fmax(1.0, fabs(gf))) break;
    }
  }
done:
  free(x); free(v); free(p); free(pf); free(gb);
}

/* ------------------------------------------- cubic RBF with linear tail */
typedef struct {
  int m, d, n;                 /* m data points, n = m + d + 1 unknowns */
  double *A, *b, *Z, *center, *scale;
  double fmin, frange;
} rbf_t;

static void rbf_alloc(rbf_t *r, int m, int d) {
  r->m = m; r->d = d; r->n = m + d + 1;
  r->A = malloc(sizeof(double) * (size_t)r->n * r->n);
  r->b = malloc(sizeof(double) * r->n);
  r->Z = malloc(sizeof(double) * (size_t)m * d);
  r->center = malloc(sizeof(double) * d);
  r->scale = malloc(sizeof(double) * d);
}
static void rbf_free(rbf_t *r) { free(r->A); free(r->b); free(r->Z); free(r->center); free(r->scale); }

/* Fit the interpolant to (x_i, f_i), i < m. Returns 1 on success. */
static int rbf_fit(rbf_t *r, const double *x, const double *f) {
  const int m = r->m, d = r->d, n = r->n;
  int i, j, k;
  double fmin = INFINITY, fmax = -INFINITY, amax = 0.0;
  for (j = 0; j < d; j++) {
    double lo = INFINITY, hi = -INFINITY, s = 0.0;
    for (i = 0; i < m; i++) { double t = x[i * d + j]; s += t; if (t < lo) lo = t; if (t > hi) hi = t; }
    if (!(hi - lo > 1e-300)) return 0;
    r->center[j] = s / m; r->scale[j] = hi - lo;
  }
  for (i = 0; i < m; i++) { if (f[i] < fmin) fmin = f[i]; if (f[i] > fmax) fmax = f[i]; }
  if (!(fmax - fmin > 0.0) || !isfinite(fmax)) return 0;
  r->fmin = fmin; r->frange = fmax - fmin;
  for (i = 0; i < m; i++) for (j = 0; j < d; j++) r->Z[i * d + j] = (x[i * d + j] - r->center[j]) / r->scale[j];
  memset(r->A, 0, sizeof(double) * (size_t)n * n);
  for (i = 0; i < m; i++) {
    const double *zi = r->Z + i * d;
    for (k = i + 1; k < m; k++) {
      const double *zk = r->Z + k * d; double s = 0.0;
      for (j = 0; j < d; j++) { double t = zi[j] - zk[j]; s += t * t; }
      s = s * sqrt(s);
      r->A[(size_t)i * n + k] = s; r->A[(size_t)k * n + i] = s;
    }
    r->A[(size_t)i * n + m] = 1.0; r->A[(size_t)m * n + i] = 1.0;
    for (j = 0; j < d; j++) { r->A[(size_t)i * n + m + 1 + j] = zi[j]; r->A[(size_t)(m + 1 + j) * n + i] = zi[j]; }
    r->b[i] = (f[i] - fmin) / r->frange;
  }
  for (i = m; i < n; i++) r->b[i] = 0.0;
  for (i = 0; i < n * n; i++) { double t = fabs(r->A[i]); if (t > amax) amax = t; }
  /* LU with partial pivoting, right-hand side carried along */
  for (k = 0; k < n; k++) {
    int piv = k; double pmax = fabs(r->A[(size_t)k * n + k]);
    for (i = k + 1; i < n; i++) { double t = fabs(r->A[(size_t)i * n + k]); if (t > pmax) { pmax = t; piv = i; } }
    if (!(pmax > 1e-13 * amax)) return 0;
    if (piv != k) {
      double *rk = r->A + (size_t)k * n, *rp = r->A + (size_t)piv * n, t;
      for (j = k; j < n; j++) { t = rk[j]; rk[j] = rp[j]; rp[j] = t; }
      t = r->b[k]; r->b[k] = r->b[piv]; r->b[piv] = t;
    }
    {
      const double *rk = r->A + (size_t)k * n; const double inv = 1.0 / rk[k];
      for (i = k + 1; i < n; i++) {
        double *ri = r->A + (size_t)i * n; const double mlt = ri[k] * inv;
        if (mlt != 0.0) { for (j = k + 1; j < n; j++) ri[j] -= mlt * rk[j]; r->b[i] -= mlt * r->b[k]; }
      }
    }
  }
  for (k = n - 1; k >= 0; k--) {
    const double *rk = r->A + (size_t)k * n; double s = r->b[k];
    for (j = k + 1; j < n; j++) s -= rk[j] * r->b[j];
    r->b[k] = s / rk[k];
    if (!isfinite(r->b[k])) return 0;
  }
  return 1;
}

static double rbf_predict(const rbf_t *r, const double *x, double *zbuf) {
  const int m = r->m, d = r->d; int i, j; double s = r->b[m];
  for (j = 0; j < d; j++) { zbuf[j] = (x[j] - r->center[j]) / r->scale[j]; s += r->b[m + 1 + j] * zbuf[j]; }
  for (i = 0; i < m; i++) {
    const double *zi = r->Z + i * d; double q = 0.0;
    for (j = 0; j < d; j++) { double t = zbuf[j] - zi[j]; q += t * t; }
    s += r->b[i] * q * sqrt(q);
  }
  return s;
}

/* --------------------------------------------------- DE and S-DE (K > 1) */
/* DE/rand/1/bin, NP = 10 d, F = 0.5, CR = 0.9. With K > 1, K trial vectors
 * are generated per target and the one with the lowest value under a cubic
 * RBF interpolant of the current population is evaluated (pre-screening). */
static void de_core(ctx_t *c, rng_t *g, int K) {
  const int d = c->d, NP = 10 * d;
  const double F = 0.5, CR = 0.9;
  double *x = malloc(sizeof(double) * NP * d), *fx = malloc(sizeof(double) * NP);
  double *y = malloc(sizeof(double) * NP * d), *fy = malloc(sizeof(double) * NP);
  double *cand = malloc(sizeof(double) * K * d), *zbuf = malloc(sizeof(double) * d);
  rbf_t rbf; int have_rbf = 0;
  int i, j, k;
  stag_t st;
  if (K > 1) { rbf_alloc(&rbf, NP, d); have_rbf = 1; }
  for (i = 0; i < NP; i++) {
    for (j = 0; j < d; j++) x[i * d + j] = LO + (HI - LO) * rng_u(g);
    fx[i] = evaluate(c, x + i * d);
    if (c->stop) goto done;
  }
  stag_init(&st, d, c->nfe);
  for (;;) {
    int model_ok = 0;
    double fbest = INFINITY, fworst = -INFINITY;
    if (K > 1) model_ok = rbf_fit(&rbf, x, fx);
    for (i = 0; i < NP; i++) {
      const double *xi = x + i * d; int kbest = 0; double f;
      for (k = 0; k < K; k++) {
        int r1, r2, r3, jr = rng_int(g, d); double *u = cand + k * d;
        do r1 = rng_int(g, NP); while (r1 == i);
        do r2 = rng_int(g, NP); while (r2 == i || r2 == r1);
        do r3 = rng_int(g, NP); while (r3 == i || r3 == r1 || r3 == r2);
        for (j = 0; j < d; j++) {
          if (j == jr || rng_u(g) < CR) {
            double t = x[r1 * d + j] + F * (x[r2 * d + j] - x[r3 * d + j]);
            if (t < LO) t = 0.5 * (LO + xi[j]); else if (t > HI) t = 0.5 * (HI + xi[j]);
            u[j] = t;
          } else u[j] = xi[j];
        }
      }
      if (K > 1 && model_ok) {
        double sbest = INFINITY;
        for (k = 0; k < K; k++) { double s = rbf_predict(&rbf, cand + k * d, zbuf); if (s < sbest) { sbest = s; kbest = k; } }
      }
      f = evaluate(c, cand + kbest * d);
      if (f <= fx[i]) { memcpy(y + i * d, cand + kbest * d, sizeof(double) * d); fy[i] = f; }
      else { memcpy(y + i * d, xi, sizeof(double) * d); fy[i] = fx[i]; }
      if (c->stop) goto done;
    }
    { double *t = x; x = y; y = t; t = fx; fx = fy; fy = t; }
    for (i = 0; i < NP; i++) { if (fx[i] < fbest) fbest = fx[i]; if (fx[i] > fworst) fworst = fx[i]; }
    if (stag_check(&st, fbest, c->nfe)) break;
    if (fworst - fbest <= 1e-12 * fmax(1.0, fabs(fbest))) break;
  }
done:
  if (have_rbf) rbf_free(&rbf);
  free(x); free(fx); free(y); free(fy); free(cand); free(zbuf);
}
void run_de(ctx_t *c, rng_t *g) { de_core(c, g, 1); }
void run_sde(ctx_t *c, rng_t *g) { de_core(c, g, 3); }

/* --------------------------------------------------------------- L-SHADE */
/* Tanabe and Fukunaga (2014): N_init = 18 d, N_min = 4, H = 6, p = 0.11,
 * archive rate 2.6, linear population size reduction over a per-run
 * horizon of 1e4 d evaluations.                                           */
static const double *sort_key;
static int cmp_idx(const void *a, const void *b) {
  double fa = sort_key[*(const int *)a], fb = sort_key[*(const int *)b];
  return (fa > fb) - (fa < fb);
}
void run_lshade(ctx_t *c, rng_t *g) {
  const int d = c->d, Ninit = 18 * d, Nmin = 4, H = 6;
  const double prate = 0.11, arc_rate = 2.6;
  const long maxfe = 10000L * d, fe0 = c->nfe;   /* per-run LPSR horizon, independent of the trial budget */
  const int arc_cap = (int)floor(arc_rate * Ninit + 0.5);
  int N = Ninit, nA = 0, mk = 0, i, j;
  double *x = malloc(sizeof(double) * Ninit * d), *fx = malloc(sizeof(double) * Ninit);
  double *u = malloc(sizeof(double) * Ninit * d), *fu = malloc(sizeof(double) * Ninit);
  double *arc = malloc(sizeof(double) * arc_cap * d);
  double *Fi = malloc(sizeof(double) * Ninit), *CRi = malloc(sizeof(double) * Ninit);
  double *SF = malloc(sizeof(double) * Ninit), *SCR = malloc(sizeof(double) * Ninit), *SD = malloc(sizeof(double) * Ninit);
  int *idx = malloc(sizeof(int) * Ninit);
  double MF[6], MCR[6];
  stag_t st;
  for (i = 0; i < H; i++) { MF[i] = 0.5; MCR[i] = 0.5; }
  for (i = 0; i < N; i++) {
    for (j = 0; j < d; j++) x[i * d + j] = LO + (HI - LO) * rng_u(g);
    fx[i] = evaluate(c, x + i * d);
    if (c->stop) goto done;
  }
  stag_init(&st, d, c->nfe);
  while (c->nfe - fe0 < maxfe) {
    int pnum, nS = 0, Nnew, arc_size;
    for (i = 0; i < N; i++) idx[i] = i;
    sort_key = fx; qsort(idx, N, sizeof(int), cmp_idx);
    pnum = (int)floor(prate * N + 0.5); if (pnum < 2) pnum = 2;
    for (i = 0; i < N; i++) {
      const double *xi = x + i * d, *xp, *xr1, *xr2; double *ui = u + i * d, CR, F;
      int r = rng_int(g, H), pb, r1, r2, jr = rng_int(g, d);
      if (MCR[r] < 0.0) CR = 0.0;
      else { CR = MCR[r] + 0.1 * rng_n(g); if (CR < 0.0) CR = 0.0; else if (CR > 1.0) CR = 1.0; }
      do F = rng_cauchy(g, MF[r], 0.1); while (F <= 0.0);
      if (F > 1.0) F = 1.0;
      pb = idx[rng_int(g, pnum)];
      do r1 = rng_int(g, N); while (r1 == i);
      do r2 = rng_int(g, N + nA); while (r2 == i || r2 == r1);
      xp = x + pb * d; xr1 = x + r1 * d; xr2 = (r2 < N) ? x + r2 * d : arc + (r2 - N) * d;
      for (j = 0; j < d; j++) {
        if (j == jr || rng_u(g) < CR) {
          double t = xi[j] + F * (xp[j] - xi[j]) + F * (xr1[j] - xr2[j]);
          if (t < LO) t = 0.5 * (LO + xi[j]); else if (t > HI) t = 0.5 * (HI + xi[j]);
          ui[j] = t;
        } else ui[j] = xi[j];
      }
      Fi[i] = F; CRi[i] = CR;
    }
    for (i = 0; i < N; i++) { fu[i] = evaluate(c, u + i * d); if (c->stop) goto done; }
    arc_size = (int)floor(arc_rate * N + 0.5); if (arc_size > arc_cap) arc_size = arc_cap;
    for (i = 0; i < N; i++) {
      if (fu[i] <= fx[i]) {
        if (fu[i] < fx[i]) {
          if (nA < arc_size) { memcpy(arc + nA * d, x + i * d, sizeof(double) * d); nA++; }
          else if (arc_size > 0) memcpy(arc + rng_int(g, nA) * d, x + i * d, sizeof(double) * d);
          SF[nS] = Fi[i]; SCR[nS] = CRi[i]; SD[nS] = fx[i] - fu[i]; nS++;
        }
        memcpy(x + i * d, u + i * d, sizeof(double) * d); fx[i] = fu[i];
      }
    }
    if (nS > 0) {
      double ws = 0.0, sF2 = 0.0, sF = 0.0, sC2 = 0.0, sC = 0.0, maxCR = 0.0;
      for (i = 0; i < nS; i++) ws += SD[i];
      for (i = 0; i < nS; i++) {
        double wgt = SD[i] / ws;
        sF2 += wgt * SF[i] * SF[i]; sF += wgt * SF[i];
        sC2 += wgt * SCR[i] * SCR[i]; sC += wgt * SCR[i];
        if (SCR[i] > maxCR) maxCR = SCR[i];
      }
      MF[mk] = sF2 / sF;
      if (MCR[mk] < 0.0 || maxCR == 0.0) MCR[mk] = -1.0; else MCR[mk] = sC2 / sC;
      mk = (mk + 1) % H;
    }
    Nnew = (int)floor(((double)(Nmin - Ninit) / (double)maxfe) * (double)(c->nfe - fe0) + Ninit + 0.5);
    if (Nnew < Nmin) Nnew = Nmin;
    if (Nnew < N) {
      for (i = 0; i < N; i++) idx[i] = i;
      sort_key = fx; qsort(idx, N, sizeof(int), cmp_idx);
      for (i = 0; i < Nnew; i++) { memcpy(u + i * d, x + idx[i] * d, sizeof(double) * d); fu[i] = fx[idx[i]]; }
      { double *t = x; x = u; u = t; t = fx; fx = fu; fu = t; }
      N = Nnew;
      arc_size = (int)floor(arc_rate * N + 0.5);
      while (nA > arc_size) { int k = rng_int(g, nA); nA--; if (k != nA) memcpy(arc + k * d, arc + nA * d, sizeof(double) * d); }
    }
    {
      double fbest = INFINITY, fworst = -INFINITY;
      for (i = 0; i < N; i++) { if (fx[i] < fbest) fbest = fx[i]; if (fx[i] > fworst) fworst = fx[i]; }
      if (stag_check(&st, fbest, c->nfe)) break;
      if (fworst - fbest <= 1e-12 * fmax(1.0, fabs(fbest))) break;
    }
  }
done:
  free(x); free(fx); free(u); free(fu); free(arc); free(Fi); free(CRi); free(SF); free(SCR); free(SD); free(idx);
}
