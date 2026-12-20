/* cma_run.c -- one CMA-ES run using N. Hansen's reference C implementation
 * (c-cmaes). Restart r uses population size lambda_default * 2^min(r,8)
 * (IPOP). Start point uniform in [-4,4]^d, initial step size 2.
 * Two settings of the reference code are changed so that a run performs no
 * file I/O and its search path depends on the seed only:
 *   - the parameter file name is set to "non", which stops cmaes_init_final()
 *     from writing actparcmaes.par at every restart;
 *   - updateCmode.maxtime = 1 switches off the rule that skips an
 *     eigendecomposition when it has used more than a share of CPU time.  */
#include <math.h>
#include <string.h>
#include "common.h"
#include "cmaes_interface.h"

void run_cmaes(ctx_t *c, rng_t *g, int restart_index) {
  const int d = c->d;
  double *x0 = malloc(sizeof(double) * d), *sd = malloc(sizeof(double) * d), *fit;
  int j, i, lambda, k = restart_index < 8 ? restart_index : 8;
  long seed = (long)(rng_next(g) % 2000000000ULL) + 1;
  cmaes_t evo;
  for (j = 0; j < d; j++) { x0[j] = -4.0 + 8.0 * rng_u(g); sd[j] = 2.0; }
  lambda = (4 + (int)(3.0 * log((double)d))) << k;
  cmaes_init_para(&evo, d, x0, sd, seed, lambda, "non");
  evo.sp.filename = strdup("non");          /* freed by cmaes_readpara_exit() */
  evo.sp.stopMaxFunEvals = 1e12;
  evo.sp.updateCmode.maxtime = 1.0;
  fit = cmaes_init_final(&evo);
  while (!cmaes_TestForTermination(&evo)) {
    double *const *pop = cmaes_SamplePopulation(&evo);
    for (i = 0; i < lambda; i++) {
      fit[i] = evaluate(c, pop[i]);
      if (c->stop) goto done;
    }
    cmaes_UpdateDistribution(&evo, fit);
  }
done:
  cmaes_exit(&evo);
  free(x0); free(sd);
}
