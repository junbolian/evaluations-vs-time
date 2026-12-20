/* coco_ext.c -- the COCO library plus three accessors for values that the
 * bi-objective suite keeps internally: the ideal point, the nadir point and
 * the reference hypervolume of a problem (the best known value shipped with
 * COCO, in the objective space normalised by ideal and nadir).              */
#include "coco.c"

const double *tf_biobj_ideal(const coco_problem_t *p) { return p->best_value; }
const double *tf_biobj_nadir(const coco_problem_t *p) { return p->nadir_value; }
double tf_biobj_reference_hv(const coco_problem_t *p) {
  double v = 1.0;
  suite_biobj_get_best_hyp_value(1, p->problem_id, &v);
  return v;
}
