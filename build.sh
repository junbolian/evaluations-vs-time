#!/bin/sh
# Build the benchmark driver $BUILD/bench. Every translation unit uses the same
# optimization flags; warnings are shown for our own sources only.
set -e
cd "$(dirname "$0")"
OPT="${TF_OPT:--O3 -march=native} -std=gnu11"
INC="-Ithird_party/coco -Ithird_party/c-cmaes"
BUILD="${TF_BUILD:-build}"
mkdir -p "$BUILD"
gcc $OPT -w -c third_party/coco/coco.c -o $BUILD/coco.o
gcc $OPT -w -c third_party/c-cmaes/cmaes.c -o $BUILD/cmaes.o
for f in bench algs cma_run; do
  gcc $OPT -Wall -Wextra -Wno-unused-parameter $INC -c src/$f.c -o $BUILD/$f.o
done
gcc $OPT -o $BUILD/bench $BUILD/bench.o $BUILD/algs.o $BUILD/cma_run.o $BUILD/coco.o $BUILD/cmaes.o -lm
# bi-objective driver: COCO is compiled together with three accessors (src/coco_ext.c)
gcc $OPT -w $INC -c src/coco_ext.c -o $BUILD/coco_ext.o
for f in bench_mo algs_mo; do
  gcc $OPT -Wall -Wextra -Wno-unused-parameter $INC -c src/$f.c -o $BUILD/$f.o
done
gcc $OPT -o $BUILD/bench_mo $BUILD/bench_mo.o $BUILD/algs_mo.o $BUILD/coco_ext.o -lm
echo "built $BUILD/bench and $BUILD/bench_mo with: gcc $OPT ($(gcc -dumpfullversion))"
