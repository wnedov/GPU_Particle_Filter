#!/bin/bash
# Times one version over the particle counts in results/benchmark.csv.
# Usage: scripts/benchmark.sh sequential|parallel|gpu   (set OMP_NUM_THREADS for parallel)
set -euo pipefail
cd "$(dirname "$0")/.."
version=${1:?Usage: scripts/benchmark.sh sequential|parallel|gpu}
make "$version"
for particles in 1000 3000 10000 30000 100000 300000 1000000; do
    runs=5
    if (( particles == 1000000 )); then runs=2; fi
    for (( seed = 1; seed <= runs; seed++ )); do
        "build/$version" "$particles" 1000 "$seed"
    done
done
