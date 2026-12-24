# Particle filter: CPU to GPU

A particle filter that tracks a simulated robot, written three ways:

| Version | How it runs |
|---|---|
| [`sequential.cpp`](src/sequential.cpp) | One CPU thread, one particle at a time |
| [`parallel.cpp`](src/parallel.cpp) | OpenMP threads, with AVX2 handling eight particles at a time |
| [`gpu.cu`](src/gpu.cu) | CUDA, one GPU thread per particle |

## Results

Average seconds for 1,000 steps, on a cluster node with an NVIDIA A100. The parallel version used 4 CPU threads.

| Particles | Sequential | Parallel | GPU | GPU speed-up |
|---:|---:|---:|---:|---:|
| 1,000 | 0.072 | 0.046 | 0.194 | 0.4× |
| 3,000 | 0.213 | 0.092 | 0.206 | 1.0× |
| 10,000 | 0.710 | 0.239 | 0.209 | 3.4× |
| 30,000 | 2.142 | 0.676 | 0.215 | 10.0× |
| 100,000 | 7.115 | 2.367 | 0.237 | 30.0× |
| 300,000 | 21.476 | 7.012 | 0.314 | 68.3× |
| 1,000,000 | 72.893 | 18.584 | 0.591 | 123.2× |

- **Small filters are faster on the CPU.** At 1,000 particles, launching GPU work costs more than it saves.
- **Resampling holds the CPU version back.** It still runs on one thread, and takes 10.5 of the 18.6 seconds at a million particles.
- **The GPU resamples in parallel.** A prefix sum of the weights lets every particle find its replacement with its own binary search, which takes 0.18 seconds.

Every run is in [`results/benchmark.csv`](results/benchmark.csv): five seeds per size, two at a million.

## How it works

The robot drives in a circle and measures its distance to four landmarks, with noise. Each step:

1. **Predict:** move every particle by the same control, plus random noise.
2. **Weight:** compare each particle's distances to the landmarks with the measured ones.
3. **Normalise and estimate:** scale the weights to sum to one, then average the particles.
4. **Resample:** copy likely particles and drop unlikely ones.

## Build and run

| Target | Needs |
|---|---|
| `make sequential` | A C++17 compiler |
| `make parallel` | An x86 CPU with AVX2, OpenMP and [SLEEF](https://sleef.org) (3.6.1 was used) |
| `make gpu` | CUDA (11.1 was used) |

If SLEEF is not installed system-wide, add `SLEEF_DIR=/path/to/sleef`.

```bash
make sequential
./build/sequential 10000 1000 1 1   # particles, steps, seed, save the path as CSV
python scripts/visualise.py         # needs numpy, pandas and matplotlib
scripts/benchmark.sh sequential     # repeat the timings above
```

The parallel version needs a particle count divisible by 8.

## Libraries

- [PCG](https://www.pcg-random.org) random numbers, Apache 2.0 or MIT, in `external/pcg`
- Ziggurat normal sampling by snsinfu, Boost licence, in `external/ziggurat`
- [SLEEF](https://sleef.org) vectorised maths, Boost licence, installed separately
