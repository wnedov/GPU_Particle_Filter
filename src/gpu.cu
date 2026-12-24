// GPU version: one CUDA thread per particle, with Thrust for the sums and scans.
#include "common.hpp"

#include <limits>

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/transform_reduce.h>

constexpr int THREADS_PER_BLOCK = 256;

// One random stream per particle, kept on the GPU.
using RngState = curandStatePhilox4_32_10_t;

// Plain pointers to the particle arrays, which kernels can take by value.
struct ParticleRef {
    float* x;
    float* y;
    float* theta;
    double* weight;
};

// Four per-particle contributions, or four accumulated estimate sums.
struct EstimateSums {
    double x, y, sin_sum, cos_sum;
};

// Transform: calculate the weighted contribution of particle i.
struct ParticleContribution {
    ParticleRef particles;

    __host__ __device__
    EstimateSums operator()(size_t i) const {
        double w = particles.weight[i];
        float s, c;
        sincosf(particles.theta[i], &s, &c);
        return {w * particles.x[i], w * particles.y[i], w * s, w * c};
    }
};

// Reduction: combine two contributions or partial sums, field by field.
struct AddEstimateSums {
    __host__ __device__
    EstimateSums operator()(EstimateSums a, EstimateSums b) const {
        return {a.x + b.x, a.y + b.y,
                a.sin_sum + b.sin_sum, a.cos_sum + b.cos_sum};
    }
};

struct Particles {
    thrust::device_vector<float> x, y, theta;
    thrust::device_vector<double> weight;

    explicit Particles(size_t N) : x(N), y(N), theta(N), weight(N) {}

    ParticleRef ref() {
        return {
            thrust::raw_pointer_cast(x.data()),
            thrust::raw_pointer_cast(y.data()),
            thrust::raw_pointer_cast(theta.data()),
            thrust::raw_pointer_cast(weight.data())
        };
    }

    void swap(Particles& other) {
        x.swap(other.x);
        y.swap(other.y);
        theta.swap(other.theta);
        weight.swap(other.weight);
    }
};

// Initialise RNG on GPU
__global__ void initialise_rng(RngState* states, size_t N, unsigned int seed) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    // If number of threads exceeds number of particles
    if (i >= N) {
        return;
    }

    curand_init(seed, i, 0, &states[i]);
}

// Initialises the particles with random gaussian noise
__global__ void initialise_particles(ParticleRef particles, RngState* states, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    RngState rng = states[i];

    particles.x[i] = curand_normal(&rng) * INIT_POS_STD;
    particles.y[i] = curand_normal(&rng) * INIT_POS_STD;
    particles.theta[i] = curand_normal(&rng) * INIT_THETA_STD;
    particles.weight[i] = 1.0 / static_cast<double>(N);

    // Save the advanced random state.
    states[i] = rng;
}

// Update the predictions of all particles using the motion model
__global__ void predict_kernel(ParticleRef particles, RngState* states, Control control, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    RngState rng = states[i];

    float error_dist  = curand_normal(&rng) * MOTION_DIST_STD;
    float error_angle = curand_normal(&rng) * MOTION_ANG_STD;

    // eqs of motion
    float theta = particles.theta[i];
    theta += control.dtheta + error_angle;

    float s, c;
    sincosf(theta, &s, &c);

    float dist = control.distance + error_dist;

    particles.x[i] += dist * c;
    particles.y[i] += dist * s;
    particles.theta[i] = theta;

    states[i] = rng;
}

// Update the particle weights using the error between the particle distance from landmarks
// and the noisy sensor distance from landmarks
__global__ void weight_kernel(ParticleRef particles, const Landmark* landmarks,
                              const float* measurements, size_t landmark_count, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    double weight_new = 0.0;

    for (size_t j = 0; j < landmark_count; ++j) {
        float p_dx = particles.x[i] - landmarks[j].x;
        float p_dy = particles.y[i] - landmarks[j].y;
        float particle_dist = sqrtf(p_dx * p_dx + p_dy * p_dy);

        float err = measurements[j] - particle_dist;
        weight_new -= static_cast<double>(err) * err * SENSOR_VAR_SCALING;
    }

    particles.weight[i] = weight_new;
}

// Kernel for parallel exp
__global__ void exponentiate_kernel(ParticleRef particles, double max_log_weight, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    particles.weight[i] = exp(particles.weight[i] - max_log_weight);
}

__global__ void normalise_kernel(ParticleRef particles, double total, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    particles.weight[i] /= total;

}

__global__ void resample_kernel(ParticleRef particles, ParticleRef scratch,
                                const double* cdf, double u0, size_t N) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    double step = 1.0 / static_cast<double>(N);
    double u = u0 + i * step;

    // Binary search for the first cdf[j] >= u.
    size_t low = 0;
    size_t high = N;

    while (low < high) {
        size_t mid = low + (high - low) / 2;

        if (cdf[mid] < u) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    size_t j = low < N ? low : N - 1;
    // Don't advance past the last particle.

    scratch.x[i] = particles.x[j];
    scratch.y[i] = particles.y[j];
    scratch.theta[i] = particles.theta[j];
    scratch.weight[i] = step;
}

// Host functions that launch the kernels.
void predict_particles(Particles& particles, RngState* states, Control control, size_t N, int blocks) {
    predict_kernel<<<blocks, THREADS_PER_BLOCK>>>(particles.ref(), states, control, N);

}

void update_weights(Particles& particles, const Landmark* landmarks, const float* measurements, size_t landmark_count, size_t N, int blocks) {
    weight_kernel<<<blocks, THREADS_PER_BLOCK>>>(particles.ref(), landmarks, measurements, landmark_count, N);

}

State normalise_and_estimate(Particles& particles, size_t N, int blocks) {
    // Find maximum log weight
    double max_log_weight = thrust::reduce(thrust::device, particles.weight.begin(), particles.weight.end(),
        -std::numeric_limits<double>::infinity(), thrust::maximum<double>());

    // Convert log weights
    exponentiate_kernel<<<blocks, THREADS_PER_BLOCK>>>(
        particles.ref(), max_log_weight, N
    );

    // Sum weights
    double total = thrust::reduce(thrust::device, particles.weight.begin(), particles.weight.end(), 0.0, thrust::plus<double>());

    // Normalise
    normalise_kernel<<<blocks, THREADS_PER_BLOCK>>>(
        particles.ref(), total, N
    );

    // pass particle numbers to estimation: sin, cos etc
    auto first = thrust::make_counting_iterator<size_t>(0);

    // Calculate and sum all four weighted contributions.
    EstimateSums sums = thrust::transform_reduce(
        thrust::device,
        first,
        first + N,
        ParticleContribution{particles.ref()},
        EstimateSums{0.0, 0.0, 0.0, 0.0},
        AddEstimateSums{}
    );

    return State{
        static_cast<float>(sums.x),
        static_cast<float>(sums.y),
        static_cast<float>(std::atan2(sums.sin_sum, sums.cos_sum))
    };
}

void resample(Particles& particles, Particles& scratch, thrust::device_vector<double>& cdf, size_t N, int blocks, RandomGenerator& rng) {
    std::uniform_real_distribution<double> dist(0.0, 1.0 / N);
    double u0 = dist(rng.gen);

    thrust::inclusive_scan(particles.weight.begin(), particles.weight.end(),cdf.begin());

    resample_kernel<<<blocks, THREADS_PER_BLOCK>>>(particles.ref(), scratch.ref(), thrust::raw_pointer_cast(cdf.data()), u0, N);

    particles.swap(scratch);
}

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    const size_t N = options.particles;

    Particles particles(N);
    Particles scratch(N);
    RandomGenerator robot_rng(options.seed + 100000u);
    RandomGenerator resample_rng(options.seed + 200000u);

    State true_state = initial_robot(robot_rng);
    std::vector<Record> history;
    Timings timings;

    int blocks = static_cast<int>((N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    thrust::device_vector<double> cdf(N);
    thrust::device_vector<RngState> rng_states(N);

    RngState* states = thrust::raw_pointer_cast(rng_states.data());
    thrust::device_vector<Landmark> device_landmarks(LANDMARKS.begin(), LANDMARKS.end());
    thrust::device_vector<float> device_measurements(LANDMARKS.size());

    initialise_rng<<<blocks, THREADS_PER_BLOCK>>>(states, N, options.seed);
    initialise_particles<<<blocks, THREADS_PER_BLOCK>>>(particles.ref(), states, N);
    cudaDeviceSynchronize(); // Finish initialisation before filter timing.

    // GPU timers, one between each stage.
    cudaEvent_t events[5];
    for (int i = 0; i < 5; ++i) {
        cudaEventCreate(&events[i]);
    }

    // main loop
    for (size_t t = 0; t < options.steps; ++t) {
        // Simulating the robot is not part of the filter, so it is not timed.
        motion_model(ROBOT_CONTROL, true_state, robot_rng);
        std::vector<float> measurements = sensor_meas(true_state, LANDMARKS, robot_rng);

        // Total time is measured from the CPU, including the copy to the GPU.
        auto filter_start = std::chrono::steady_clock::now();

        // transfer sensor measurements to GPU
        thrust::copy(measurements.begin(), measurements.end(), device_measurements.begin());

        cudaEventRecord(events[0]);
        predict_particles(particles, states, ROBOT_CONTROL, N, blocks);

        cudaEventRecord(events[1]);
        update_weights(particles, thrust::raw_pointer_cast(device_landmarks.data()), thrust::raw_pointer_cast(device_measurements.data()),
                       LANDMARKS.size(), N, blocks);

        cudaEventRecord(events[2]);
        State estimate = normalise_and_estimate(particles, N, blocks);

        cudaEventRecord(events[3]);
        resample(particles, scratch, cdf, N, blocks, resample_rng);

        cudaEventRecord(events[4]);
        cudaEventSynchronize(events[4]);

        auto filter_end = std::chrono::steady_clock::now();
        timings.total += std::chrono::duration<double>(filter_end - filter_start).count();

        // calculate timings
        float predict_ms, weight_ms, normalise_estimate_ms, resample_ms;
        cudaEventElapsedTime(&predict_ms, events[0], events[1]);
        cudaEventElapsedTime(&weight_ms, events[1], events[2]);
        cudaEventElapsedTime(&normalise_estimate_ms, events[2], events[3]);
        cudaEventElapsedTime(&resample_ms, events[3], events[4]);
        timings.predict += predict_ms / 1000.0;
        timings.weight += weight_ms / 1000.0;
        timings.normalise_estimate += normalise_estimate_ms / 1000.0;
        timings.resample += resample_ms / 1000.0;

        // record trajectory
        if (options.write_csv) {
            history.push_back({true_state, estimate});
        }
    }

    for (int i = 0; i < 5; ++i) {
        cudaEventDestroy(events[i]);
    }

    report("gpu", options, timings, history);
    return 0;
}
