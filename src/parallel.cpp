// CPU version: OpenMP threads, with AVX2 handling eight particles at a time.
#include "common.hpp"

#include <immintrin.h>
#include <omp.h>
#include <sleef.h>

// The two 128-bit halves are combined first, then the two values left.
inline double horizontal_sum(__m256d v) {
    __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
}

inline double horizontal_max(__m256d v) {
    __m128d pair = _mm_max_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_max_sd(pair, _mm_unpackhi_pd(pair, pair)));
}

// SoA: keep each particle field in its own contiguous array.
struct ParticleArrays {
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> theta;
    std::vector<double> weight;

    explicit ParticleArrays(size_t n) : x(n), y(n), theta(n), weight(n) {}

    size_t size() const { return weight.size(); }

    void swap(ParticleArrays& other) {
        x.swap(other.x);
        y.swap(other.y);
        theta.swap(other.theta);
        weight.swap(other.weight);
    }
};

// Initialises the particles with random gaussian noise
void init_particles(ParticleArrays& particles, RandomGenerator& rng) {
    #pragma omp for
    for (size_t i = 0; i < particles.size(); i++) {
        particles.x[i] = rng.init_pos(rng.gen);
        particles.y[i] = rng.init_pos(rng.gen);
        particles.theta[i] = rng.init_theta(rng.gen);
        particles.weight[i] = 1.0/particles.size();
    }
}

// SIMD overload for eight particles.
void motion_model(const Control& control, ParticleArrays& particles, size_t i,  RandomGenerator& rng) {
    float error_dist[8] = {0};
    float error_angle[8] = {0};

    for (int lane = 0; lane < 8; lane++) {
        error_dist[lane] = rng.motion_dist(rng.gen);
        error_angle[lane] = rng.motion_angle(rng.gen);
    }

    __m256 theta = _mm256_loadu_ps(&particles.theta[i]);
    __m256 errorvec = _mm256_loadu_ps(error_angle);
    __m256 control_theta = _mm256_set1_ps(control.dtheta);
    __m256 x = _mm256_loadu_ps(&particles.x[i]);
    __m256 y = _mm256_loadu_ps(&particles.y[i]);

    theta = _mm256_add_ps(theta,_mm256_add_ps(control_theta, errorvec));

    Sleef___m256_2 sc = Sleef_sincosf8_u10avx2(theta); // vectorised sincos

    __m256 dist = _mm256_add_ps(
        _mm256_set1_ps(control.distance), _mm256_loadu_ps(error_dist));

    x = _mm256_add_ps(x, _mm256_mul_ps(dist, sc.y)); // x += dist * cos
    y = _mm256_add_ps(y, _mm256_mul_ps(dist, sc.x)); // y += dist * sin

    _mm256_storeu_ps(&particles.x[i], x);
    _mm256_storeu_ps(&particles.y[i], y);
    _mm256_storeu_ps(&particles.theta[i], theta);
}

// Update the predictions of all particles using the motion model
void predict_particles(ParticleArrays& particles, const Control& control, RandomGenerator& rng) {
    #pragma omp for
    for (size_t i = 0; i < particles.size(); i+=8) {
        motion_model(control, particles, i, rng);
    }
}

// Update the particle weights using the error between the particle distance from landmarks
// and the noisy sensor distance from landmarks
void update_weights(ParticleArrays& particles,
        const std::vector<Landmark>& landmarks, const std::vector<float>& measurements) {
    // Benchmark particle counts are all divisible by eight.
    const size_t blocks = particles.size() / 8;
    #pragma omp for
    for (size_t block = 0; block < blocks; ++block) {
        size_t i = block * 8;
        __m256 px = _mm256_loadu_ps(&particles.x[i]);
        __m256 py = _mm256_loadu_ps(&particles.y[i]);

        __m256d weight_lo = _mm256_setzero_pd();
        __m256d weight_hi = _mm256_setzero_pd();
        __m256d scale = _mm256_set1_pd(SENSOR_VAR_SCALING);

        for (size_t j = 0; j < measurements.size(); j++) {
            __m256 landx = _mm256_set1_ps(landmarks[j].x); // Repeat this coordinate in all eight lanes.
            __m256 landy = _mm256_set1_ps(landmarks[j].y);
            __m256 meas  = _mm256_set1_ps(measurements[j]);

            __m256 dx = _mm256_sub_ps(px, landx);
            __m256 dy = _mm256_sub_ps(py, landy);

            __m256 distance = _mm256_sqrt_ps(
                _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)));

            __m256 err = _mm256_sub_ps(meas, distance);

            __m256d err_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(err)); // extract lower 4 and cast to double
            __m256d err_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(err, 1)); // extract upper 4 and cast to double

            weight_lo = _mm256_sub_pd(weight_lo,_mm256_mul_pd(_mm256_mul_pd(err_lo, err_lo), scale));

            weight_hi = _mm256_sub_pd(weight_hi,_mm256_mul_pd(_mm256_mul_pd(err_hi, err_hi), scale));
        }
        _mm256_storeu_pd(&particles.weight[i],     weight_lo);
        _mm256_storeu_pd(&particles.weight[i + 4], weight_hi);
    }
}

// Normalises the particle weights so that they add to one, since we use log weights, we must find the max first.
// Then, the current state is estimated from a weighted sum of all particle states
State normalise_and_estimate(ParticleArrays& particles,
        double& max_log_weight, double& total,
        double& x_est, double& y_est, double& sin_sum, double& cos_sum) {
    #pragma omp single
    {
        max_log_weight = particles.weight[0];
        total = 0.0;
        x_est = 0.0;
        y_est = 0.0;
        sin_sum = 0.0;
        cos_sum = 0.0;
    }

    // Compare the maximum log weight between threads
    __m256d max4 = _mm256_set1_pd(max_log_weight);

    #pragma omp for
    for (size_t i = 0; i < particles.size(); i += 4) { // 4 doubles per vec
        __m256d comp = _mm256_loadu_pd(&particles.weight[i]);
        max4 = _mm256_max_pd(max4, comp);
    }

    double local_max = horizontal_max(max4);

    // Combine thread results once per thread.
     #pragma omp critical
    {
        if (local_max > max_log_weight)
            max_log_weight = local_max;
    }

    #pragma omp barrier

    __m256d maxw = _mm256_set1_pd(max_log_weight);
    __m256d sum4 = _mm256_setzero_pd();
    #pragma omp for
    for (size_t i = 0; i < particles.size(); i+=4) {
        __m256d logw = _mm256_loadu_pd(&particles.weight[i]);
        __m256d w = Sleef_expd4_u10avx2(_mm256_sub_pd(logw, maxw));
        _mm256_storeu_pd(&particles.weight[i], w); // unlog weights and store them
        sum4 = _mm256_add_pd(sum4, w);
    }

    double local_sum = horizontal_sum(sum4);

    // Combine one scalar per thread.
    #pragma omp critical
    {
        total += local_sum;
    }

    #pragma omp barrier

    __m256d totalvec = _mm256_set1_pd(total);
    __m256d xsum4 = _mm256_setzero_pd();
    __m256d ysum4 = _mm256_setzero_pd();
    __m256d sinsum4 = _mm256_setzero_pd();
    __m256d cossum4 = _mm256_setzero_pd();

    #pragma omp for
    for (size_t i = 0; i < particles.size(); i+=4) {
        __m256d w = _mm256_loadu_pd(&particles.weight[i]);
        w = _mm256_div_pd(w, totalvec);
        _mm256_storeu_pd(&particles.weight[i], w);

        __m256d x = _mm256_cvtps_pd(_mm_loadu_ps(&particles.x[i]));
        __m256d y = _mm256_cvtps_pd(_mm_loadu_ps(&particles.y[i]));

        // Calculate sine and cosine for four float angles.
        __m128 theta = _mm_loadu_ps(&particles.theta[i]);
        auto sc = Sleef_sincosf4_u10sse2(theta);

        __m256d s = _mm256_cvtps_pd(sc.x);
        __m256d c = _mm256_cvtps_pd(sc.y);

        // Weighted sums.
        xsum4   = _mm256_add_pd(xsum4,   _mm256_mul_pd(w, x));
        ysum4   = _mm256_add_pd(ysum4,   _mm256_mul_pd(w, y));
        sinsum4 = _mm256_add_pd(sinsum4, _mm256_mul_pd(w, s));
        cossum4 = _mm256_add_pd(cossum4, _mm256_mul_pd(w, c));
    }

    double localx = horizontal_sum(xsum4);
    double localy = horizontal_sum(ysum4);
    double localsin = horizontal_sum(sinsum4);
    double localcos = horizontal_sum(cossum4);

    // Combine each thread's four horizontal sums once.
    #pragma omp critical
    {
        x_est += localx;
        y_est += localy;
        sin_sum += localsin;
        cos_sum += localcos;
    }

    #pragma omp barrier
    float theta_est = static_cast<float>(std::atan2(sin_sum, cos_sum));
    return State{static_cast<float>(x_est), static_cast<float>(y_est), theta_est};
}

// Pick new particles according to the weights of the old particles
void resample(ParticleArrays& particles, ParticleArrays& scratch, RandomGenerator& rng) {
    size_t N = particles.size();
    double step = 1.0/N ;

    std::uniform_real_distribution<double> dist(0.0, step);
    double u0 = dist(rng.gen);

    size_t j = 0;
    double cum = particles.weight[0];

    for (size_t i = 0; i < N; i++) {
        double u = u0 + i * step;

        while (j + 1 < N && u > cum) {
            j++;
            cum += particles.weight[j];
        }

        scratch.x[i] = particles.x[j];
        scratch.y[i] = particles.y[j];
        scratch.theta[i] = particles.theta[j];
        scratch.weight[i] = step;
    }

    particles.swap(scratch);
}

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    const size_t N = options.particles;
    if (N % 8 != 0) {
        std::cerr << "The AVX2 version needs a particle count divisible by 8.\n";
        return 1;
    }

    ParticleArrays particles(N);
    ParticleArrays scratch(N);
    RandomGenerator robot_rng(options.seed + 100000u);
    RandomGenerator resample_rng(options.seed + 200000u);

    State true_state = initial_robot(robot_rng);
    std::vector<Record> history;
    Timings timings;

    // Shared between threads.
    std::vector<float> measurements;
    double max_log_weight = 0.0, total = 0.0;
    double x_est = 0.0, y_est = 0.0, sin_sum = 0.0, cos_sum = 0.0;
    std::chrono::steady_clock::time_point filter_start, start;

    #pragma omp parallel
    {
        RandomGenerator rng(options.seed + static_cast<unsigned int>(omp_get_thread_num()));
        init_particles(particles, rng);

        // estimate loop
        for (size_t t = 0; t < options.steps; t++) {
            // Simulate real robot, not counted under particle filter timings
            #pragma omp single
            {
                motion_model(ROBOT_CONTROL, true_state, robot_rng);
                measurements = sensor_meas(true_state, LANDMARKS, robot_rng);
                filter_start = std::chrono::steady_clock::now();
                start = filter_start;
            }

            predict_particles(particles, ROBOT_CONTROL, rng);
            #pragma omp single
            {
                auto end = std::chrono::steady_clock::now();
                timings.predict += std::chrono::duration<double>(end - start).count();
                start = end;
            }

            update_weights(particles, LANDMARKS, measurements);
            #pragma omp single
            {
                auto end = std::chrono::steady_clock::now();
                timings.weight += std::chrono::duration<double>(end - start).count();
                start = end;
            }

            State estimate = normalise_and_estimate(particles,
                max_log_weight, total, x_est, y_est, sin_sum, cos_sum);
            #pragma omp single
            {
                auto end = std::chrono::steady_clock::now();
                timings.normalise_estimate += std::chrono::duration<double>(end - start).count();
                start = end;

                resample(particles, scratch, resample_rng);
                auto filter_end = std::chrono::steady_clock::now();
                timings.resample += std::chrono::duration<double>(filter_end - start).count();
                timings.total += std::chrono::duration<double>(filter_end - filter_start).count();

                //record trajectory
                if (options.write_csv) {
                    history.push_back({true_state, estimate});
                }
            }
        }
    }

    report("parallel", options, timings, history);
    return 0;
}
