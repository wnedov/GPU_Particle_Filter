// Baseline: one CPU thread, one particle at a time.
#include "common.hpp"

struct Particle {
    State state;
    double weight;
};

// Initialises the particles with random gaussian noise
void init_particles(std::vector<Particle>& particles, RandomGenerator& rng) {
    for (size_t i = 0; i < particles.size(); i++) {
        particles[i].state.x = rng.init_pos(rng.gen);
        particles[i].state.y = rng.init_pos(rng.gen);
        particles[i].state.theta = rng.init_theta(rng.gen);
        particles[i].weight = 1.0/particles.size();
    }
}

// Update the predictions of all particles using the motion model
void predict_particles(std::vector<Particle>& particles, const Control& control, RandomGenerator& rng) {
    for (size_t i = 0; i < particles.size(); i++) {
        motion_model(control, particles[i].state, rng);
    }
}

// Update the particle weights using the error between the particle distance from landmarks
// and the noisy sensor distance from landmarks
void update_weights(std::vector<Particle>& particles, const std::vector<Landmark>& landmarks,
        const std::vector<float>& measurements) {
    for (size_t i = 0; i < particles.size(); i++) {
        double weight_new = 0.0;
        for (size_t j = 0; j < measurements.size(); j++) {
            float p_dx = particles[i].state.x - landmarks[j].x;
            float p_dy = particles[i].state.y - landmarks[j].y;
            float particle_dist = std::sqrt(p_dx*p_dx + p_dy*p_dy);

            float err = measurements[j] - particle_dist;

            weight_new -= static_cast<double>(err) * err * SENSOR_VAR_SCALING;
        }
        particles[i].weight = weight_new;
    }
}

// Normalises the particle weights so that they add to one, since we use log weights, we must find the max first.
// Then, the current state is estimated from a weighted sum of all particle states
State normalise_and_estimate(std::vector<Particle>& particles) {
    double max_log_weight = particles[0].weight;

    for (size_t i = 1; i < particles.size(); i++) {
        if (particles[i].weight > max_log_weight) {
            max_log_weight = particles[i].weight;
        }
    }

    double total = 0.0;

    for (size_t i = 0; i < particles.size(); i++) {
        particles[i].weight = std::exp(particles[i].weight - max_log_weight);
        total += particles[i].weight;
    }

    double x_est = 0.0;
    double y_est = 0.0;
    double sin_sum = 0.0;
    double cos_sum = 0.0;

    for (size_t i = 0; i < particles.size(); i++) {
        particles[i].weight /= total;
        double w = particles[i].weight;

        float theta = particles[i].state.theta;
        float s, c;
        sincosf(theta, &s, &c);

        x_est += w * particles[i].state.x;
        y_est += w * particles[i].state.y;

        sin_sum += w * s;
        cos_sum += w * c;
    }

    float theta_est = static_cast<float>(std::atan2(sin_sum, cos_sum));
    return State{static_cast<float>(x_est), static_cast<float>(y_est), theta_est};
}

// Pick new particles according to the weights of the old particles
void resample(std::vector<Particle>& particles, std::vector<Particle>& scratch, RandomGenerator& rng) {
    size_t N = particles.size();
    double step = 1.0/N ;

    std::uniform_real_distribution<double> dist(0.0, step);
    double u0 = dist(rng.gen);

    size_t j = 0;
    double cum = particles[0].weight;

    for (size_t i = 0; i < N; i++) {
        double u = u0 + i * step;

        while (j + 1 < N && u > cum) {
            j++;
            cum += particles[j].weight;
        }

        scratch[i] = particles[j];
        scratch[i].weight = step;
    }

    particles.swap(scratch);
}

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    const size_t N = options.particles;

    std::vector<Particle> particles(N);
    std::vector<Particle> scratch(N);
    RandomGenerator rng(options.seed);
    RandomGenerator robot_rng(options.seed + 100000u);
    init_particles(particles, rng);

    State true_state = initial_robot(robot_rng);
    std::vector<Record> history;
    Timings timings;
    using Clock = std::chrono::steady_clock;
    auto seconds = [](Clock::time_point from, Clock::time_point to) { return std::chrono::duration<double>(to - from).count(); };

    for (size_t t = 0; t < options.steps; t++) {
        // Simulating the robot is not part of the filter, so it is not timed.
        motion_model(ROBOT_CONTROL, true_state, robot_rng);
        std::vector<float> measurements = sensor_meas(true_state, LANDMARKS, robot_rng);

        auto start = Clock::now();
        predict_particles(particles, ROBOT_CONTROL, rng);
        auto predicted = Clock::now();
        update_weights(particles, LANDMARKS, measurements);
        auto weighted = Clock::now();
        State estimate = normalise_and_estimate(particles);
        auto estimated = Clock::now();
        resample(particles, scratch, rng);
        auto resampled = Clock::now();

        timings.predict += seconds(start, predicted);
        timings.weight += seconds(predicted, weighted);
        timings.normalise_estimate += seconds(weighted, estimated);
        timings.resample += seconds(estimated, resampled);
        timings.total += seconds(start, resampled);
        if (options.write_csv) history.push_back({true_state, estimate});
    }

    report("sequential", options, timings, history);
    return 0;
}
