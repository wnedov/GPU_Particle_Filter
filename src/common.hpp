// Shared by all three versions: the simulated robot, its sensors, and the command line.
#pragma once

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "../external/pcg/pcg_random.hpp"
#include "../external/ziggurat/ziggurat.hpp"

#ifdef __APPLE__
#define sincosf __sincosf // macOS has it under another name.
#endif

constexpr float INIT_POS_STD    = 0.5f;
constexpr float INIT_THETA_STD  = 0.2f;
constexpr float MOTION_DIST_STD = 0.05f;
constexpr float MOTION_ANG_STD  = 0.02f;
constexpr float SENSOR_STD      = 0.10f;

// Scales squared error into a log-likelihood. The constant log term is left out
// because it cancels when the weights are normalised.
constexpr double SENSOR_VAR_SCALING = 1.0 / (2.0 * SENSOR_STD * SENSOR_STD);

struct Control {
    float distance;
    float dtheta;
};

struct State {
    float x;
    float y;
    float theta;
};

struct Landmark {
    float x;
    float y;
};

struct Record {
    State true_state;
    State estimated_state;
};

struct Timings {
    double predict = 0.0;
    double weight = 0.0;
    double normalise_estimate = 0.0;
    double resample = 0.0;
    double total = 0.0;
};

// The robot drives in a circle and measures its distance to four landmarks.
const Control ROBOT_CONTROL = {0.05f, 0.01f};
const std::vector<Landmark> LANDMARKS = {{5.0f, 5.0f}, {-5.0f, 5.0f}, {-5.0f, -5.0f}, {5.0f, -5.0f}};

// Random noise for the starting positions, the motion and the sensors.
struct RandomGenerator {
    pcg32 gen;

    cxx::ziggurat_normal_distribution<float> init_pos;
    cxx::ziggurat_normal_distribution<float> init_theta;
    cxx::ziggurat_normal_distribution<float> motion_dist;
    cxx::ziggurat_normal_distribution<float> motion_angle;
    cxx::ziggurat_normal_distribution<float> sensor;

    RandomGenerator(unsigned int seed)
        : gen(seed),
          init_pos(0.0f, INIT_POS_STD),
          init_theta(0.0f, INIT_THETA_STD),
          motion_dist(0.0f, MOTION_DIST_STD),
          motion_angle(0.0f, MOTION_ANG_STD),
          sensor(0.0f, SENSOR_STD)
    {}
};

// Moves one state by a control, with noise.
inline void motion_model(const Control& control, State& state, RandomGenerator& rng) {
    float error_dist = rng.motion_dist(rng.gen);
    float error_angle = rng.motion_angle(rng.gen);

    state.theta += control.dtheta + error_angle;
    float s, c;
    sincosf(state.theta, &s, &c);

    float dist = control.distance + error_dist;
    state.x += dist * c;
    state.y += dist * s;
}

// Noisy distance from the robot to each landmark.
inline std::vector<float> sensor_meas(const State& trueState, const std::vector<Landmark>& landmarks, RandomGenerator& rng) {
    std::vector<float> measurements;

    for (size_t i = 0; i < landmarks.size(); i++) {
        float dx = trueState.x - landmarks[i].x;
        float dy = trueState.y - landmarks[i].y;
        float d = std::sqrt(dx*dx + dy*dy) + rng.sensor(rng.gen);
        measurements.push_back(d);
    }

    return measurements;
}

inline State initial_robot(RandomGenerator& rng) {
    return {rng.init_pos(rng.gen), rng.init_pos(rng.gen), rng.init_theta(rng.gen)};
}

struct Options {
    size_t particles = 0;
    size_t steps = 1000;
    unsigned int seed = 1;
    bool write_csv = false;
};

// Usage: <program> <particles> [steps] [seed] [write_csv]
inline Options parse_options(int argc, char** argv) {
    Options options;
    try {
        if (argc >= 2) options.particles = std::stoull(argv[1]);
        if (argc >= 3) options.steps = std::stoull(argv[2]);
        if (argc >= 4) options.seed = std::stoul(argv[3]);
        if (argc >= 5) options.write_csv = std::stoul(argv[4]) != 0;
    } catch (const std::exception&) {
        options.particles = 0;
    }
    if (options.particles == 0) {
        std::cerr << "Usage: " << argv[0] << " <particles> [steps=1000] [seed=1] [write_csv=0]\n";
        std::exit(1);
    }
    return options;
}

inline void write_history_csv(const std::vector<Record>& history, const std::string& filename) {
    std::ofstream file(filename);

    if (!file) {
        std::cerr << "Could not open " << filename << "\n";
        return;
    }

    file << "step,true_x,true_y,est_x,est_y,true_theta,est_theta\n";

    for (size_t i = 0; i < history.size(); ++i) {
        file << i << ","
             << history[i].true_state.x << ","
             << history[i].true_state.y << ","
             << history[i].estimated_state.x << ","
             << history[i].estimated_state.y << ","
             << history[i].true_state.theta << ","
             << history[i].estimated_state.theta << "\n";
    }
}

inline void report(const std::string& version, const Options& options, const Timings& timings,
                   const std::vector<Record>& history) {
    double stage_sum = timings.predict + timings.weight + timings.normalise_estimate + timings.resample;

    std::cout << "version=" << version << " seed=" << options.seed << "\n";
    std::cout << "N=" << options.particles << " T=" << options.steps << "\n";
    std::cout << "predict:   " << timings.predict << " s\n";
    std::cout << "weight:    " << timings.weight << " s\n";
    std::cout << "normalise_and_estimate: " << timings.normalise_estimate << " s\n";
    std::cout << "resample:  " << timings.resample << " s\n";
    std::cout << "stage sum:  " << stage_sum << " s\n";
    std::cout << "total filter:     " << timings.total << " s\n";

    if (options.write_csv) {
        write_history_csv(history, "trajectory_" + version + "_N" + std::to_string(options.particles)
            + "_T" + std::to_string(options.steps) + "_seed" + std::to_string(options.seed) + ".csv");
    }
}
