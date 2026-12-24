#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace vf {

struct KMeansSettings {
    std::size_t clusters = 0;
    std::size_t max_rounds = 20;
    std::uint64_t seed = 42;
    std::optional<std::size_t> training_size;
};

struct KMeansResult {
    std::vector<float> centres;
    std::vector<std::size_t> cluster_of;
    std::vector<std::size_t> cluster_sizes;
    std::vector<double> inertia_by_round;
    double final_inertia = 0.0;
    bool converged = false;
};

KMeansResult kmeans(const float* values, std::size_t count, std::size_t dim,
                    const KMeansSettings& settings);

}
