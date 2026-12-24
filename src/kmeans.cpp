#include "kmeans.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

#include "distance.h"

namespace vf {

namespace {

struct VectorView {
    const float* values;
    std::size_t count;
    std::size_t dim;

    const float* at(std::size_t position) const { return values + position * dim; }
};

struct Grouping {
    std::vector<std::size_t> cluster_of;
    std::vector<std::size_t> sizes;
    std::vector<float> distances;

    double inertia() const {
        double total = 0.0;
        for (const float distance : distances) total += distance;
        return total;
    }
};

std::size_t random_below(std::mt19937_64& rng, std::size_t limit) {
    return static_cast<std::size_t>(rng() % limit);
}

double random_fraction(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) / 9007199254740992.0;
}

std::vector<float> random_sample(const VectorView& vectors, std::size_t size,
                                 std::mt19937_64& rng) {
    std::vector<std::size_t> positions(vectors.count);
    std::iota(positions.begin(), positions.end(), std::size_t{0});
    std::vector<float> sample;
    sample.reserve(size * vectors.dim);
    for (std::size_t i = 0; i < size; ++i) {
        std::swap(positions[i], positions[i + random_below(rng, vectors.count - i)]);
        const float* vector = vectors.at(positions[i]);
        sample.insert(sample.end(), vector, vector + vectors.dim);
    }
    return sample;
}

std::size_t pick_by_weight(const std::vector<float>& weights, std::mt19937_64& rng) {
    double total = 0.0;
    for (const float weight : weights) total += weight;
    if (total == 0.0) return random_below(rng, weights.size());

    const double target = random_fraction(rng) * total;
    double running = 0.0;
    std::size_t picked = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (weights[i] == 0.0f) continue;
        picked = i;
        running += weights[i];
        if (running > target) break;
    }
    return picked;
}

std::vector<float> starting_centres(const VectorView& vectors, std::size_t clusters,
                                    std::mt19937_64& rng) {
    std::vector<float> centres;
    centres.reserve(clusters * vectors.dim);
    std::vector<float> nearest(vectors.count, std::numeric_limits<float>::infinity());
    std::size_t chosen = random_below(rng, vectors.count);
    for (std::size_t c = 0; c < clusters; ++c) {
        if (c > 0) chosen = pick_by_weight(nearest, rng);
        const float* centre = vectors.at(chosen);
        centres.insert(centres.end(), centre, centre + vectors.dim);
        for (std::size_t i = 0; i < vectors.count; ++i) {
            nearest[i] =
                std::min(nearest[i], squared_euclidean(vectors.at(i), centre, vectors.dim));
        }
    }
    return centres;
}

Grouping assign_to_closest(const VectorView& vectors, const std::vector<float>& centres) {
    const std::size_t clusters = centres.size() / vectors.dim;
    Grouping grouping;
    grouping.cluster_of.resize(vectors.count);
    grouping.distances.resize(vectors.count);
    grouping.sizes.resize(clusters);
    for (std::size_t i = 0; i < vectors.count; ++i) {
        std::size_t closest = 0;
        float shortest = std::numeric_limits<float>::infinity();
        for (std::size_t c = 0; c < clusters; ++c) {
            const float distance =
                squared_euclidean(vectors.at(i), centres.data() + c * vectors.dim, vectors.dim);
            if (distance < shortest) {
                shortest = distance;
                closest = c;
            }
        }
        if (!std::isfinite(shortest)) {
            throw std::invalid_argument("the vector values are too large to measure distances");
        }
        grouping.cluster_of[i] = closest;
        grouping.distances[i] = shortest;
        ++grouping.sizes[closest];
    }
    return grouping;
}

void fill_empty_clusters(const VectorView& vectors, std::vector<float>& centres,
                         Grouping& grouping) {
    while (true) {
        const auto empty =
            std::find(grouping.sizes.begin(), grouping.sizes.end(), std::size_t{0});
        const auto farthest =
            std::max_element(grouping.distances.begin(), grouping.distances.end());
        if (empty == grouping.sizes.end() || *farthest == 0.0f) return;

        const std::size_t cluster = static_cast<std::size_t>(empty - grouping.sizes.begin());
        const std::size_t position =
            static_cast<std::size_t>(farthest - grouping.distances.begin());
        float* centre = centres.data() + cluster * vectors.dim;
        std::copy_n(vectors.at(position), vectors.dim, centre);
        for (std::size_t i = 0; i < vectors.count; ++i) {
            const float distance = squared_euclidean(vectors.at(i), centre, vectors.dim);
            if (distance < grouping.distances[i]) {
                --grouping.sizes[grouping.cluster_of[i]];
                ++grouping.sizes[cluster];
                grouping.cluster_of[i] = cluster;
                grouping.distances[i] = distance;
            }
        }
    }
}

void move_centres_to_averages(const VectorView& vectors, const Grouping& grouping,
                              std::vector<float>& centres) {
    const std::size_t dim = vectors.dim;
    std::vector<double> sums(centres.size(), 0.0);
    for (std::size_t i = 0; i < vectors.count; ++i) {
        const float* vector = vectors.at(i);
        double* sum = sums.data() + grouping.cluster_of[i] * dim;
        for (std::size_t d = 0; d < dim; ++d) sum[d] += vector[d];
    }
    for (std::size_t c = 0; c < grouping.sizes.size(); ++c) {
        if (grouping.sizes[c] == 0) continue;
        const double size = static_cast<double>(grouping.sizes[c]);
        for (std::size_t d = c * dim; d < (c + 1) * dim; ++d) {
            centres[d] = static_cast<float>(sums[d] / size);
        }
    }
}

void check_input(const VectorView& vectors, const KMeansSettings& settings) {
    if (vectors.dim == 0) {
        throw std::invalid_argument("vector dimension must be at least 1");
    }
    if (settings.clusters == 0) {
        throw std::invalid_argument("number of clusters must be at least 1");
    }
    if (settings.max_rounds == 0) {
        throw std::invalid_argument("number of k-means rounds must be at least 1");
    }
    if (settings.clusters > vectors.count) {
        throw std::invalid_argument("cannot make " + std::to_string(settings.clusters) +
                                    " clusters from " + std::to_string(vectors.count) +
                                    " vectors");
    }
    if (settings.training_size && *settings.training_size < settings.clusters) {
        throw std::invalid_argument("cannot learn " + std::to_string(settings.clusters) +
                                    " clusters from a training sample of " +
                                    std::to_string(*settings.training_size) + " vectors");
    }
    if (!std::all_of(vectors.values, vectors.values + vectors.count * vectors.dim,
                     [](float x) { return std::isfinite(x); })) {
        throw std::invalid_argument("vectors to cluster contain NaN or infinity");
    }
}

}

KMeansResult kmeans(const float* values, std::size_t count, std::size_t dim,
                    const KMeansSettings& settings) {
    const VectorView all{values, count, dim};
    check_input(all, settings);

    std::mt19937_64 rng(settings.seed);
    std::vector<float> sample;
    VectorView training = all;
    if (settings.training_size && *settings.training_size < count) {
        sample = random_sample(all, *settings.training_size, rng);
        training = {sample.data(), *settings.training_size, dim};
    }

    KMeansResult result;
    result.centres = starting_centres(training, settings.clusters, rng);

    Grouping grouping;
    while (!result.converged && result.inertia_by_round.size() < settings.max_rounds) {
        const std::vector<std::size_t> previous = std::move(grouping.cluster_of);
        grouping = assign_to_closest(training, result.centres);
        fill_empty_clusters(training, result.centres, grouping);
        result.inertia_by_round.push_back(grouping.inertia());
        result.converged = grouping.cluster_of == previous;
        if (!result.converged) move_centres_to_averages(training, grouping, result.centres);
    }

    if (!result.converged || !sample.empty()) {
        grouping = assign_to_closest(all, result.centres);
        fill_empty_clusters(all, result.centres, grouping);
    }
    result.final_inertia = grouping.inertia();
    result.cluster_of = std::move(grouping.cluster_of);
    result.cluster_sizes = std::move(grouping.sizes);
    return result;
}

}
