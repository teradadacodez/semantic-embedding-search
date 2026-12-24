#include "kmeans.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "distance.h"

using namespace vf;
using Vec = std::vector<float>;

namespace {

KMeansSettings settings_for(std::size_t clusters, std::uint64_t seed = 42) {
    KMeansSettings settings;
    settings.clusters = clusters;
    settings.seed = seed;
    return settings;
}

KMeansResult run(const Vec& values, std::size_t dim, const KMeansSettings& settings) {
    return kmeans(values.data(), values.size() / dim, dim, settings);
}

float random_between(std::mt19937_64& rng, float low, float high) {
    return low + (high - low) * static_cast<float>(rng() % 1000001) / 1000000.0f;
}

Vec random_values(std::size_t size, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    Vec values(size);
    for (float& x : values) x = random_between(rng, -1.0f, 1.0f);
    return values;
}

Vec separated_groups(std::size_t groups, std::size_t count, std::size_t dim) {
    std::mt19937_64 rng(7);
    Vec values;
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t d = 0; d < dim; ++d) {
            const float middle = d == i % groups ? 100.0f : 0.0f;
            values.push_back(middle + random_between(rng, -1.0f, 1.0f));
        }
    }
    return values;
}

void check_consistent(const Vec& values, std::size_t dim, const KMeansResult& result) {
    const std::size_t count = values.size() / dim;
    const std::size_t clusters = result.cluster_sizes.size();
    CHECK(result.cluster_of.size() == count);
    CHECK(result.centres.size() == clusters * dim);
    std::vector<std::size_t> sizes(clusters, 0);
    double inertia = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        std::vector<float> distances;
        for (std::size_t c = 0; c < clusters; ++c) {
            distances.push_back(squared_euclidean(values.data() + i * dim,
                                                  result.centres.data() + c * dim, dim));
        }
        const std::size_t own = result.cluster_of[i];
        CHECK(distances[own] == *std::min_element(distances.begin(), distances.end()));
        inertia += distances[own];
        ++sizes[own];
    }
    CHECK(sizes == result.cluster_sizes);
    CHECK_NEAR(result.final_inertia, inertia, 1e-9 * inertia);
}

void check_groups_found(const KMeansResult& result, std::size_t groups, std::size_t dim) {
    const std::vector<std::size_t>& found = result.cluster_of;
    CHECK(std::set<std::size_t>(found.begin(), found.begin() + groups).size() == groups);
    for (std::size_t i = 0; i < found.size(); ++i) {
        CHECK(found[i] == found[i % groups]);
    }
    for (std::size_t g = 0; g < groups; ++g) {
        for (std::size_t d = 0; d < dim; ++d) {
            CHECK_NEAR(result.centres[found[g] * dim + d], d == g ? 100.0 : 0.0, 0.5);
        }
    }
}

void hand_worked_example() {
    for (std::uint64_t seed = 0; seed < 20; ++seed) {
        const KMeansResult result = run({0, 2, 10, 12}, 1, settings_for(2, seed));
        Vec centres = result.centres;
        std::sort(centres.begin(), centres.end());
        CHECK((centres == Vec{1, 11}));
        CHECK(result.converged);
        CHECK_NEAR(result.final_inertia, 4.0, 0.0);
        CHECK_NEAR(result.inertia_by_round.back(), 4.0, 0.0);
    }
}

void finds_separated_groups() {
    const Vec values = separated_groups(6, 300, 8);
    for (std::uint64_t seed = 0; seed < 20; ++seed) {
        const KMeansResult result = run(values, 8, settings_for(6, seed));
        CHECK(result.converged);
        check_groups_found(result, 6, 8);
        check_consistent(values, 8, result);
    }
}

void inertia_never_rises() {
    const std::size_t dim = 6;
    const Vec values = random_values(500 * dim, 3);
    for (const std::size_t clusters : std::vector<std::size_t>{1, 2, 9, 40, 250, 500}) {
        for (std::uint64_t seed = 0; seed < 5; ++seed) {
            const KMeansResult result = run(values, dim, settings_for(clusters, seed));
            std::vector<double> curve = result.inertia_by_round;
            CHECK(!curve.empty() && curve.size() <= 20);
            curve.push_back(result.final_inertia);
            for (std::size_t i = 1; i < curve.size(); ++i) {
                CHECK(curve[i] <= curve[i - 1] + 1e-6 * curve[0]);
            }
            check_consistent(values, dim, result);
            if (clusters == 9 && seed == 0) {
                std::cout << "inertia by round:";
                for (const double inertia : result.inertia_by_round) std::cout << " " << inertia;
                std::cout << "\n";
            }
        }
    }
}

void stops_at_the_round_limit() {
    const Vec values = random_values(3000, 4);
    KMeansSettings settings = settings_for(20);
    settings.max_rounds = 2;
    const KMeansResult result = run(values, 3, settings);
    CHECK(result.inertia_by_round.size() == 2);
    CHECK(!result.converged);
    CHECK(result.final_inertia < result.inertia_by_round.back());
    check_consistent(values, 3, result);

    settings.max_rounds = 1000;
    const KMeansResult finished = run(values, 3, settings);
    CHECK(finished.converged);
    CHECK(finished.inertia_by_round.size() < 1000);
}

void same_seed_gives_same_result() {
    const Vec values = random_values(2000, 5);
    const KMeansResult first = run(values, 4, settings_for(25, 9));
    const KMeansResult again = run(values, 4, settings_for(25, 9));
    const KMeansResult other = run(values, 4, settings_for(25, 10));
    CHECK(first.centres == again.centres);
    CHECK(first.cluster_of == again.cluster_of);
    CHECK(first.inertia_by_round == again.inertia_by_round);
    CHECK(first.centres != other.centres);
}

void one_cluster_per_vector() {
    Vec values(30);
    std::iota(values.begin(), values.end(), 0.0f);
    for (std::uint64_t seed = 0; seed < 20; ++seed) {
        KMeansResult result = run(values, 1, settings_for(30, seed));
        CHECK_NEAR(result.final_inertia, 0.0, 0.0);
        std::sort(result.centres.begin(), result.centres.end());
        CHECK(result.centres == values);
    }
}

void no_cluster_is_left_empty() {
    const std::size_t count = 40;
    for (const std::size_t clusters : std::vector<std::size_t>{10, 15}) {
        for (std::uint64_t seed = 0; seed < 2000; ++seed) {
            std::mt19937_64 rng(seed);
            Vec values;
            std::set<Vec> distinct;
            for (std::size_t i = 0; i < count; ++i) {
                Vec vector;
                for (std::size_t d = 0; d < 2; ++d) {
                    const std::uint64_t a = rng() % 1000;
                    const std::uint64_t b = rng() % 1000;
                    vector.push_back(static_cast<float>(a * b));
                }
                distinct.insert(vector);
                values.insert(values.end(), vector.begin(), vector.end());
            }
            CHECK(distinct.size() >= clusters);
            for (const std::size_t max_rounds : std::vector<std::size_t>{1, 2, 3, 20}) {
                KMeansSettings settings = settings_for(clusters, seed);
                settings.max_rounds = max_rounds;
                const KMeansResult result = run(values, 2, settings);
                CHECK(std::count(result.cluster_sizes.begin(), result.cluster_sizes.end(),
                                 std::size_t{0}) == 0);
                std::vector<double> curve = result.inertia_by_round;
                curve.push_back(result.final_inertia);
                for (std::size_t i = 1; i < curve.size(); ++i) {
                    CHECK(curve[i] <= curve[i - 1] + 1e-6 * curve[0]);
                }
                check_consistent(values, 2, result);
            }
        }
    }
}

void averages_keep_their_precision() {
    const Vec values(300000, 0.1f);
    const KMeansResult result = run(values, 1, settings_for(1));
    CHECK(result.centres[0] == 0.1f);
}

void too_few_distinct_vectors_is_allowed() {
    const Vec values{5, 5, 5, 5, 8, 8, 5, 5, 8, 8};
    const KMeansResult result = run(values, 2, settings_for(4));
    CHECK_NEAR(result.final_inertia, 0.0, 0.0);
    CHECK(std::count(result.cluster_sizes.begin(), result.cluster_sizes.end(), std::size_t{0}) ==
          2);
    check_consistent(values, 2, result);
}

void learns_from_a_sample() {
    const std::size_t dim = 8;
    const Vec values = separated_groups(6, 1200, dim);
    KMeansSettings settings = settings_for(6);
    settings.training_size = 120;
    const KMeansResult sampled = run(values, dim, settings);
    check_groups_found(sampled, 6, dim);
    check_consistent(values, dim, sampled);
    CHECK(sampled.inertia_by_round.back() < 0.2 * sampled.final_inertia);
    CHECK(run(values, dim, settings).centres == sampled.centres);

    const KMeansResult full = run(values, dim, settings_for(6));
    CHECK(full.final_inertia < sampled.final_inertia);
    for (const std::size_t size : std::vector<std::size_t>{1200, 5000}) {
        settings.training_size = size;
        CHECK(run(values, dim, settings).centres == full.centres);
    }
}

void sample_never_repeats_a_vector() {
    Vec powers_of_two;
    for (int i = 0; i < 20; ++i) powers_of_two.push_back(static_cast<float>(1L << i));
    KMeansSettings settings = settings_for(1);
    settings.training_size = 10;
    settings.max_rounds = 1;
    long seen = 0;
    for (settings.seed = 0; settings.seed < 100; ++settings.seed) {
        const KMeansResult result = run(powers_of_two, 1, settings);
        const long sum = std::lround(static_cast<double>(result.centres[0]) * 10.0);
        CHECK(std::bitset<20>(static_cast<unsigned long>(sum)).count() == 10);
        seen |= sum;
    }
    CHECK(seen == (1L << 20) - 1);
}

void sample_missing_rare_vectors_leaves_no_empty_cluster() {
    Vec values(1000, 3.0f);
    for (std::size_t i = 0; i < 7; ++i) values[i * 100] = 10.0f + static_cast<float>(i);
    KMeansSettings settings = settings_for(8);
    settings.training_size = 8;
    const KMeansResult result = run(values, 1, settings);
    CHECK(std::count(result.cluster_sizes.begin(), result.cluster_sizes.end(), std::size_t{0}) ==
          0);
    CHECK_NEAR(result.final_inertia, 0.0, 0.0);
    check_consistent(values, 1, result);
}

void refuses_bad_input() {
    const Vec values{1, 2, 3, 4};
    CHECK_THROWS(run(values, 2, settings_for(3)), std::invalid_argument);
    CHECK_THROWS(run(values, 2, settings_for(0)), std::invalid_argument);
    CHECK_THROWS(kmeans(values.data(), 4, 0, settings_for(1)), std::invalid_argument);
    CHECK_THROWS(kmeans(nullptr, 0, 2, settings_for(1)), std::invalid_argument);
    KMeansSettings no_rounds = settings_for(1);
    no_rounds.max_rounds = 0;
    CHECK_THROWS(run(values, 2, no_rounds), std::invalid_argument);
    KMeansSettings small_sample = settings_for(2);
    small_sample.training_size = 1;
    CHECK_THROWS(run(values, 1, small_sample), std::invalid_argument);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS(run({1, nan}, 1, settings_for(1)), std::invalid_argument);
    CHECK_THROWS(run({3e30f, -3e30f, 0}, 1, settings_for(1)), std::invalid_argument);
}

}

int main() {
    hand_worked_example();
    finds_separated_groups();
    inertia_never_rises();
    stops_at_the_round_limit();
    same_seed_gives_same_result();
    one_cluster_per_vector();
    no_cluster_is_left_empty();
    averages_keep_their_precision();
    too_few_distinct_vectors_is_allowed();
    learns_from_a_sample();
    sample_never_repeats_a_vector();
    sample_missing_rare_vectors_leaves_no_empty_cluster();
    refuses_bad_input();
    return check::finish("test_kmeans");
}
