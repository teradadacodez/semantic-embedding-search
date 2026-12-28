#include "distance.h"

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.h"

using namespace vf;
using Vec = std::vector<float>;

namespace {

void hand_worked_example() {
    const Vec a{1, 2, 3};
    const Vec b{4, 6, 8};
    CHECK_NEAR(squared_euclidean(a.data(), b.data(), 3), 50.0, 1e-5);
    CHECK_NEAR(dot_product(a.data(), b.data(), 3), 40.0, 1e-5);
    CHECK_NEAR(cosine_similarity(a.data(), b.data(), 3), 0.992583, 1e-6);
}

void special_directions() {
    const Vec x{3, 0};
    const Vec y{0, 5};
    const Vec minus_x{-6, 0};

    CHECK_NEAR(squared_euclidean(x.data(), x.data(), 2), 0.0, 0.0);
    CHECK_NEAR(cosine_similarity(x.data(), x.data(), 2), 1.0, 1e-7);
    CHECK_NEAR(dot_product(x.data(), y.data(), 2), 0.0, 0.0);
    CHECK_NEAR(cosine_similarity(x.data(), y.data(), 2), 0.0, 1e-7);
    CHECK_NEAR(cosine_similarity(x.data(), minus_x.data(), 2), -1.0, 1e-7);
}

void cosine_ignores_length() {
    const Vec a{1, 2, 3};
    const Vec huge{1e30f, 2e30f, 3e30f};
    const Vec tiny{1e-30f, 2e-30f, 3e-30f};
    CHECK_NEAR(cosine_similarity(a.data(), huge.data(), 3), 1.0, 1e-6);
    CHECK_NEAR(cosine_similarity(a.data(), tiny.data(), 3), 1.0, 1e-6);
}

void zero_vector_has_no_cosine() {
    const Vec zero{0, 0};
    const Vec x{1, 0};
    CHECK_THROWS(cosine_similarity(zero.data(), x.data(), 2), std::invalid_argument);
    CHECK_THROWS(cosine_similarity(x.data(), zero.data(), 2), std::invalid_argument);
}

void scaling_gives_length_one() {
    Vec exact{3, 0, -4};
    scale_to_unit_length(exact.data(), exact.size());
    CHECK((exact == Vec{0.6f, 0.0f, -0.8f}));

    const Vec original{1, -2, 3};
    for (const float factor : {1.0f, 1e30f, 1e-30f}) {
        Vec scaled = original;
        for (float& x : scaled) x *= factor;
        scale_to_unit_length(scaled.data(), scaled.size());
        CHECK_NEAR(dot_product(scaled.data(), scaled.data(), scaled.size()), 1.0, 1e-6);
        CHECK_NEAR(cosine_similarity(scaled.data(), original.data(), scaled.size()), 1.0, 1e-6);
    }

    Vec zero{0, 0};
    CHECK_THROWS(scale_to_unit_length(zero.data(), zero.size()), std::invalid_argument);
}

void every_length_matches_reference() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    for (std::size_t dim = 1; dim <= 40; ++dim) {
        Vec a(dim);
        Vec b(dim);
        double squared = 0.0;
        double dot = 0.0;
        double norm_a = 0.0;
        double norm_b = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            a[i] = value(rng);
            b[i] = value(rng);
            const double diff = static_cast<double>(a[i]) - b[i];
            squared += diff * diff;
            dot += static_cast<double>(a[i]) * b[i];
            norm_a += static_cast<double>(a[i]) * a[i];
            norm_b += static_cast<double>(b[i]) * b[i];
        }
        CHECK_NEAR(squared_euclidean(a.data(), b.data(), dim), squared, 1e-5);
        CHECK_NEAR(dot_product(a.data(), b.data(), dim), dot, 1e-5);
        CHECK_NEAR(cosine_similarity(a.data(), b.data(), dim),
                   dot / std::sqrt(norm_a * norm_b), 1e-6);
    }
}

void every_position_counts_once() {
    for (std::size_t dim = 1; dim <= 40; ++dim) {
        for (std::size_t i = 0; i < dim; ++i) {
            Vec spike(dim);
            spike[i] = 3.0f;
            const Vec zero(dim);
            const Vec ones(dim, 1.0f);
            CHECK(squared_euclidean(spike.data(), zero.data(), dim) == 9.0f);
            CHECK(dot_product(spike.data(), ones.data(), dim) == 3.0f);
            CHECK_NEAR(cosine_similarity(spike.data(), ones.data(), dim),
                       1.0 / std::sqrt(static_cast<double>(dim)), 1e-6);
        }
    }
}

void swapping_the_vectors_changes_nothing() {
    std::mt19937 rng(8);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    for (std::size_t dim = 1; dim <= 40; ++dim) {
        Vec a(dim);
        Vec b(dim);
        for (float& x : a) x = value(rng);
        for (float& x : b) x = value(rng);
        for (Metric metric : {Metric::Euclidean, Metric::DotProduct, Metric::Cosine}) {
            CHECK(search_distance(metric, a.data(), b.data(), dim) ==
                  search_distance(metric, b.data(), a.data(), dim));
        }
    }
}

void smaller_means_closer_for_every_metric() {
    const Vec query{1, 1};
    const Vec nearby{2, 2};
    const Vec distant{-3, 1};
    for (Metric metric : {Metric::Euclidean, Metric::DotProduct, Metric::Cosine}) {
        CHECK(search_distance(metric, query.data(), nearby.data(), 2) <
              search_distance(metric, query.data(), distant.data(), 2));
    }
}

void display_restores_the_real_value() {
    const Vec a{1, 2, 3};
    const Vec b{4, 6, 8};
    const auto shown = [&](Metric m) {
        return display_value(m, search_distance(m, a.data(), b.data(), 3));
    };
    CHECK_NEAR(shown(Metric::Euclidean), 7.071068, 1e-5);
    CHECK_NEAR(shown(Metric::DotProduct), 40.0, 1e-5);
    CHECK_NEAR(shown(Metric::Cosine), 0.992583, 1e-6);
}

void metric_names_round_trip() {
    for (Metric metric : {Metric::Euclidean, Metric::DotProduct, Metric::Cosine}) {
        CHECK(parse_metric(metric_name(metric)) == metric);
    }
    CHECK_THROWS(parse_metric("manhattan"), std::invalid_argument);
}

}

int main() {
    hand_worked_example();
    special_directions();
    cosine_ignores_length();
    zero_vector_has_no_cosine();
    scaling_gives_length_one();
    every_length_matches_reference();
    every_position_counts_once();
    swapping_the_vectors_changes_nothing();
    smaller_means_closer_for_every_metric();
    display_restores_the_real_value();
    metric_names_round_trip();
    return check::finish("test_distance");
}
