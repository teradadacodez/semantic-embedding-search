#include "distance.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vf {

namespace {

constexpr std::size_t lanes = 8;

}

float squared_euclidean(const float* a, const float* b, std::size_t dim) {
    float sums[lanes] = {};
    const std::size_t whole = dim - dim % lanes;
    for (std::size_t i = 0; i < whole; i += lanes) {
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            const float diff = a[i + lane] - b[i + lane];
            sums[lane] += diff * diff;
        }
    }
    float sum = 0.0f;
    for (std::size_t i = whole; i < dim; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    for (const float part : sums) sum += part;
    return sum;
}

float dot_product(const float* a, const float* b, std::size_t dim) {
    float sums[lanes] = {};
    const std::size_t whole = dim - dim % lanes;
    for (std::size_t i = 0; i < whole; i += lanes) {
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            sums[lane] += a[i + lane] * b[i + lane];
        }
    }
    float sum = 0.0f;
    for (std::size_t i = whole; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    for (const float part : sums) sum += part;
    return sum;
}

float cosine_similarity(const float* a, const float* b, std::size_t dim) {
    double dots[lanes] = {};
    double norms_a[lanes] = {};
    double norms_b[lanes] = {};
    const std::size_t whole = dim - dim % lanes;
    for (std::size_t i = 0; i < whole; i += lanes) {
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            const double x = a[i + lane];
            const double y = b[i + lane];
            dots[lane] += x * y;
            norms_a[lane] += x * x;
            norms_b[lane] += y * y;
        }
    }
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (std::size_t i = whole; i < dim; ++i) {
        const double x = a[i];
        const double y = b[i];
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        dot += dots[lane];
        norm_a += norms_a[lane];
        norm_b += norms_b[lane];
    }
    if (norm_a == 0.0 || norm_b == 0.0) {
        throw std::invalid_argument("cosine similarity is undefined for an all-zero vector");
    }
    const double cosine = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
    return static_cast<float>(std::clamp(cosine, -1.0, 1.0));
}

void scale_to_unit_length(float* vector, std::size_t dim) {
    double sum = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double x = vector[i];
        sum += x * x;
    }
    if (sum == 0.0) {
        throw std::invalid_argument("an all-zero vector cannot be scaled to length 1");
    }
    const double length = std::sqrt(sum);
    for (std::size_t i = 0; i < dim; ++i) {
        vector[i] = static_cast<float>(vector[i] / length);
    }
}

float search_distance(Metric metric, const float* a, const float* b, std::size_t dim) {
    switch (metric) {
        case Metric::Euclidean:
            return squared_euclidean(a, b, dim);
        case Metric::DotProduct:
            return -dot_product(a, b, dim);
        case Metric::Cosine:
            return 1.0f - cosine_similarity(a, b, dim);
    }
    throw std::invalid_argument("unknown metric");
}

float display_value(Metric metric, float distance) {
    switch (metric) {
        case Metric::Euclidean:
            return std::sqrt(distance);
        case Metric::DotProduct:
            return -distance;
        case Metric::Cosine:
            return 1.0f - distance;
    }
    throw std::invalid_argument("unknown metric");
}

std::string metric_name(Metric metric) {
    switch (metric) {
        case Metric::Euclidean:
            return "euclidean";
        case Metric::DotProduct:
            return "dot";
        case Metric::Cosine:
            return "cosine";
    }
    throw std::invalid_argument("unknown metric");
}

Metric parse_metric(const std::string& name) {
    if (name == "euclidean") return Metric::Euclidean;
    if (name == "dot") return Metric::DotProduct;
    if (name == "cosine") return Metric::Cosine;
    throw std::invalid_argument("unknown metric '" + name + "' (use euclidean, dot or cosine)");
}

}
