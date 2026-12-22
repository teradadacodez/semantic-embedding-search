#include "distance.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vf {

float squared_euclidean(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

float dot_product(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float cosine_similarity(const float* a, const float* b, std::size_t dim) {
    // Doubles keep very large or very small inputs from overflowing or
    // vanishing when they are squared.
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double x = a[i];
        const double y = b[i];
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if (norm_a == 0.0 || norm_b == 0.0) {
        throw std::invalid_argument("cosine similarity is undefined for an all-zero vector");
    }
    const double cosine = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
    // Rounding can push the result just past 1, for example to 1.0000000000000002.
    return static_cast<float>(std::clamp(cosine, -1.0, 1.0));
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

}  // namespace vf
