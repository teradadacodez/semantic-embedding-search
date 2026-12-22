#pragma once

#include <cstddef>
#include <string>

namespace vf {

enum class Metric {
    Euclidean,
    DotProduct,
    Cosine,
};

// The raw formulas. Both pointers must refer to `dim` floats.

// Sum of squared differences. The square root is left out because it never
// changes which of two distances is smaller.
float squared_euclidean(const float* a, const float* b, std::size_t dim);

float dot_product(const float* a, const float* b, std::size_t dim);

// Result is in [-1, 1]. Throws std::invalid_argument if either vector is all
// zeros, because such a vector has no direction.
float cosine_similarity(const float* a, const float* b, std::size_t dim);

// One rule for searching with any metric: smaller means closer.
//   Euclidean  -> squared Euclidean distance
//   DotProduct -> negative dot product
//   Cosine     -> 1 - cosine similarity
float search_distance(Metric metric, const float* a, const float* b, std::size_t dim);

// Turns a search distance back into the number a person expects to see:
// the true Euclidean distance, the dot product, or the cosine similarity.
float display_value(Metric metric, float distance);

// "euclidean", "dot" and "cosine". parse_metric throws std::invalid_argument
// for any other name.
std::string metric_name(Metric metric);
Metric parse_metric(const std::string& name);

}  // namespace vf
