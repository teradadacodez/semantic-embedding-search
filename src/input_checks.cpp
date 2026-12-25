#include "input_checks.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vf {

namespace {

bool is_all_zero(const float* vector, std::size_t dim) {
    return std::all_of(vector, vector + dim, [](float x) { return x == 0.0f; });
}

}

void check_vectors(const VectorStore& store, Metric metric) {
    if (metric != Metric::Cosine) return;
    for (std::size_t i = 0; i < store.size(); ++i) {
        if (is_all_zero(store.vector_at(i), store.dim())) {
            throw std::invalid_argument("vector with ID " + std::to_string(store.id_at(i)) +
                                        " is all zeros, which cosine cannot compare");
        }
    }
}

void check_query(const std::vector<float>& query, std::size_t dim, Metric metric) {
    if (query.size() != dim) {
        throw std::invalid_argument("expected a query of dimension " + std::to_string(dim) +
                                    ", got " + std::to_string(query.size()));
    }
    if (!std::all_of(query.begin(), query.end(), [](float x) { return std::isfinite(x); })) {
        throw std::invalid_argument("query contains NaN or infinity");
    }
    if (metric == Metric::Cosine && is_all_zero(query.data(), query.size())) {
        throw std::invalid_argument("query is all zeros, which cosine cannot compare");
    }
}

}
