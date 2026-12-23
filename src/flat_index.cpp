#include "flat_index.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace vf {

namespace {

bool is_all_zero(const float* vector, std::size_t dim) {
    return std::all_of(vector, vector + dim, [](float x) { return x == 0.0f; });
}

}

FlatIndex::FlatIndex(VectorStore store, Metric metric)
    : store_(std::move(store)), metric_(metric) {
    if (metric_ != Metric::Cosine) return;
    for (std::size_t i = 0; i < store_.size(); ++i) {
        if (is_all_zero(store_.vector_at(i), store_.dim())) {
            throw std::invalid_argument("vector with ID " + std::to_string(store_.id_at(i)) +
                                        " is all zeros, which cosine cannot compare");
        }
    }
}

std::vector<SearchResult> FlatIndex::search(const std::vector<float>& query,
                                            std::size_t k) const {
    if (query.size() != dim()) {
        throw std::invalid_argument("expected a query of dimension " + std::to_string(dim()) +
                                    ", got " + std::to_string(query.size()));
    }
    if (!std::all_of(query.begin(), query.end(), [](float x) { return std::isfinite(x); })) {
        throw std::invalid_argument("query contains NaN or infinity");
    }
    if (metric_ == Metric::Cosine && is_all_zero(query.data(), query.size())) {
        throw std::invalid_argument("query is all zeros, which cosine cannot compare");
    }

    TopK top(k);
    const float* vector = store_.data();
    for (const VectorId id : store_.ids()) {
        top.offer(id, search_distance(metric_, query.data(), vector, dim()));
        vector += dim();
    }
    return top.take_sorted();
}

}
