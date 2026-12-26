#include "flat_index.h"

#include <utility>

#include "input_checks.h"

namespace vf {

FlatIndex::FlatIndex(VectorStore store, Metric metric)
    : store_(std::move(store)), metric_(metric) {
    check_vectors(store_.ids(), store_.data(), dim(), metric_);
}

std::vector<SearchResult> FlatIndex::search(const std::vector<float>& query,
                                            std::size_t k) const {
    check_query(query, dim(), metric_);

    TopK top(k);
    const float* vector = store_.data();
    for (const VectorId id : store_.ids()) {
        top.offer(id, search_distance(metric_, query.data(), vector, dim()));
        vector += dim();
    }
    return top.take_sorted();
}

}
