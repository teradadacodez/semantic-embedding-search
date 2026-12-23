#include "topk.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace vf {

bool is_closer(const SearchResult& a, const SearchResult& b) {
    if (a.distance != b.distance) return a.distance < b.distance;
    return a.id < b.id;
}

TopK::TopK(std::size_t k) : k_(k) {
    if (k == 0) {
        throw std::invalid_argument("K must be at least 1");
    }
}

void TopK::offer(VectorId id, float distance) {
    if (std::isnan(distance)) {
        throw std::invalid_argument("distance to ID " + std::to_string(id) +
                                    " is not a number (the vector values are too large)");
    }
    const SearchResult candidate{id, distance};
    if (heap_.size() < k_) {
        heap_.push_back(candidate);
        std::push_heap(heap_.begin(), heap_.end(), is_closer);
    } else if (is_closer(candidate, heap_.front())) {
        std::pop_heap(heap_.begin(), heap_.end(), is_closer);
        heap_.back() = candidate;
        std::push_heap(heap_.begin(), heap_.end(), is_closer);
    }
}

std::vector<SearchResult> TopK::take_sorted() {
    std::sort_heap(heap_.begin(), heap_.end(), is_closer);
    return std::exchange(heap_, {});
}

}
