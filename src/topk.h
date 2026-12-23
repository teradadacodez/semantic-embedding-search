#pragma once

#include <cstddef>
#include <vector>

#include "vector_store.h"

namespace vf {

struct SearchResult {
    VectorId id;
    float distance;
};

bool is_closer(const SearchResult& a, const SearchResult& b);

class TopK {
public:
    explicit TopK(std::size_t k);

    void offer(VectorId id, float distance);

    std::size_t size() const { return heap_.size(); }

    std::vector<SearchResult> take_sorted();

private:
    std::size_t k_;
    std::vector<SearchResult> heap_;
};

}
