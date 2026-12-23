#pragma once

#include <cstddef>
#include <vector>

#include "distance.h"
#include "topk.h"
#include "vector_store.h"

namespace vf {

class FlatIndex {
public:
    FlatIndex(VectorStore store, Metric metric);

    std::vector<SearchResult> search(const std::vector<float>& query, std::size_t k) const;

    Metric metric() const { return metric_; }
    std::size_t dim() const { return store_.dim(); }
    std::size_t size() const { return store_.size(); }
    const VectorStore& store() const { return store_; }

private:
    VectorStore store_;
    Metric metric_;
};

}
