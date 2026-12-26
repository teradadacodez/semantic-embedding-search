#pragma once

#include <cstddef>
#include <vector>

#include "distance.h"
#include "kmeans.h"
#include "topk.h"
#include "vector_store.h"

namespace vf {

struct IvfSearchResult {
    std::vector<SearchResult> results;
    std::size_t comparisons = 0;
};

struct IvfParts {
    std::size_t dim = 0;
    Metric metric = Metric::Euclidean;
    std::vector<float> centres;
    std::vector<std::size_t> boundaries;
    std::vector<VectorId> ids;
    std::vector<float> values;
};

class IvfIndex {
public:
    IvfIndex(VectorStore store, Metric metric, const KMeansSettings& settings);

    explicit IvfIndex(IvfParts parts);

    IvfSearchResult search(const std::vector<float>& query, std::size_t k,
                           std::size_t nprobe) const;

    Metric metric() const { return metric_; }
    std::size_t dim() const { return dim_; }
    std::size_t size() const { return ids_.size(); }
    std::size_t nlist() const { return boundaries_.size() - 1; }

    const std::vector<float>& centres() const { return centres_; }
    const std::vector<std::size_t>& boundaries() const { return boundaries_; }
    const std::vector<VectorId>& ids() const { return ids_; }
    const std::vector<float>& values() const { return values_; }

private:
    std::vector<SearchResult> closest_clusters(const std::vector<float>& query,
                                               std::size_t nprobe) const;

    std::size_t dim_;
    Metric metric_;
    std::vector<float> centres_;
    std::vector<std::size_t> boundaries_;
    std::vector<VectorId> ids_;
    std::vector<float> values_;
};

}
