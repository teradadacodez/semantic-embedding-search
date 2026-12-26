#include "ivf_index.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "input_checks.h"

namespace vf {

namespace {

std::vector<float> scaled_copy(const VectorStore& store) {
    std::vector<float> scaled(store.data(), store.data() + store.size() * store.dim());
    for (std::size_t i = 0; i < store.size(); ++i) {
        scale_to_unit_length(scaled.data() + i * store.dim(), store.dim());
    }
    return scaled;
}

std::vector<std::size_t> boundaries_from(const std::vector<std::size_t>& sizes) {
    std::vector<std::size_t> boundaries(sizes.size() + 1, 0);
    std::partial_sum(sizes.begin(), sizes.end(), boundaries.begin() + 1);
    return boundaries;
}

bool all_finite(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
}

void check_shape(const std::vector<float>& values, std::size_t count, std::size_t dim,
                 const std::string& what) {
    if (values.size() % dim != 0 || values.size() / dim != count) {
        throw std::invalid_argument(std::to_string(values.size()) + " values do not form " +
                                    std::to_string(count) + " " + what + " of dimension " +
                                    std::to_string(dim));
    }
    if (!all_finite(values)) {
        throw std::invalid_argument("the " + what + " contain NaN or infinity");
    }
}

void check_parts(const IvfParts& parts) {
    if (parts.dim == 0) {
        throw std::invalid_argument("vector dimension must be at least 1");
    }
    if (parts.boundaries.size() < 2) {
        throw std::invalid_argument("an IVF index needs at least one cluster");
    }
    if (parts.boundaries.front() != 0 || parts.boundaries.back() != parts.ids.size() ||
        !std::is_sorted(parts.boundaries.begin(), parts.boundaries.end())) {
        throw std::invalid_argument("the cluster boundaries do not rise from 0 to " +
                                    std::to_string(parts.ids.size()));
    }
    check_shape(parts.centres, parts.boundaries.size() - 1, parts.dim, "centres");
    check_shape(parts.values, parts.ids.size(), parts.dim, "vectors");

    std::vector<VectorId> sorted = parts.ids;
    std::sort(sorted.begin(), sorted.end());
    const auto repeat = std::adjacent_find(sorted.begin(), sorted.end());
    if (repeat != sorted.end()) {
        throw std::invalid_argument("ID " + std::to_string(*repeat) + " appears more than once");
    }
    check_vectors(parts.ids, parts.values.data(), parts.dim, parts.metric);
}

}

IvfIndex::IvfIndex(VectorStore store, Metric metric, const KMeansSettings& settings)
    : dim_(store.dim()), metric_(metric) {
    check_vectors(store.ids(), store.data(), dim_, metric_);

    const std::vector<VectorId> ids = store.ids();
    std::vector<float> scaled;
    if (metric_ == Metric::Cosine) {
        scaled = scaled_copy(store);
        store = VectorStore(dim_);
    }
    const float* vectors = metric_ == Metric::Cosine ? scaled.data() : store.data();

    KMeansResult clusters = kmeans(vectors, ids.size(), dim_, settings);
    centres_ = std::move(clusters.centres);
    boundaries_ = boundaries_from(clusters.cluster_sizes);

    ids_.resize(ids.size());
    values_.resize(ids.size() * dim_);
    std::vector<std::size_t> next(boundaries_.begin(), boundaries_.end() - 1);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const std::size_t position = next[clusters.cluster_of[i]]++;
        ids_[position] = ids[i];
        std::copy_n(vectors + i * dim_, dim_, values_.data() + position * dim_);
    }
}

IvfIndex::IvfIndex(IvfParts parts) : dim_(parts.dim), metric_(parts.metric) {
    check_parts(parts);
    centres_ = std::move(parts.centres);
    boundaries_ = std::move(parts.boundaries);
    ids_ = std::move(parts.ids);
    values_ = std::move(parts.values);
}

std::vector<SearchResult> IvfIndex::closest_clusters(const std::vector<float>& query,
                                                     std::size_t nprobe) const {
    TopK closest(std::min(nprobe, nlist()));
    for (std::size_t c = 0; c < nlist(); ++c) {
        if (boundaries_[c] == boundaries_[c + 1]) continue;
        closest.offer(static_cast<VectorId>(c),
                      squared_euclidean(query.data(), centres_.data() + c * dim_, dim_));
    }
    return closest.take_sorted();
}

IvfSearchResult IvfIndex::search(const std::vector<float>& query, std::size_t k,
                                 std::size_t nprobe) const {
    check_query(query, dim_, metric_);
    if (nprobe == 0) {
        throw std::invalid_argument("nprobe must be at least 1");
    }

    std::vector<float> target = query;
    if (metric_ == Metric::Cosine) scale_to_unit_length(target.data(), dim_);

    TopK top(k);
    IvfSearchResult found;
    for (const SearchResult& cluster : closest_clusters(target, nprobe)) {
        const std::size_t c = static_cast<std::size_t>(cluster.id);
        for (std::size_t i = boundaries_[c]; i < boundaries_[c + 1]; ++i) {
            top.offer(ids_[i],
                      search_distance(metric_, target.data(), values_.data() + i * dim_, dim_));
        }
        found.comparisons += boundaries_[c + 1] - boundaries_[c];
    }
    found.results = top.take_sorted();
    return found;
}

}
