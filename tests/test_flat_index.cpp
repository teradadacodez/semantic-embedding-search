#include "flat_index.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.h"

using namespace vf;
using Vec = std::vector<float>;

namespace {

const std::vector<Metric> all_metrics{Metric::Euclidean, Metric::DotProduct, Metric::Cosine};

std::vector<VectorId> ids_of(const std::vector<SearchResult>& results) {
    std::vector<VectorId> ids;
    for (const SearchResult& r : results) ids.push_back(r.id);
    return ids;
}

std::vector<SearchResult> full_sort(const VectorStore& store, Metric metric, const Vec& query,
                                    std::size_t k) {
    std::vector<SearchResult> all;
    for (std::size_t i = 0; i < store.size(); ++i) {
        all.push_back({store.id_at(i),
                       search_distance(metric, query.data(), store.vector_at(i), store.dim())});
    }
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
        return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    });
    if (all.size() > k) all.resize(k);
    return all;
}

void check_against_full_sort(const VectorStore& store, const std::vector<Vec>& queries) {
    const std::size_t n = store.size();
    for (Metric metric : all_metrics) {
        const FlatIndex index(store, metric);
        for (const Vec& query : queries) {
            for (std::size_t k : {std::size_t{1}, std::size_t{10}, n - 1, n, n + 25}) {
                const auto actual = index.search(query, k);
                const auto expected = full_sort(store, metric, query, k);
                CHECK(actual.size() == std::min(k, n));
                CHECK(std::equal(actual.begin(), actual.end(), expected.begin(), expected.end(),
                                 [](const SearchResult& a, const SearchResult& b) {
                                     return a.id == b.id && a.distance == b.distance;
                                 }));
            }
        }
    }
}

std::vector<VectorId> shuffled_ids(std::size_t count, std::mt19937& rng) {
    std::vector<VectorId> ids(count);
    std::iota(ids.begin(), ids.end(), VectorId{-100});
    std::shuffle(ids.begin(), ids.end(), rng);
    return ids;
}

void hand_worked_example() {
    VectorStore store(2);
    store.add(10, {1, 0});
    store.add(20, {5, 5});
    store.add(30, {0, 2});
    const Vec query{2, 0};

    const auto euclidean = FlatIndex(store, Metric::Euclidean).search(query, 3);
    CHECK((ids_of(euclidean) == std::vector<VectorId>{10, 30, 20}));
    CHECK_NEAR(euclidean[0].distance, 1.0, 0.0);
    CHECK_NEAR(euclidean[1].distance, 8.0, 0.0);
    CHECK_NEAR(euclidean[2].distance, 34.0, 0.0);

    const auto dot = FlatIndex(store, Metric::DotProduct).search(query, 3);
    CHECK((ids_of(dot) == std::vector<VectorId>{20, 10, 30}));
    CHECK_NEAR(dot[0].distance, -10.0, 0.0);

    const auto cosine = FlatIndex(store, Metric::Cosine).search(query, 3);
    CHECK((ids_of(cosine) == std::vector<VectorId>{10, 20, 30}));
    CHECK_NEAR(cosine[1].distance, 0.292893, 1e-6);
}

void random_data_matches_full_sort() {
    std::mt19937 rng(21);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    const std::size_t dim = 13;
    const std::size_t count = 400;

    Vec values(count * dim);
    for (float& x : values) x = value(rng);
    VectorStore store(dim);
    store.add_batch(shuffled_ids(count, rng), values);

    std::vector<Vec> queries(8, Vec(dim));
    for (Vec& query : queries) {
        for (float& x : query) x = value(rng);
    }
    check_against_full_sort(store, queries);
}

void tied_data_matches_full_sort() {
    std::mt19937 rng(22);
    std::uniform_int_distribution<int> value(1, 2);
    const std::size_t dim = 3;
    const std::size_t count = 200;

    Vec values(count * dim);
    for (float& x : values) x = static_cast<float>(value(rng));
    VectorStore store(dim);
    store.add_batch(shuffled_ids(count, rng), values);
    check_against_full_sort(store, {{1, 1, 1}, {2, 1, 2}, {0, 3, 1}});
}

void identical_vectors_return_smallest_ids() {
    VectorStore store(2);
    store.add_batch({9, 3, 7, 1, 5}, {1, 2, 1, 2, 1, 2, 1, 2, 1, 2});
    for (Metric metric : all_metrics) {
        const auto results = FlatIndex(store, metric).search({4, 1}, 3);
        CHECK((ids_of(results) == std::vector<VectorId>{1, 3, 5}));
    }
}

void refuses_bad_queries() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    VectorStore store(2);
    store.add(1, {1, 1});
    for (Metric metric : all_metrics) {
        const FlatIndex index(store, metric);
        CHECK_THROWS(index.search({1}, 1), std::invalid_argument);
        CHECK_THROWS(index.search({1, 2, 3}, 1), std::invalid_argument);
        CHECK_THROWS(index.search({1, nan}, 1), std::invalid_argument);
        CHECK_THROWS(index.search({-inf, 1}, 1), std::invalid_argument);
        CHECK_THROWS(index.search({1, 1}, 0), std::invalid_argument);
    }
}

void zero_vectors_are_refused_only_for_cosine() {
    VectorStore store(2);
    store.add(1, {1, 1});
    store.add(2, {0, 0});
    CHECK_THROWS(FlatIndex(store, Metric::Cosine), std::invalid_argument);
    CHECK(FlatIndex(store, Metric::Euclidean).search({0, 0}, 1)[0].id == 2);
    CHECK(FlatIndex(store, Metric::DotProduct).search({0, 0}, 1)[0].id == 1);

    VectorStore without_zero(2);
    without_zero.add(1, {1, 1});
    const FlatIndex cosine(without_zero, Metric::Cosine);
    CHECK_THROWS(cosine.search({0, 0}, 1), std::invalid_argument);
}

void overflowing_dot_product_is_reported() {
    std::vector<float> stored(8, 1.0f);
    stored[0] = stored[1] = 1e30f;
    std::vector<float> query = stored;
    query[1] = -1e30f;
    VectorStore store(8);
    store.add(1, stored);
    const FlatIndex index(store, Metric::DotProduct);
    CHECK_THROWS(index.search(query, 1), std::invalid_argument);
}

void empty_collection_returns_nothing() {
    for (Metric metric : all_metrics) {
        const FlatIndex index(VectorStore(2), metric);
        CHECK(index.size() == 0);
        CHECK(index.search({1, 1}, 5).empty());
        CHECK_THROWS(index.search({1, 1}, 0), std::invalid_argument);
    }
    const FlatIndex cosine(VectorStore(2), Metric::Cosine);
    CHECK_THROWS(cosine.search({0, 0}, 1), std::invalid_argument);
}

}

int main() {
    hand_worked_example();
    random_data_matches_full_sort();
    tied_data_matches_full_sort();
    identical_vectors_return_smallest_ids();
    refuses_bad_queries();
    zero_vectors_are_refused_only_for_cosine();
    overflowing_dot_product_is_reported();
    empty_collection_returns_nothing();
    return check::finish("test_flat_index");
}
