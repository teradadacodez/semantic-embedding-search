#include "ivf_index.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "flat_index.h"

using namespace vf;
using Vec = std::vector<float>;

namespace {

const std::vector<Metric> all_metrics{Metric::Euclidean, Metric::DotProduct, Metric::Cosine};

KMeansSettings clusters(std::size_t count) {
    KMeansSettings settings;
    settings.clusters = count;
    return settings;
}

float random_between(std::mt19937_64& rng, float low, float high) {
    return low + (high - low) * static_cast<float>(rng() % 1000001) / 1000000.0f;
}

Vec random_vector(std::mt19937_64& rng, std::size_t dim) {
    Vec vector(dim);
    for (float& x : vector) x = random_between(rng, -1.0f, 1.0f);
    return vector;
}

std::vector<VectorId> shuffled_ids(std::size_t count, std::mt19937_64& rng) {
    std::vector<VectorId> ids;
    for (std::size_t i = 0; i < count; ++i) ids.push_back(3 * static_cast<VectorId>(i) - 100);
    for (std::size_t i = count; i > 1; --i) std::swap(ids[i - 1], ids[rng() % i]);
    return ids;
}

VectorStore random_store(std::size_t count, std::size_t dim, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    VectorStore store(dim);
    for (const VectorId id : shuffled_ids(count, rng)) store.add(id, random_vector(rng, dim));
    return store;
}

VectorStore tied_store(std::size_t count) {
    std::mt19937_64 rng(31);
    VectorStore store(3);
    for (const VectorId id : shuffled_ids(count, rng)) {
        Vec vector;
        for (int d = 0; d < 3; ++d) vector.push_back(static_cast<float>(1 + rng() % 2));
        store.add(id, vector);
    }
    return store;
}

Vec scaled_for(Metric metric, Vec vector) {
    if (metric == Metric::Cosine) scale_to_unit_length(vector.data(), vector.size());
    return vector;
}

Vec stored_vector(const VectorStore& store, std::size_t position) {
    const float* vector = store.vector_at(position);
    return Vec(vector, vector + store.dim());
}

FlatIndex brute_force(const VectorStore& store, Metric metric) {
    VectorStore same(store.dim());
    for (std::size_t i = 0; i < store.size(); ++i) {
        same.add(store.id_at(i), scaled_for(metric, stored_vector(store, i)));
    }
    return FlatIndex(std::move(same), metric);
}

bool same_results(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](const SearchResult& x, const SearchResult& y) {
                          return x.id == y.id && x.distance == y.distance;
                      });
}

void check_probe_everything(const VectorStore& store, const std::vector<Vec>& queries) {
    const std::size_t n = store.size();
    for (const Metric metric : all_metrics) {
        const FlatIndex flat = brute_force(store, metric);
        for (const std::size_t nlist : std::vector<std::size_t>{1, 7, 20, n}) {
            const IvfIndex index(store, metric, clusters(nlist));
            for (const Vec& query : queries) {
                for (const std::size_t k : std::vector<std::size_t>{1, 10, n, n + 5}) {
                    const auto expected = flat.search(scaled_for(metric, query), k);
                    const auto found = index.search(query, k, nlist);
                    CHECK(same_results(found.results, expected));
                    CHECK(found.results.size() == std::min(k, n));
                    CHECK(found.comparisons == n);
                    const auto capped = index.search(query, k, nlist + 1000);
                    CHECK(same_results(capped.results, expected));
                    CHECK(capped.comparisons == n);
                }
            }
        }
    }
}

void probing_everything_matches_brute_force() {
    std::mt19937_64 rng(32);
    std::vector<Vec> queries;
    for (int q = 0; q < 6; ++q) queries.push_back(random_vector(rng, 13));
    check_probe_everything(random_store(300, 13, 33), queries);
    check_probe_everything(tied_store(150), {{1, 1, 1}, {2, 1, 2}, {0, 3, 1}});
}

void cosine_agrees_with_unscaled_brute_force() {
    std::mt19937_64 rng(34);
    const VectorStore store = random_store(500, 16, 35);
    const FlatIndex flat(store, Metric::Cosine);
    const IvfIndex index(store, Metric::Cosine, clusters(20));
    for (int q = 0; q < 20; ++q) {
        const Vec query = random_vector(rng, 16);
        const auto expected = flat.search(query, 10);
        const auto found = index.search(query, 10, 20).results;
        CHECK(found.size() == expected.size());
        for (std::size_t i = 0; i < found.size(); ++i) {
            CHECK(found[i].id == expected[i].id);
            CHECK_NEAR(found[i].distance, expected[i].distance, 1e-6);
        }
    }
}

void every_vector_is_stored_once() {
    const VectorStore store = random_store(400, 5, 36);
    for (const Metric metric : all_metrics) {
        const IvfIndex index(store, metric, clusters(17));
        const auto& boundaries = index.boundaries();
        CHECK(index.nlist() == 17);
        CHECK(index.size() == 400);
        CHECK(index.dim() == 5);
        CHECK(index.metric() == metric);
        CHECK(boundaries.size() == 18);
        CHECK(boundaries.front() == 0);
        CHECK(boundaries.back() == 400);
        CHECK(std::is_sorted(boundaries.begin(), boundaries.end()));
        CHECK(index.centres().size() == 17 * 5);
        CHECK(index.values().size() == 400 * 5);

        std::vector<VectorId> stored = index.ids();
        std::vector<VectorId> original = store.ids();
        std::sort(stored.begin(), stored.end());
        std::sort(original.begin(), original.end());
        CHECK(stored == original);

        for (std::size_t c = 0; c < index.nlist(); ++c) {
            for (std::size_t i = boundaries[c]; i < boundaries[c + 1]; ++i) {
                const float* vector = index.values().data() + i * 5;
                const Vec expected =
                    scaled_for(metric, stored_vector(store, *store.find(index.ids()[i])));
                CHECK(std::equal(expected.begin(), expected.end(), vector));
                const float own =
                    squared_euclidean(vector, index.centres().data() + c * 5, 5);
                for (std::size_t other = 0; other < index.nlist(); ++other) {
                    CHECK(own <=
                          squared_euclidean(vector, index.centres().data() + other * 5, 5));
                }
            }
        }
    }
}

void only_the_closest_clusters_are_searched() {
    std::mt19937_64 rng(37);
    const VectorStore store = random_store(300, 4, 38);
    for (const Metric metric : all_metrics) {
        const IvfIndex index(store, metric, clusters(12));
        for (int q = 0; q < 10; ++q) {
            const Vec query = random_vector(rng, 4);
            const Vec target = scaled_for(metric, query);
            std::vector<std::pair<float, std::size_t>> order;
            for (std::size_t c = 0; c < 12; ++c) {
                order.emplace_back(
                    squared_euclidean(target.data(), index.centres().data() + c * 4, 4), c);
            }
            std::sort(order.begin(), order.end());
            std::vector<VectorId> expected;
            for (std::size_t nprobe = 1; nprobe <= 12; ++nprobe) {
                const std::size_t c = order[nprobe - 1].second;
                for (std::size_t i = index.boundaries()[c]; i < index.boundaries()[c + 1]; ++i) {
                    expected.push_back(index.ids()[i]);
                }
                std::sort(expected.begin(), expected.end());
                const auto found = index.search(query, 300, nprobe);
                std::vector<VectorId> ids;
                for (const SearchResult& result : found.results) ids.push_back(result.id);
                std::sort(ids.begin(), ids.end());
                CHECK(ids == expected);
                CHECK(found.comparisons == expected.size());
            }
        }
    }
}

void recall_never_falls_as_nprobe_rises() {
    const std::size_t k = 10;
    const std::size_t nlist = 32;
    const std::size_t query_count = 50;
    const VectorStore store = random_store(1000, 8, 39);
    for (const Metric metric : all_metrics) {
        const FlatIndex flat = brute_force(store, metric);
        const IvfIndex index(store, metric, clusters(nlist));
        double previous = 0.0;
        double first = 0.0;
        std::cout << metric_name(metric) << " recall@10 by nprobe:";
        for (std::size_t nprobe = 1; nprobe <= nlist; nprobe *= 2) {
            std::mt19937_64 rng(40);
            std::size_t hits = 0;
            for (std::size_t q = 0; q < query_count; ++q) {
                const Vec query = random_vector(rng, 8);
                const auto expected = flat.search(scaled_for(metric, query), k);
                const auto found = index.search(query, k, nprobe).results;
                for (const SearchResult& result : found) {
                    hits += static_cast<std::size_t>(
                        std::count_if(expected.begin(), expected.end(),
                                      [&](const SearchResult& e) { return e.id == result.id; }));
                }
            }
            const double recall =
                static_cast<double>(hits) / static_cast<double>(k * query_count);
            std::cout << " " << nprobe << "=" << recall;
            CHECK(recall >= previous);
            if (nprobe == 1) first = recall;
            previous = recall;
        }
        std::cout << "\n";
        CHECK(first > 0.0 && first < 1.0);
        CHECK(previous == 1.0);
    }
}

void fewer_results_when_the_clusters_run_out() {
    VectorStore store(1);
    store.add_batch({1, 2, 3, 4, 5}, {0, 1, 2, 100, 101});
    const IvfIndex index(store, Metric::Euclidean, clusters(2));
    const auto near_zero = index.search({0}, 10, 1);
    CHECK(near_zero.comparisons == 3);
    CHECK(near_zero.results.size() == 3);
    CHECK(near_zero.results[0].id == 1);
    CHECK(near_zero.results[2].id == 3);
    CHECK(index.search({100}, 10, 1).results.size() == 2);
    CHECK(index.search({100}, 10, 2).results.size() == 5);
}

void empty_clusters_do_not_use_up_a_probe() {
    VectorStore store(2);
    store.add_batch({1, 2, 3, 4, 5, 6}, {5, 5, 5, 5, 5, 5, 8, 8, 8, 8, 8, 8});
    const IvfIndex index(store, Metric::Euclidean, clusters(5));
    CHECK(index.nlist() == 5);
    const auto one = index.search({5, 5}, 6, 1);
    CHECK(one.comparisons == 3);
    CHECK(one.results.size() == 3);
    CHECK(index.search({5, 5}, 6, 2).comparisons == 6);
    CHECK(index.search({5, 5}, 6, 5).results.size() == 6);
}

void same_seed_gives_same_index() {
    const VectorStore store = random_store(200, 6, 41);
    const IvfIndex first(store, Metric::Cosine, clusters(10));
    const IvfIndex again(store, Metric::Cosine, clusters(10));
    CHECK(first.ids() == again.ids());
    CHECK(first.centres() == again.centres());
    CHECK(first.boundaries() == again.boundaries());
}

void a_training_sample_keeps_every_vector() {
    const VectorStore store = random_store(400, 6, 42);
    KMeansSettings settings = clusters(8);
    settings.training_size = 60;
    const IvfIndex index(store, Metric::Euclidean, settings);
    const FlatIndex flat(store, Metric::Euclidean);
    const Vec query(6, 0.1f);
    CHECK(same_results(index.search(query, 400, 8).results, flat.search(query, 400)));
}

template <typename Action>
bool fails_mentioning(const std::string& words, Action action) {
    try {
        action();
    } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find(words) != std::string::npos;
    }
    return false;
}

void errors_say_what_was_wrong() {
    VectorStore store(2);
    store.add_batch({1, 72}, {1, 1, 0, 0});
    CHECK(fails_mentioning("ID 72", [&] { IvfIndex(store, Metric::Cosine, clusters(1)); }));
    const IvfIndex index(store, Metric::Euclidean, clusters(1));
    CHECK(fails_mentioning("nprobe", [&] { index.search({1, 1}, 1, 0); }));
    CHECK(fails_mentioning("K must", [&] { index.search({1, 1}, 0, 1); }));
}

IvfParts parts_of(const IvfIndex& index) {
    return {index.dim(),        index.metric(), index.centres(),
            index.boundaries(), index.ids(),    index.values()};
}

void rebuilding_from_parts_gives_the_same_index() {
    std::mt19937_64 rng(43);
    const VectorStore store = random_store(200, 6, 44);
    for (const Metric metric : all_metrics) {
        const IvfIndex index(store, metric, clusters(10));
        const IvfIndex again(parts_of(index));
        for (int q = 0; q < 10; ++q) {
            const Vec query = random_vector(rng, 6);
            const auto expected = index.search(query, 10, 3);
            const auto found = again.search(query, 10, 3);
            CHECK(same_results(found.results, expected.results));
            CHECK(found.comparisons == expected.comparisons);
        }
    }
}

template <typename Damage>
bool refuses_parts(const std::string& words, Damage damage) {
    VectorStore store(2);
    store.add_batch({1, 2, 3, 4}, {1, 1, 1, 2, 9, 9, 9, 8});
    IvfParts parts = parts_of(IvfIndex(store, Metric::Euclidean, clusters(2)));
    damage(parts);
    return fails_mentioning(words, [&] { IvfIndex{parts}; });
}

void refuses_parts_that_do_not_fit_together() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK(refuses_parts("dimension", [](IvfParts& p) { p.dim = 0; }));
    CHECK(refuses_parts("centres", [](IvfParts& p) { p.dim = 3; }));
    CHECK(refuses_parts("at least one cluster", [](IvfParts& p) { p.boundaries.clear(); }));
    CHECK(refuses_parts("at least one cluster", [](IvfParts& p) { p.boundaries = {0}; }));
    CHECK(refuses_parts("boundaries", [](IvfParts& p) { p.boundaries = {1, 2, 4}; }));
    CHECK(refuses_parts("boundaries", [](IvfParts& p) { p.boundaries = {0, 2, 3}; }));
    CHECK(refuses_parts("boundaries", [](IvfParts& p) { p.boundaries = {0, 9, 4}; }));
    CHECK(refuses_parts("centres", [](IvfParts& p) { p.centres.resize(6, 1.0f); }));
    CHECK(refuses_parts("centres contain", [nan](IvfParts& p) { p.centres[1] = nan; }));
    CHECK(refuses_parts("vectors of", [](IvfParts& p) { p.values.pop_back(); }));
    CHECK(refuses_parts("vectors contain", [nan](IvfParts& p) { p.values[3] = nan; }));
    CHECK(refuses_parts("ID 7", [](IvfParts& p) { p.ids = {7, 1, 2, 7}; }));
    CHECK(refuses_parts("all zeros", [](IvfParts& p) {
        p.metric = Metric::Cosine;
        p.values[2] = p.values[3] = 0.0f;
    }));
}

void refuses_bad_input() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    VectorStore store(2);
    store.add_batch({1, 2, 3}, {1, 1, 2, 1, 0, 3});
    for (const Metric metric : all_metrics) {
        const IvfIndex index(store, metric, clusters(2));
        CHECK_THROWS(index.search({1}, 1, 1), std::invalid_argument);
        CHECK_THROWS(index.search({1, 2, 3}, 1, 1), std::invalid_argument);
        CHECK_THROWS(index.search({1, nan}, 1, 1), std::invalid_argument);
        CHECK_THROWS(index.search({1, 1}, 0, 1), std::invalid_argument);
        CHECK_THROWS(index.search({1, 1}, 1, 0), std::invalid_argument);
        CHECK_THROWS(IvfIndex(store, metric, clusters(0)), std::invalid_argument);
        CHECK_THROWS(IvfIndex(store, metric, clusters(4)), std::invalid_argument);
        CHECK_THROWS(IvfIndex(VectorStore(2), metric, clusters(1)), std::invalid_argument);
    }
    const IvfIndex cosine(store, Metric::Cosine, clusters(2));
    CHECK_THROWS(cosine.search({0, 0}, 1, 1), std::invalid_argument);
    store.add(4, {0, 0});
    CHECK_THROWS(IvfIndex(store, Metric::Cosine, clusters(2)), std::invalid_argument);
    CHECK(IvfIndex(store, Metric::Euclidean, clusters(2)).size() == 4);
}

}

int main() {
    probing_everything_matches_brute_force();
    cosine_agrees_with_unscaled_brute_force();
    every_vector_is_stored_once();
    only_the_closest_clusters_are_searched();
    recall_never_falls_as_nprobe_rises();
    fewer_results_when_the_clusters_run_out();
    empty_clusters_do_not_use_up_a_probe();
    same_seed_gives_same_index();
    a_training_sample_keeps_every_vector();
    errors_say_what_was_wrong();
    rebuilding_from_parts_gives_the_same_index();
    refuses_parts_that_do_not_fit_together();
    refuses_bad_input();
    return check::finish("test_ivf_index");
}
