#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "dataset_io.h"
#include "flat_index.h"
#include "ivf_index.h"

using namespace vf;

namespace {

using Clock = std::chrono::steady_clock;

double milliseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void run(const std::string& base_path, const std::string& query_path) {
    const std::size_t k = 10;
    const FloatTable base = read_fvecs(base_path);
    const FloatTable table = read_fvecs(query_path);
    std::vector<VectorId> ids(base.count());
    std::iota(ids.begin(), ids.end(), VectorId{0});
    VectorStore store(base.dim);
    store.add_batch(ids, base.values);

    std::vector<std::vector<float>> queries;
    for (std::size_t q = 0; q < table.count(); ++q) {
        const float* query = table.values.data() + q * table.dim;
        queries.emplace_back(query, query + table.dim);
    }
    const double query_count = static_cast<double>(queries.size());

    KMeansSettings settings;
    settings.clusters =
        static_cast<std::size_t>(std::lround(std::sqrt(static_cast<double>(base.count()))));
    const FlatIndex flat(store, Metric::Euclidean);
    const auto build_start = Clock::now();
    const IvfIndex index(std::move(store), Metric::Euclidean, settings);
    const double build_time = milliseconds_since(build_start);

    std::vector<std::vector<SearchResult>> expected;
    const auto flat_start = Clock::now();
    for (const auto& query : queries) expected.push_back(flat.search(query, k));
    const double flat_time = milliseconds_since(flat_start) / query_count;

    std::cout << "vectors: " << index.size() << ", dimension: " << index.dim()
              << ", queries: " << queries.size() << ", K: " << k << ", nlist: " << index.nlist()
              << "\nbuild time: " << build_time << " ms\nbrute force: " << flat_time
              << " ms per query\nnprobe, recall@10, vectors compared, ms per query\n";

    for (std::size_t nprobe = 1;; nprobe = std::min(2 * nprobe, index.nlist())) {
        std::vector<IvfSearchResult> found;
        const auto start = Clock::now();
        for (const auto& query : queries) found.push_back(index.search(query, k, nprobe));
        const double time = milliseconds_since(start) / query_count;

        std::size_t hits = 0;
        std::size_t wanted = 0;
        std::size_t comparisons = 0;
        for (std::size_t q = 0; q < queries.size(); ++q) {
            std::unordered_set<VectorId> correct;
            for (const SearchResult& result : expected[q]) correct.insert(result.id);
            for (const SearchResult& result : found[q].results) hits += correct.count(result.id);
            wanted += expected[q].size();
            comparisons += found[q].comparisons;
        }
        std::cout << nprobe << ", " << static_cast<double>(hits) / static_cast<double>(wanted)
                  << ", " << static_cast<double>(comparisons) / query_count << ", " << time
                  << "\n";
        if (nprobe == index.nlist()) break;
    }
}

}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: check_ivf_recall base.fvecs query.fvecs\n";
        return 2;
    }
    try {
        run(argv[1], argv[2]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}
