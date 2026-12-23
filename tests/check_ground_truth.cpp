#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dataset_io.h"
#include "distance.h"
#include "flat_index.h"

using namespace vf;

namespace {

int run(const std::string& base_path, const std::string& query_path,
        const std::string& truth_path) {
    const FloatTable base = read_fvecs(base_path);
    const FloatTable queries = read_fvecs(query_path);
    const IntTable truth = read_ivecs(truth_path);
    if (truth.count() != queries.count()) {
        throw std::runtime_error("there are " + std::to_string(queries.count()) +
                                 " queries but answers for " + std::to_string(truth.count()));
    }

    std::vector<VectorId> ids(base.count());
    std::iota(ids.begin(), ids.end(), VectorId{0});
    VectorStore store(base.dim);
    store.add_batch(ids, base.values);
    const FlatIndex index(std::move(store), Metric::Euclidean);

    const std::size_t k = std::min(truth.dim, index.size());
    std::size_t same_id = 0;
    std::size_t tied = 0;
    std::size_t wrong = 0;
    double seconds = 0.0;
    for (std::size_t q = 0; q < queries.count(); ++q) {
        const auto first = queries.values.begin() + static_cast<std::ptrdiff_t>(q * queries.dim);
        const std::vector<float> query(first, first + static_cast<std::ptrdiff_t>(queries.dim));

        const auto start = std::chrono::steady_clock::now();
        const auto results = index.search(query, k);
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        for (std::size_t rank = 0; rank < k; ++rank) {
            const VectorId expected = truth.values[q * truth.dim + rank];
            const auto position = index.store().find(expected);
            if (!position) {
                throw std::runtime_error("the answers name vector " + std::to_string(expected) +
                                         ", which is not in the collection");
            }
            const float distance = squared_euclidean(
                query.data(), index.store().vector_at(*position), index.dim());
            if (results[rank].id == expected) {
                ++same_id;
            } else if (results[rank].distance == distance) {
                ++tied;
            } else {
                ++wrong;
            }
        }
    }

    std::cout << "vectors: " << index.size() << ", dimension: " << index.dim()
              << ", queries: " << queries.count() << ", K: " << k << "\n"
              << "same ID: " << same_id << ", tied distance: " << tied << ", wrong: " << wrong
              << "\n"
              << "average time per query: "
              << 1000.0 * seconds / static_cast<double>(queries.count()) << " ms\n";
    return wrong == 0 ? 0 : 1;
}

}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: check_ground_truth base.fvecs query.fvecs groundtruth.ivecs\n";
        return 2;
    }
    try {
        return run(argv[1], argv[2], argv[3]);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}
