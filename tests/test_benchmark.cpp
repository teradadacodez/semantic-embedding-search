#include "benchmark.h"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"

using namespace vf;

namespace {

const std::string base_path = "test_benchmark_base.fvecs";
const std::string query_path = "test_benchmark_query.fvecs";

FloatTable random_table(std::size_t count, std::size_t dim, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    FloatTable table{dim, std::vector<float>(count * dim)};
    for (float& x : table.values) x = static_cast<float>(rng() % 2001) / 1000.0f - 1.0f;
    return table;
}

BenchmarkSettings settings_for(std::size_t nlist) {
    BenchmarkSettings settings;
    settings.kmeans.clusters = nlist;
    settings.ks = {1, 10};
    settings.nprobes = {1, 4, nlist};
    settings.warmup = 3;
    settings.repeats = 2;
    return settings;
}

void percentiles_use_the_nearest_rank() {
    std::vector<double> values;
    for (int i = 100; i >= 1; --i) values.push_back(i);
    CHECK(percentile(values, 0.50) == 50.0);
    CHECK(percentile(values, 0.99) == 99.0);
    CHECK(percentile(values, 1.0) == 100.0);
    CHECK(percentile({7.0}, 0.01) == 7.0);
    CHECK(percentile({3.0, 1.0, 2.0}, 0.50) == 2.0);
    CHECK_THROWS(percentile({}, 0.5), std::invalid_argument);
    CHECK_THROWS(percentile({1.0}, 0.0), std::invalid_argument);
    CHECK_THROWS(percentile({1.0}, 1.1), std::invalid_argument);
}

void each_query_gets_its_middle_time() {
    CHECK((middle_times({{1, 9, 5}, {8, 2, 5}, {3, 4, 90}}) == std::vector<double>{3, 4, 5}));
    CHECK((middle_times({{7, 8}}) == std::vector<double>{7, 8}));
}

void recall_counts_the_shared_ids() {
    const std::vector<SearchResult> correct{{1, 0.1f}, {2, 0.2f}, {3, 0.3f}, {4, 0.4f}};
    CHECK(recall(correct, correct) == 1.0);
    CHECK(recall({{4, 0.4f}, {9, 0.5f}, {1, 0.1f}, {8, 0.9f}}, correct) == 0.5);
    CHECK(recall({{2, 0.2f}}, correct) == 0.25);
    CHECK(recall({}, correct) == 0.0);
    CHECK_THROWS(recall(correct, {}), std::invalid_argument);
}

void queries_in_the_collection_are_left_out() {
    const FloatTable base{2, {1, 2, 3, 4, 5, 6}};
    const FloatTable kept = queries_outside(base, {2, {3, 4, 4, 5, 1, 2, 2, 3}});
    CHECK(kept.dim == 2);
    CHECK((kept.values == std::vector<float>{4, 5, 2, 3}));
    CHECK(queries_outside(base, base).count() == 0);
    CHECK_THROWS(queries_outside(base, {3, {1, 2, 3}}), std::invalid_argument);
}

void memory_adds_up_the_arrays() {
    VectorStore store(3);
    store.add_batch({1, 2, 3, 4}, {0, 0, 0, 0, 0, 1, 9, 9, 9, 9, 9, 8});
    CHECK(index_bytes(FlatIndex(store, Metric::Euclidean)) == 4 * 3 * 4 + 4 * 8);
    KMeansSettings two;
    two.clusters = 2;
    CHECK(index_bytes(IvfIndex(store, Metric::Euclidean, two)) ==
          4 * 3 * 4 + 4 * 8 + 2 * 3 * 4 + 3 * sizeof(std::size_t));
}

void report_agrees_with_searching_directly() {
    const FloatTable base = random_table(600, 8, 51);
    const FloatTable queries = random_table(40, 8, 52);
    for (const Metric metric : {Metric::Euclidean, Metric::DotProduct, Metric::Cosine}) {
        BenchmarkSettings settings = settings_for(20);
        settings.metric = metric;
        const BenchmarkReport report = run_benchmark(base, queries, settings);
        CHECK(report.dim == 8);
        CHECK(report.vectors == 600);
        CHECK(report.queries == 40);
        CHECK(report.build_ms > 0.0);
        CHECK(report.rows.size() == 6);

        VectorStore store(8);
        for (std::size_t i = 0; i < 600; ++i) {
            const float* first = base.values.data() + i * 8;
            store.add(static_cast<VectorId>(i), std::vector<float>(first, first + 8));
        }
        const FlatIndex flat(store, metric);
        const IvfIndex ivf(store, metric, settings.kmeans);
        CHECK(report.flat_bytes == index_bytes(flat));
        CHECK(report.ivf_bytes == index_bytes(ivf));

        std::size_t position = 0;
        for (const std::size_t k : settings.ks) {
            for (const std::size_t nprobe : settings.nprobes) {
                const BenchmarkRow& row = report.rows[position++];
                double hits = 0.0;
                double comparisons = 0.0;
                for (std::size_t q = 0; q < 40; ++q) {
                    const float* first = queries.values.data() + q * 8;
                    const std::vector<float> query(first, first + 8);
                    const auto found = ivf.search(query, k, nprobe);
                    comparisons += static_cast<double>(found.comparisons);
                    for (const SearchResult& correct : flat.search(query, k)) {
                        for (const SearchResult& result : found.results) {
                            if (result.id == correct.id) hits += 1.0;
                        }
                    }
                }
                CHECK(row.k == k);
                CHECK(row.nprobe == nprobe);
                CHECK_NEAR(row.recall, hits / static_cast<double>(40 * k), 1e-9);
                CHECK_NEAR(row.comparisons, comparisons / 40.0, 1e-6);
                CHECK(row.ivf.p50 > 0.0 && row.ivf.p50 <= row.ivf.p99);
                CHECK(row.flat.p50 > 0.0 && row.flat.p50 <= row.flat.p99);
                CHECK(row.ivf.mean > 0.0 && row.flat.mean > 0.0);
                if (nprobe == 20) {
                    CHECK_NEAR(row.recall, 1.0, 1e-9);
                    CHECK_NEAR(row.comparisons, 600.0, 1e-6);
                }
            }
        }
        CHECK(report.rows[0].recall < 1.0);
    }
}

void refuses_settings_that_make_no_sense() {
    const FloatTable base = random_table(50, 4, 53);
    const FloatTable queries = random_table(5, 4, 54);
    BenchmarkSettings settings = settings_for(5);
    settings.nprobes = {6};
    CHECK_THROWS(run_benchmark(base, queries, settings), std::invalid_argument);
    settings.nprobes = {};
    CHECK_THROWS(run_benchmark(base, queries, settings), std::invalid_argument);
    settings = settings_for(5);
    settings.ks = {};
    CHECK_THROWS(run_benchmark(base, queries, settings), std::invalid_argument);
    settings = settings_for(5);
    settings.repeats = 0;
    CHECK_THROWS(run_benchmark(base, queries, settings), std::invalid_argument);
    CHECK_THROWS(run_benchmark(base, {4, {}}, settings_for(5)), std::invalid_argument);
}

std::vector<std::vector<std::string>> csv_cells(const std::string& text) {
    std::vector<std::vector<std::string>> rows;
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        rows.emplace_back();
        std::istringstream cells(line);
        for (std::string cell; std::getline(cells, cell, ',');) rows.back().push_back(cell);
    }
    return rows;
}

struct Run {
    int code = 0;
    std::string out;
    std::string err;
};

Run run(const std::vector<std::string>& extra) {
    std::vector<std::string> arguments{"--base", base_path, "--queries", query_path};
    arguments.insert(arguments.end(), extra.begin(), extra.end());
    std::ostringstream out;
    std::ostringstream err;
    const int code = run_benchmark_command(arguments, out, err);
    return {code, out.str(), err.str()};
}

void command_prints_one_row_per_configuration() {
    const FloatTable base = random_table(300, 4, 55);
    FloatTable queries = random_table(20, 4, 56);
    queries.values.insert(queries.values.end(), base.values.begin(), base.values.begin() + 4);
    write_fvecs(base_path, base);
    write_fvecs(query_path, queries);

    const Run result = run({"--metric", "euclidean", "--nlist", "10", "--nprobe", "1,2,10",
                            "--k", "1,10", "--limit", "200", "--seed", "9", "--repeats", "3"});
    CHECK(result.code == 0);
    CHECK(result.err.find("left out 1 queries") != std::string::npos);
    const auto rows = csv_cells(result.out);
    CHECK(rows.size() == 7);
    for (const auto& row : rows) CHECK(row.size() == 27);
    const auto cell = [&](std::size_t row, const std::string& name) {
        for (std::size_t c = 0; c < rows[0].size(); ++c) {
            if (rows[0][c] == name) return rows[row][c];
        }
        return "no column " + name;
    };
    CHECK(cell(1, "metric") == "euclidean");
    CHECK(cell(1, "vectors") == "200");
    CHECK(cell(1, "queries") == "20");
    CHECK(cell(1, "training_vectors") == "200");
    CHECK(cell(1, "seed") == "9");
    CHECK(cell(1, "repeats") == "3");
    CHECK(cell(2, "k") == "1");
    CHECK(cell(2, "nprobe") == "2");
    CHECK(cell(6, "k") == "10");
    CHECK(cell(6, "nprobe") == "10");
    CHECK(cell(6, "recall") == "1");
    CHECK(cell(6, "comparisons") == "200");
    const double speedup = std::stod(cell(4, "speedup"));
    CHECK_NEAR(std::stod(cell(4, "flat_mean_ms")) / std::stod(cell(4, "ivf_mean_ms")) / speedup,
               1.0, 1e-3);
}

void command_explains_mistakes() {
    const auto fails = [](int code, const std::string& words,
                          const std::vector<std::string>& extra) {
        const Run result = run(extra);
        return result.code == code && result.err.find(words) != std::string::npos;
    };
    const std::vector<std::string> good{"--metric", "dot", "--nlist", "10"};
    const auto with = [&](std::vector<std::string> extra) {
        extra.insert(extra.begin(), good.begin(), good.end());
        return extra;
    };
    CHECK(fails(2, "--k is missing", with({"--nprobe", "1"})));
    CHECK(fails(2, "--nprobe must be", with({"--k", "1", "--nprobe", "1,,2"})));
    CHECK(fails(2, "--nprobe must be", with({"--k", "1", "--nprobe", "1,"})));
    CHECK(fails(2, "--k must be", with({"--k", "0", "--nprobe", "1"})));
    CHECK(fails(2, "unknown option", with({"--speed", "1"})));
    CHECK(fails(1, "larger than nlist", with({"--k", "1", "--nprobe", "11"})));
    std::filesystem::remove(query_path);
    CHECK(fails(1, query_path, with({"--k", "1", "--nprobe", "1"})));
    std::filesystem::remove(base_path);
}

}

int main() {
    percentiles_use_the_nearest_rank();
    each_query_gets_its_middle_time();
    recall_counts_the_shared_ids();
    queries_in_the_collection_are_left_out();
    memory_adds_up_the_arrays();
    report_agrees_with_searching_directly();
    refuses_settings_that_make_no_sense();
    command_prints_one_row_per_configuration();
    command_explains_mistakes();
    return check::finish("test_benchmark");
}
