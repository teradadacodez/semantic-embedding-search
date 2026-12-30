#include "design_checks.h"

#include <cstdint>
#include <filesystem>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "dataset_io.h"
#include "flat_index.h"

using namespace vf;

namespace {

const std::string base_path = "test_design_base.fvecs";
const std::string query_path = "test_design_query.fvecs";

FloatTable random_table(std::size_t count, std::size_t dim, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    FloatTable table{dim, std::vector<float>(count * dim)};
    for (float& x : table.values) x = static_cast<float>(rng() % 2001) / 1000.0f - 1.0f;
    return table;
}

VectorStore store_of(const FloatTable& table) {
    VectorStore store(table.dim);
    for (std::size_t i = 0; i < table.count(); ++i) {
        const float* first = table.values.data() + i * table.dim;
        store.add(static_cast<VectorId>(i), std::vector<float>(first, first + table.dim));
    }
    return store;
}

bool same(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].id != b[i].id || a[i].distance != b[i].distance) return false;
    }
    return true;
}

void both_selections_keep_the_closest() {
    const std::vector<float> distances{5, 1, 4, 1, 3, 9, 1};
    const std::vector<SearchResult> closest{{1, 1}, {3, 1}, {6, 1}, {4, 3}};
    CHECK(same(closest_by_heap(distances, 4), closest));
    CHECK(same(closest_by_full_sort(distances, 4), closest));
    CHECK(closest_by_heap(distances, 20).size() == 7);
    CHECK(closest_by_full_sort(distances, 20).size() == 7);
}

void both_layouts_match_the_index() {
    const FloatTable base = random_table(500, 9, 71);
    const FloatTable queries = random_table(20, 9, 72);
    KMeansSettings settings;
    settings.clusters = 15;
    const IvfIndex index(store_of(base), Metric::Euclidean, settings);
    for (std::size_t q = 0; q < queries.count(); ++q) {
        const float* first = queries.values.data() + q * 9;
        const std::vector<float> query(first, first + 9);
        for (const std::size_t nprobe : std::vector<std::size_t>{1, 4, 15}) {
            const auto clusters = clusters_to_search(index, query, nprobe);
            const auto expected = index.search(query, 10, nprobe).results;
            CHECK(clusters.size() == nprobe);
            CHECK(same(scan_cluster_order(index, clusters, query, 10), expected));
            CHECK(same(scan_input_order(index, base.values, clusters, query, 10), expected));
        }
    }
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
    const int code = run_design_command(arguments, out, err);
    return {code, out.str(), err.str()};
}

void command_prints_both_ways_of_every_check() {
    write_fvecs(base_path, random_table(300, 4, 73));
    write_fvecs(query_path, random_table(12, 4, 74));
    const Run result = run({"--nlist", "10", "--nprobe", "2,5", "--k", "3,30", "--limit", "200",
                            "--query-limit", "7", "--seed", "8", "--repeats", "2"});
    CHECK(result.code == 0);

    std::istringstream lines(result.out);
    std::string line;
    std::getline(lines, line);
    const std::vector<std::string> beginnings{
        "selection,heap,4,200,7,3,,,",          "selection,full sort,4,200,7,3,,,",
        "selection,heap,4,200,7,30,,,",         "selection,full sort,4,200,7,30,,,",
        "layout,cluster order,4,200,7,3,10,2,", "layout,input order,4,200,7,3,10,2,",
        "layout,cluster order,4,200,7,3,10,5,", "layout,input order,4,200,7,3,10,5,",
    };
    for (const std::string& beginning : beginnings) {
        std::getline(lines, line);
        CHECK(line.rfind(beginning, 0) == 0);
        const std::string rest = line.substr(beginning.size());
        CHECK(std::stod(rest) > 0.0);
        CHECK(rest.find(",8,2,") != std::string::npos);
    }
    CHECK(!std::getline(lines, line));
}

void command_explains_mistakes() {
    CHECK(run({"--nlist", "10", "--nprobe", "2"}).code == 2);
    CHECK(run({"--nlist", "10", "--nprobe", "2", "--k", "0"}).code == 2);
    CHECK(run({"--nlist", "301", "--nprobe", "2", "--k", "1"}).code == 1);
    std::filesystem::remove(query_path);
    const Run missing = run({"--nlist", "10", "--nprobe", "2", "--k", "1"});
    CHECK(missing.code == 1);
    CHECK(missing.err.find(query_path) != std::string::npos);
    std::filesystem::remove(base_path);
}

}

int main() {
    both_selections_keep_the_closest();
    both_layouts_match_the_index();
    command_prints_both_ways_of_every_check();
    command_explains_mistakes();
    return check::finish("test_design_checks");
}
