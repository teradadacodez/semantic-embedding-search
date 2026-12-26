#include "commands.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

#include "check.h"
#include "dataset_io.h"
#include "serialization.h"

using namespace vf;

namespace {

const std::string base_path = "test_cli_base.fvecs";
const std::string query_path = "test_cli_query.fvecs";
const std::string index_path = "test_cli_index.vfidx";

struct Run {
    int code = 0;
    std::string out;
    std::string err;
};

Run run(const std::vector<std::string>& arguments) {
    std::ostringstream out;
    std::ostringstream err;
    const int code = run_command(arguments, out, err);
    return {code, out.str(), err.str()};
}

bool mentions(const std::string& text, const std::string& words) {
    return text.find(words) != std::string::npos;
}

bool fails(int code, const std::string& words, const std::vector<std::string>& arguments) {
    const Run result = run(arguments);
    if (result.code == code && mentions(result.err, words)) return true;
    std::cerr << "expected code " << code << " and '" << words << "', got code " << result.code
              << " and '" << result.err << "'\n";
    return false;
}

std::vector<std::string> build_arguments(const std::string& type, const std::string& metric) {
    return {"build",  "--input", base_path,  "--output", index_path,
            "--type", type,      "--metric", metric};
}

std::vector<std::string> plus(std::vector<std::string> arguments,
                              const std::vector<std::string>& extra) {
    arguments.insert(arguments.end(), extra.begin(), extra.end());
    return arguments;
}

FloatTable random_table(std::size_t count, std::size_t dim, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    FloatTable table{dim, std::vector<float>(count * dim)};
    for (float& x : table.values) x = static_cast<float>(rng() % 2001) / 1000.0f - 1.0f;
    return table;
}

struct Row {
    std::size_t query = 0;
    std::size_t rank = 0;
    VectorId id = 0;
    float value = 0.0f;
};

std::vector<Row> rows_of(const std::string& text) {
    std::istringstream lines(text);
    std::string heading;
    std::getline(lines, heading);
    std::vector<Row> rows;
    Row row;
    while (lines >> row.query >> row.rank >> row.id >> row.value) rows.push_back(row);
    return rows;
}

void search_prints_what_the_library_finds() {
    const FloatTable queries = random_table(5, 6, 62);
    for (const std::string metric : {"euclidean", "dot", "cosine"}) {
        for (const std::string type : {"flat", "ivf"}) {
            const bool is_ivf = type == "ivf";
            const auto build = build_arguments(type, metric);
            CHECK(run(is_ivf ? plus(build, {"--nlist", "9"}) : build).code == 0);
            const std::vector<std::string> search{"search", "--index", index_path, "--queries",
                                                  query_path, "--k", "4"};
            const Run found = run(is_ivf ? plus(search, {"--nprobe", "3"}) : search);
            CHECK(found.code == 0);
            const std::vector<Row> rows = rows_of(found.out);
            CHECK(rows.size() == 20);
            if (rows.size() != 20) continue;

            const AnyIndex index = load_index(index_path);
            CHECK(std::holds_alternative<IvfIndex>(index) == is_ivf);
            for (std::size_t q = 0; q < 5; ++q) {
                const float* first = queries.values.data() + q * 6;
                const std::vector<float> query(first, first + 6);
                const auto expected = is_ivf ? std::get<IvfIndex>(index).search(query, 4, 3).results
                                             : std::get<FlatIndex>(index).search(query, 4);
                for (std::size_t i = 0; i < 4; ++i) {
                    const Row& row = rows[q * 4 + i];
                    CHECK(row.query == q);
                    CHECK(row.rank == i + 1);
                    CHECK(row.id == expected[i].id);
                    CHECK(row.value == display_value(parse_metric(metric), expected[i].distance));
                }
            }
        }
    }
}

void options_reach_the_library() {
    const auto ivf = plus(build_arguments("ivf", "euclidean"),
                          {"--nlist", "8", "--seed", "0", "--rounds", "2", "--train", "50",
                           "--limit", "120"});
    CHECK(run(ivf).code == 0);
    KMeansSettings settings;
    settings.clusters = 8;
    settings.seed = 0;
    settings.max_rounds = 2;
    settings.training_size = 50;
    const FloatTable table = read_fvecs(base_path, 120);
    VectorStore store(table.dim);
    for (std::size_t i = 0; i < 120; ++i) {
        const float* first = table.values.data() + i * table.dim;
        store.add(static_cast<VectorId>(i), std::vector<float>(first, first + table.dim));
    }
    const IvfIndex expected(store, Metric::Euclidean, settings);
    const AnyIndex loaded = load_index(index_path);
    CHECK(std::get<IvfIndex>(loaded).centres() == expected.centres());
    CHECK(std::get<IvfIndex>(loaded).ids() == expected.ids());

    const Run limited = run({"search", "--index", index_path, "--queries", query_path, "--k", "3",
                             "--nprobe", "8", "--limit", "2"});
    CHECK(rows_of(limited.out).size() == 6);
    CHECK(mentions(limited.err, "2 queries"));
    CHECK(mentions(limited.err, "120 of 120 vectors"));
}

void info_describes_the_index() {
    CHECK(run(plus(build_arguments("ivf", "cosine"), {"--nlist", "8"})).code == 0);
    const Run ivf = run({"info", "--index", index_path});
    CHECK(ivf.code == 0);
    for (const std::string words : {"ivf", "cosine", "dimension:  6", "vectors:    200",
                                    "clusters:   8 (0 empty)", "average 25"}) {
        CHECK(mentions(ivf.out, words));
    }
    CHECK(mentions(ivf.out, std::to_string(std::filesystem::file_size(index_path)) + " bytes"));

    CHECK(run(build_arguments("flat", "dot")).code == 0);
    const Run flat = run({"info", "--index", index_path});
    CHECK(mentions(flat.out, "flat"));
    CHECK(mentions(flat.out, "dot"));
    CHECK(!mentions(flat.out, "cluster"));
}

void wrong_options_are_explained() {
    const auto flat = build_arguments("flat", "dot");
    const auto ivf = build_arguments("ivf", "dot");
    CHECK(fails(2, "no command", {}));
    CHECK(fails(2, "unknown command 'delete'", {"delete"}));
    CHECK(fails(2, "unknown option '--size'", plus(flat, {"--size", "3"})));
    CHECK(fails(2, "unknown option '--k'", {"info", "--k", "3"}));
    CHECK(fails(2, "--limit needs a value", plus(flat, {"--limit"})));
    CHECK(fails(2, "--input needs a value", {"build", "--input", "--output", index_path}));
    CHECK(fails(2, "--type is given twice", plus(flat, {"--type", "ivf"})));
    CHECK(fails(2, "--input is missing", {"build"}));
    CHECK(fails(2, "--index is missing", {"info"}));
    CHECK(fails(2, "unknown metric 'manhattan'", build_arguments("flat", "manhattan")));
    CHECK(fails(2, "unknown index type 'tree'", build_arguments("tree", "dot")));
    CHECK(fails(2, "--nlist is missing", ivf));
    CHECK(fails(2, "--nlist is only for an IVF", plus(flat, {"--nlist", "3"})));
    CHECK(fails(2, "--train is only for an IVF", plus(flat, {"--train", "3"})));
    for (const std::string number : {"0", "-3", "3x", "2.5", "", "99999999999999999999999"}) {
        CHECK(fails(2, "--nlist must be a whole number", plus(ivf, {"--nlist", number})));
    }
    CHECK(fails(2, "same file", {"build", "--input", base_path, "--output", base_path, "--type",
                                 "flat", "--metric", "dot"}));
    CHECK(read_fvecs(base_path).count() == 200);
    CHECK(run({"help"}).code == 0);
    CHECK(mentions(run({"--help"}).out, "usage:"));
}

void failures_are_reported() {
    CHECK(fails(1, "cannot open", {"info", "--index", "no_such_file.vfidx"}));
    CHECK(fails(1, "not a VectorForge index", {"info", "--index", base_path}));
    CHECK(fails(1, "clusters from 200 vectors",
                plus(build_arguments("ivf", "dot"), {"--nlist", "201"})));

    CHECK(run(build_arguments("flat", "dot")).code == 0);
    const std::vector<std::string> search{"search",    "--index", index_path, "--k", "3",
                                          "--queries", query_path};
    CHECK(fails(2, "--nprobe is only for an IVF", plus(search, {"--nprobe", "2"})));
    CHECK(run(plus(build_arguments("ivf", "dot"), {"--nlist", "7"})).code == 0);
    CHECK(fails(2, "7 clusters", search));
    write_fvecs("test_cli_wrong.fvecs", {2, {1, 2}});
    const Run wrong = run({"search", "--index", index_path, "--k", "3", "--nprobe", "1",
                           "--queries", "test_cli_wrong.fvecs"});
    CHECK(wrong.code == 1);
    CHECK(mentions(wrong.err, "expected a query of dimension 6, got 2"));
    CHECK(wrong.out.empty());
    std::filesystem::remove("test_cli_wrong.fvecs");
}

}

int main() {
    write_fvecs(base_path, random_table(200, 6, 61));
    write_fvecs(query_path, random_table(5, 6, 62));
    search_prints_what_the_library_finds();
    options_reach_the_library();
    info_describes_the_index();
    wrong_options_are_explained();
    failures_are_reported();
    for (const std::string& path : {base_path, query_path, index_path}) {
        std::filesystem::remove(path);
    }
    return check::finish("test_cli");
}
