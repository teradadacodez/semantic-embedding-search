#include "benchmark.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

#include "build_info.h"
#include "options.h"

namespace vf {

namespace {

using Clock = std::chrono::steady_clock;
using Queries = std::vector<std::vector<float>>;

const char* const usage =
    "usage:\n"
    "  bench_main --base base.fvecs --queries query.fvecs --metric euclidean|dot|cosine\n"
    "             --nlist N --nprobe N[,N...] --k N[,N...]\n"
    "             [--limit N] [--query-limit N] [--seed N] [--rounds N] [--train N]\n"
    "             [--warmup N] [--repeats N]\n"
    "\n"
    "Prints one CSV row for every pair of K and nprobe. Times are in milliseconds.\n"
    "Both searches take turns for --repeats rounds, and the middle time of each query counts.\n"
    "Queries that are also in the collection are left out.\n";

double milliseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string_view bytes_of(const FloatTable& table, std::size_t position) {
    return {reinterpret_cast<const char*>(table.values.data() + position * table.dim),
            table.dim * sizeof(float)};
}

Queries separate(const FloatTable& table) {
    Queries queries;
    queries.reserve(table.count());
    for (std::size_t q = 0; q < table.count(); ++q) {
        const float* first = table.values.data() + q * table.dim;
        queries.emplace_back(first, first + table.dim);
    }
    return queries;
}

struct Stopwatch {
    std::vector<std::vector<double>> rounds;

    Latency latency() const {
        const std::vector<double> times = middle_times(rounds);
        const double total = std::accumulate(times.begin(), times.end(), 0.0);
        return {total / static_cast<double>(times.size()), percentile(times, 0.50),
                percentile(times, 0.99)};
    }
};

template <typename Search>
auto timed_searches(const Queries& queries, std::size_t warmup, Stopwatch& stopwatch,
                    Search search) {
    for (std::size_t w = 0; w < warmup; ++w) search(queries[w % queries.size()]);

    std::vector<decltype(search(queries[0]))> found;
    std::vector<double> times;
    found.reserve(queries.size());
    times.reserve(queries.size());
    for (const std::vector<float>& query : queries) {
        const auto start = Clock::now();
        auto result = search(query);
        times.push_back(milliseconds_since(start));
        found.push_back(std::move(result));
    }
    stopwatch.rounds.push_back(std::move(times));
    return found;
}

void check_settings(const FloatTable& queries, const BenchmarkSettings& settings) {
    if (queries.count() == 0) {
        throw std::invalid_argument("there are no queries outside the collection to measure");
    }
    if (settings.ks.empty() || settings.nprobes.empty()) {
        throw std::invalid_argument("at least one K and one nprobe are needed");
    }
    if (settings.repeats == 0) {
        throw std::invalid_argument("the number of repeats must be at least 1");
    }
    for (const std::size_t nprobe : settings.nprobes) {
        if (nprobe > settings.kmeans.clusters) {
            throw std::invalid_argument("nprobe " + std::to_string(nprobe) +
                                        " is larger than nlist " +
                                        std::to_string(settings.kmeans.clusters));
        }
    }
}

void measure(const Options& options, std::ostream& out, std::ostream& err) {
    BenchmarkSettings settings;
    settings.metric = options.metric("--metric");
    settings.kmeans.clusters = options.count("--nlist");
    if (options.has("--rounds")) settings.kmeans.max_rounds = options.count("--rounds");
    if (options.has("--seed")) settings.kmeans.seed = options.number("--seed", 0);
    settings.kmeans.training_size = options.optional_count("--train");
    settings.ks = options.counts("--k");
    settings.nprobes = options.counts("--nprobe");
    if (options.has("--warmup")) {
        settings.warmup = static_cast<std::size_t>(options.number("--warmup", 0));
    }
    if (options.has("--repeats")) settings.repeats = options.count("--repeats");

    const FloatTable base =
        read_fvecs(options.text("--base"), options.optional_count("--limit"));
    const FloatTable given =
        read_fvecs(options.text("--queries"), options.optional_count("--query-limit"));
    const FloatTable queries = queries_outside(base, given);
    if (queries.count() < given.count()) {
        err << "left out " << given.count() - queries.count()
            << " queries that are in the collection\n";
    }
    write_csv(run_benchmark(base, queries, settings), settings, out);
    if (!out.flush()) throw std::runtime_error("writing the output failed");
}

}

FloatTable queries_outside(const FloatTable& base, const FloatTable& queries) {
    if (base.dim != queries.dim) {
        throw std::invalid_argument("the collection has dimension " + std::to_string(base.dim) +
                                    " but the queries have " + std::to_string(queries.dim));
    }
    std::unordered_set<std::string_view> stored;
    stored.reserve(base.count());
    for (std::size_t i = 0; i < base.count(); ++i) stored.insert(bytes_of(base, i));

    FloatTable outside;
    outside.dim = queries.dim;
    for (std::size_t q = 0; q < queries.count(); ++q) {
        if (stored.count(bytes_of(queries, q)) != 0) continue;
        const float* first = queries.values.data() + q * queries.dim;
        outside.values.insert(outside.values.end(), first, first + queries.dim);
    }
    return outside;
}

std::vector<double> middle_times(const std::vector<std::vector<double>>& rounds) {
    std::vector<double> middle;
    for (std::size_t q = 0; q < rounds.at(0).size(); ++q) {
        std::vector<double> times;
        for (const std::vector<double>& round : rounds) times.push_back(round.at(q));
        middle.push_back(percentile(times, 0.50));
    }
    return middle;
}

double percentile(std::vector<double> values, double share) {
    if (values.empty() || !(share > 0.0 && share <= 1.0)) {
        throw std::invalid_argument("a percentile needs values and a share between 0 and 1");
    }
    std::sort(values.begin(), values.end());
    const double rank = std::ceil(share * static_cast<double>(values.size()));
    return values[static_cast<std::size_t>(rank) - 1];
}

double recall(const std::vector<SearchResult>& found, const std::vector<SearchResult>& correct) {
    if (correct.empty()) {
        throw std::invalid_argument("recall needs at least one correct result");
    }
    std::unordered_set<VectorId> wanted;
    for (const SearchResult& result : correct) wanted.insert(result.id);
    std::size_t hits = 0;
    for (const SearchResult& result : found) hits += wanted.count(result.id);
    return static_cast<double>(hits) / static_cast<double>(correct.size());
}

std::size_t index_bytes(const FlatIndex& index) {
    return index.size() * (index.dim() * sizeof(float) + sizeof(VectorId));
}

std::size_t index_bytes(const IvfIndex& index) {
    return index.values().size() * sizeof(float) + index.ids().size() * sizeof(VectorId) +
           index.centres().size() * sizeof(float) +
           index.boundaries().size() * sizeof(std::size_t);
}

BenchmarkReport run_benchmark(const FloatTable& base, const FloatTable& queries,
                              const BenchmarkSettings& settings) {
    check_settings(queries, settings);
    std::vector<VectorId> ids(base.count());
    std::iota(ids.begin(), ids.end(), VectorId{0});
    VectorStore store(base.dim);
    store.add_batch(ids, base.values);
    const Queries separated = separate(queries);

    const FlatIndex flat(store, settings.metric);
    const auto start = Clock::now();
    const IvfIndex ivf(std::move(store), settings.metric, settings.kmeans);

    BenchmarkReport report;
    report.build_ms = milliseconds_since(start);
    report.dim = ivf.dim();
    report.vectors = ivf.size();
    report.queries = separated.size();
    report.ivf_bytes = index_bytes(ivf);
    report.flat_bytes = index_bytes(flat);

    const double query_count = static_cast<double>(separated.size());
    const std::size_t nprobe_count = settings.nprobes.size();
    std::vector<Stopwatch> flat_times(settings.ks.size());
    std::vector<Stopwatch> ivf_times(settings.ks.size() * nprobe_count);
    for (std::size_t round = 0; round < settings.repeats; ++round) {
        for (std::size_t i = 0; i < settings.ks.size(); ++i) {
            const std::size_t k = settings.ks[i];
            const auto correct = timed_searches(
                separated, settings.warmup, flat_times[i],
                [&](const std::vector<float>& query) { return flat.search(query, k); });
            for (std::size_t j = 0; j < nprobe_count; ++j) {
                const std::size_t nprobe = settings.nprobes[j];
                const auto found = timed_searches(
                    separated, settings.warmup, ivf_times[i * nprobe_count + j],
                    [&](const std::vector<float>& query) { return ivf.search(query, k, nprobe); });
                if (round > 0) continue;
                BenchmarkRow row;
                row.k = k;
                row.nprobe = nprobe;
                for (std::size_t q = 0; q < found.size(); ++q) {
                    row.recall += recall(found[q].results, correct[q]) / query_count;
                    row.comparisons += static_cast<double>(found[q].comparisons) / query_count;
                }
                report.rows.push_back(row);
            }
        }
    }
    for (std::size_t r = 0; r < report.rows.size(); ++r) {
        report.rows[r].flat = flat_times[r / nprobe_count].latency();
        report.rows[r].ivf = ivf_times[r].latency();
    }
    return report;
}

void write_csv(const BenchmarkReport& report, const BenchmarkSettings& settings,
               std::ostream& out) {
    out << "metric,dimension,vectors,queries,k,nlist,nprobe,recall,ivf_mean_ms,ivf_p50_ms,"
           "ivf_p99_ms,flat_mean_ms,flat_p50_ms,flat_p99_ms,speedup,comparisons,build_ms,"
           "ivf_bytes,flat_bytes,seed,max_rounds,training_vectors,warmup,repeats,compiler,build_type,"
           "native\n";
    const std::size_t training =
        std::min(settings.kmeans.training_size.value_or(report.vectors), report.vectors);
    for (const BenchmarkRow& row : report.rows) {
        out << metric_name(settings.metric) << "," << report.dim << "," << report.vectors << ","
            << report.queries << "," << row.k << "," << settings.kmeans.clusters << ","
            << row.nprobe << "," << row.recall << "," << row.ivf.mean << "," << row.ivf.p50
            << "," << row.ivf.p99 << "," << row.flat.mean << "," << row.flat.p50 << ","
            << row.flat.p99 << "," << row.flat.mean / row.ivf.mean << "," << row.comparisons
            << "," << report.build_ms << "," << report.ivf_bytes << "," << report.flat_bytes
            << "," << settings.kmeans.seed << "," << settings.kmeans.max_rounds << ","
            << training << "," << settings.warmup << "," << settings.repeats << ","
            << compiler_name() << ","
            << build_type() << "," << native_build() << "\n";
    }
}

int run_benchmark_command(const std::vector<std::string>& arguments, std::ostream& out,
                          std::ostream& err) {
    try {
        if (arguments == std::vector<std::string>{"--help"}) {
            out << usage;
            return 0;
        }
        std::vector<std::string> named{"bench_main"};
        named.insert(named.end(), arguments.begin(), arguments.end());
        measure(Options(named, {"--base", "--queries", "--metric", "--nlist", "--nprobe", "--k",
                                "--limit", "--query-limit", "--seed", "--rounds", "--train",
                                "--warmup", "--repeats"}),
                out, err);
        return 0;
    } catch (const UsageError& e) {
        err << "error: " << e.what() << "\nRun 'bench_main --help' to see the options.\n";
        return 2;
    } catch (const std::exception& e) {
        err << "error: " << e.what() << "\n";
        return 1;
    }
}

}
