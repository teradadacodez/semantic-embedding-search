#include "design_checks.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <utility>

#include "benchmark.h"
#include "build_info.h"
#include "dataset_io.h"
#include "options.h"

namespace vf {

namespace {

using Clock = std::chrono::steady_clock;
using Results = std::vector<SearchResult>;

const char* const usage =
    "usage:\n"
    "  bench_design --base base.fvecs --queries query.fvecs --nlist N --nprobe N[,N...]\n"
    "               --k N[,N...] [--limit N] [--query-limit N] [--seed N] [--repeats N]\n"
    "\n"
    "Times two design choices against their alternatives with the Euclidean metric:\n"
    "  selection  finding the K smallest of N ready distances with a heap or a full sort\n"
    "  layout     scanning the closest clusters with vectors in cluster order or input order\n"
    "Prints one CSV row for every way. Times are in milliseconds.\n";

struct Contest {
    std::vector<std::vector<double>> first;
    std::vector<std::vector<double>> second;
};

template <typename Work>
Results timed(std::vector<double>& times, Work work) {
    const auto start = Clock::now();
    Results results = work();
    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    return results;
}

void require_same(const Results& a, const Results& b) {
    const bool same =
        std::equal(a.begin(), a.end(), b.begin(), b.end(),
                   [](const SearchResult& x, const SearchResult& y) {
                       return x.id == y.id && x.distance == y.distance;
                   });
    if (!same) throw std::runtime_error("the two ways gave different results");
}

template <typename First, typename Second>
void compete(Contest& contest, std::size_t round, First first, Second second) {
    Results a;
    Results b;
    if (round % 2 == 0) {
        a = timed(contest.first.back(), first);
        b = timed(contest.second.back(), second);
    } else {
        b = timed(contest.second.back(), second);
        a = timed(contest.first.back(), first);
    }
    require_same(a, b);
}

double mean_time(const std::vector<std::vector<double>>& rounds) {
    const std::vector<double> times = middle_times({rounds.begin() + 1, rounds.end()});
    return std::accumulate(times.begin(), times.end(), 0.0) / static_cast<double>(times.size());
}

void measure(const Options& options, std::ostream& out) {
    const FloatTable base =
        read_fvecs(options.text("--base"), options.optional_count("--limit"));
    const FloatTable table =
        read_fvecs(options.text("--queries"), options.optional_count("--query-limit"));
    const std::vector<std::size_t> ks = options.counts("--k");
    const std::vector<std::size_t> nprobes = options.counts("--nprobe");
    const std::size_t repeats = options.has("--repeats") ? options.count("--repeats") : 5;
    KMeansSettings settings;
    settings.clusters = options.count("--nlist");
    if (options.has("--seed")) settings.seed = options.number("--seed", 0);
    if (table.count() == 0) throw std::invalid_argument("there are no queries to measure");

    std::vector<VectorId> ids(base.count());
    std::iota(ids.begin(), ids.end(), VectorId{0});
    VectorStore store(base.dim);
    store.add_batch(ids, base.values);
    const IvfIndex index(std::move(store), Metric::Euclidean, settings);

    std::vector<Contest> selection(ks.size());
    std::vector<Contest> layout(nprobes.size());
    std::vector<float> distances(base.count());
    for (std::size_t round = 0; round <= repeats; ++round) {
        for (auto* contests : {&selection, &layout}) {
            for (Contest& contest : *contests) {
                contest.first.emplace_back();
                contest.second.emplace_back();
            }
        }
        for (std::size_t q = 0; q < table.count(); ++q) {
            const float* first = table.values.data() + q * table.dim;
            const std::vector<float> query(first, first + table.dim);
            for (std::size_t p = 0; p < nprobes.size(); ++p) {
                const auto clusters = clusters_to_search(index, query, nprobes[p]);
                compete(
                    layout[p], round,
                    [&] { return scan_cluster_order(index, clusters, query, ks[0]); },
                    [&] {
                        return scan_input_order(index, base.values, clusters, query, ks[0]);
                    });
            }
            for (std::size_t i = 0; i < distances.size(); ++i) {
                distances[i] = squared_euclidean(query.data(), base.values.data() + i * base.dim,
                                                 base.dim);
            }
            for (std::size_t i = 0; i < ks.size(); ++i) {
                compete(
                    selection[i], round, [&] { return closest_by_heap(distances, ks[i]); },
                    [&] { return closest_by_full_sort(distances, ks[i]); });
            }
        }
    }

    out << "check,way,dimension,vectors,queries,k,nlist,nprobe,mean_ms,seed,repeats,compiler,"
           "build_type,native\n";
    const auto print = [&](const char* check, const char* way, std::size_t k,
                           const std::string& clusters,
                           const std::vector<std::vector<double>>& rounds) {
        out << check << "," << way << "," << base.dim << "," << base.count() << ","
            << table.count() << "," << k << "," << clusters << "," << mean_time(rounds) << ","
            << settings.seed << "," << repeats << "," << compiler_name() << "," << build_type()
            << "," << native_build() << "\n";
    };
    for (std::size_t i = 0; i < ks.size(); ++i) {
        print("selection", "heap", ks[i], ",", selection[i].first);
        print("selection", "full sort", ks[i], ",", selection[i].second);
    }
    for (std::size_t p = 0; p < nprobes.size(); ++p) {
        const std::string clusters =
            std::to_string(index.nlist()) + "," + std::to_string(nprobes[p]);
        print("layout", "cluster order", ks[0], clusters, layout[p].first);
        print("layout", "input order", ks[0], clusters, layout[p].second);
    }
    if (!out.flush()) throw std::runtime_error("writing the output failed");
}

template <typename VectorAt>
Results scan(const IvfIndex& index, const std::vector<std::size_t>& clusters,
             const std::vector<float>& query, std::size_t k, VectorAt vector_at) {
    TopK top(k);
    for (const std::size_t c : clusters) {
        for (std::size_t i = index.boundaries()[c]; i < index.boundaries()[c + 1]; ++i) {
            top.offer(index.ids()[i], squared_euclidean(query.data(), vector_at(i), index.dim()));
        }
    }
    return top.take_sorted();
}

}

std::vector<SearchResult> closest_by_heap(const std::vector<float>& distances, std::size_t k) {
    TopK top(k);
    for (std::size_t i = 0; i < distances.size(); ++i) {
        top.offer(static_cast<VectorId>(i), distances[i]);
    }
    return top.take_sorted();
}

std::vector<SearchResult> closest_by_full_sort(const std::vector<float>& distances,
                                               std::size_t k) {
    std::vector<SearchResult> all;
    all.reserve(distances.size());
    for (std::size_t i = 0; i < distances.size(); ++i) {
        all.push_back({static_cast<VectorId>(i), distances[i]});
    }
    std::sort(all.begin(), all.end(), is_closer);
    const std::size_t kept = std::min(k, all.size());
    return {all.begin(), all.begin() + static_cast<std::ptrdiff_t>(kept)};
}

std::vector<std::size_t> clusters_to_search(const IvfIndex& index, const std::vector<float>& query,
                                            std::size_t nprobe) {
    TopK closest(nprobe);
    for (std::size_t c = 0; c < index.nlist(); ++c) {
        if (index.boundaries()[c] == index.boundaries()[c + 1]) continue;
        closest.offer(static_cast<VectorId>(c),
                      squared_euclidean(query.data(), index.centres().data() + c * index.dim(),
                                        index.dim()));
    }
    std::vector<std::size_t> clusters;
    for (const SearchResult& cluster : closest.take_sorted()) {
        clusters.push_back(static_cast<std::size_t>(cluster.id));
    }
    return clusters;
}

std::vector<SearchResult> scan_cluster_order(const IvfIndex& index,
                                             const std::vector<std::size_t>& clusters,
                                             const std::vector<float>& query, std::size_t k) {
    return scan(index, clusters, query, k,
                [&](std::size_t i) { return index.values().data() + i * index.dim(); });
}

std::vector<SearchResult> scan_input_order(const IvfIndex& index,
                                           const std::vector<float>& input_values,
                                           const std::vector<std::size_t>& clusters,
                                           const std::vector<float>& query, std::size_t k) {
    return scan(index, clusters, query, k, [&](std::size_t i) {
        return input_values.data() + static_cast<std::size_t>(index.ids()[i]) * index.dim();
    });
}

int run_design_command(const std::vector<std::string>& arguments, std::ostream& out,
                       std::ostream& err) {
    try {
        if (arguments == std::vector<std::string>{"--help"}) {
            out << usage;
            return 0;
        }
        std::vector<std::string> named{"bench_design"};
        named.insert(named.end(), arguments.begin(), arguments.end());
        measure(Options(named, {"--base", "--queries", "--nlist", "--nprobe", "--k", "--limit",
                                "--query-limit", "--seed", "--repeats"}),
                out);
        return 0;
    } catch (const UsageError& e) {
        err << "error: " << e.what() << "\nRun 'bench_design --help' to see the options.\n";
        return 2;
    } catch (const std::exception& e) {
        err << "error: " << e.what() << "\n";
        return 1;
    }
}

}
