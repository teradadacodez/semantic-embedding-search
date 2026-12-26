#include "commands.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <variant>

#include "dataset_io.h"
#include "serialization.h"

namespace vf {

namespace {

const char* const usage =
    "usage:\n"
    "  vf build  --input base.fvecs --output index.vfidx --type flat|ivf\n"
    "            --metric euclidean|dot|cosine [--limit N]\n"
    "            for ivf: --nlist N [--seed N] [--rounds N] [--train N]\n"
    "  vf search --index index.vfidx --queries query.fvecs --k N [--limit N]\n"
    "            for ivf: --nprobe N\n"
    "  vf info   --index index.vfidx\n"
    "\n"
    "Vectors get the IDs 0, 1, 2, ... in the order they have in the input file.\n"
    "--limit reads only the first N vectors of the input or query file.\n";

class UsageError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class Options {
public:
    Options(const std::vector<std::string>& arguments, const std::vector<std::string>& allowed) {
        for (std::size_t i = 1; i < arguments.size(); i += 2) {
            const std::string& name = arguments[i];
            if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) {
                throw UsageError("unknown option '" + name + "' for " + arguments[0]);
            }
            if (i + 1 == arguments.size() || arguments[i + 1].rfind("--", 0) == 0) {
                throw UsageError(name + " needs a value");
            }
            if (!values_.emplace(name, arguments[i + 1]).second) {
                throw UsageError(name + " is given twice");
            }
        }
    }

    bool has(const std::string& name) const { return values_.count(name) != 0; }

    const std::string& text(const std::string& name) const {
        const auto it = values_.find(name);
        if (it == values_.end()) throw UsageError(name + " is missing");
        return it->second;
    }

    std::uint64_t number(const std::string& name, std::uint64_t lowest) const {
        const std::string& given = text(name);
        std::uint64_t value = 0;
        const char* end = given.data() + given.size();
        const auto [stop, error] = std::from_chars(given.data(), end, value);
        if (error != std::errc() || stop != end || value < lowest ||
            value > std::numeric_limits<std::size_t>::max()) {
            throw UsageError(name + " must be a whole number of at least " +
                             std::to_string(lowest) + ", got '" + given + "'");
        }
        return value;
    }

    std::size_t count(const std::string& name) const {
        return static_cast<std::size_t>(number(name, 1));
    }

    std::optional<std::size_t> optional_count(const std::string& name) const {
        if (!has(name)) return std::nullopt;
        return count(name);
    }

    void refuse(const std::vector<std::string>& names, const std::string& reason) const {
        for (const std::string& name : names) {
            if (has(name)) throw UsageError(name + " " + reason);
        }
    }

private:
    std::map<std::string, std::string> values_;
};

using Clock = std::chrono::steady_clock;

double milliseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

Metric metric_option(const Options& options) {
    try {
        return parse_metric(options.text("--metric"));
    } catch (const std::invalid_argument& e) {
        throw UsageError(e.what());
    }
}

VectorStore read_store(const std::string& path, std::optional<std::size_t> limit) {
    const FloatTable table = read_fvecs(path, limit);
    std::vector<VectorId> ids(table.count());
    std::iota(ids.begin(), ids.end(), VectorId{0});
    VectorStore store(table.dim);
    store.add_batch(ids, table.values);
    return store;
}

void build(const Options& options, std::ostream& out) {
    const std::string& input = options.text("--input");
    const std::string& output = options.text("--output");
    const std::string& type = options.text("--type");
    const Metric metric = metric_option(options);
    const std::optional<std::size_t> limit = options.optional_count("--limit");
    if (type != "flat" && type != "ivf") {
        throw UsageError("unknown index type '" + type + "' (use flat or ivf)");
    }

    KMeansSettings settings;
    if (type == "ivf") {
        if (!options.has("--nlist")) {
            throw UsageError("--nlist is missing: an IVF index needs the number of clusters "
                             "(the square root of the number of vectors is a fair first try)");
        }
        settings.clusters = options.count("--nlist");
        if (options.has("--rounds")) settings.max_rounds = options.count("--rounds");
        if (options.has("--seed")) settings.seed = options.number("--seed", 0);
        settings.training_size = options.optional_count("--train");
    } else {
        options.refuse({"--nlist", "--seed", "--rounds", "--train"}, "is only for an IVF index");
    }

    std::error_code ignored;
    if (std::filesystem::equivalent(input, output, ignored)) {
        throw UsageError("--input and --output are the same file");
    }

    VectorStore store = read_store(input, limit);
    out << "read " << store.size() << " vectors of dimension " << store.dim() << "\n";
    const auto start = Clock::now();
    const AnyIndex index = type == "ivf"
                               ? AnyIndex(IvfIndex(std::move(store), metric, settings))
                               : AnyIndex(FlatIndex(std::move(store), metric));
    out << "built the " << type << " index in " << milliseconds_since(start) << " ms\n";
    std::visit([&output](const auto& built) { save_index(output, built); }, index);
    out << "saved " << output << " (" << std::filesystem::file_size(output) << " bytes)\n";
}

const char* value_heading(Metric metric) {
    switch (metric) {
        case Metric::Euclidean:
            return "distance";
        case Metric::DotProduct:
            return "dot_product";
        case Metric::Cosine:
            return "similarity";
    }
    throw std::invalid_argument("unknown metric");
}

void search(const Options& options, std::ostream& out, std::ostream& err) {
    const std::string& index_path = options.text("--index");
    const std::string& query_path = options.text("--queries");
    const std::size_t k = options.count("--k");
    const std::optional<std::size_t> nprobe = options.optional_count("--nprobe");
    const std::optional<std::size_t> limit = options.optional_count("--limit");

    const AnyIndex index = load_index(index_path);
    const FlatIndex* flat = std::get_if<FlatIndex>(&index);
    const IvfIndex* ivf = std::get_if<IvfIndex>(&index);
    if (flat != nullptr && nprobe) {
        throw UsageError("--nprobe is only for an IVF index, and " + index_path + " is flat");
    }
    if (ivf != nullptr && !nprobe) {
        throw UsageError("--nprobe is missing: " + index_path + " is an IVF index with " +
                         std::to_string(ivf->nlist()) + " clusters");
    }
    const Metric metric = flat != nullptr ? flat->metric() : ivf->metric();
    const FloatTable queries = read_fvecs(query_path, limit);

    std::vector<IvfSearchResult> found;
    found.reserve(queries.count());
    double time = 0.0;
    for (std::size_t q = 0; q < queries.count(); ++q) {
        const float* first = queries.values.data() + q * queries.dim;
        const std::vector<float> query(first, first + queries.dim);
        const auto start = Clock::now();
        found.push_back(flat != nullptr ? IvfSearchResult{flat->search(query, k), flat->size()}
                                        : ivf->search(query, k, *nprobe));
        time += milliseconds_since(start);
    }

    out << std::setw(8) << "query" << std::setw(8) << "rank" << std::setw(12) << "id"
        << std::setw(16) << value_heading(metric) << "\n"
        << std::setprecision(std::numeric_limits<float>::max_digits10);
    std::size_t comparisons = 0;
    for (std::size_t q = 0; q < found.size(); ++q) {
        comparisons += found[q].comparisons;
        for (std::size_t i = 0; i < found[q].results.size(); ++i) {
            const SearchResult& result = found[q].results[i];
            out << std::setw(8) << q << std::setw(8) << i + 1 << std::setw(12) << result.id
                << std::setw(16) << display_value(metric, result.distance) << "\n";
        }
    }
    const double query_count = static_cast<double>(found.size());
    err << found.size() << " queries, " << time / query_count << " ms and "
        << static_cast<double>(comparisons) / query_count << " of "
        << (flat != nullptr ? flat->size() : ivf->size())
        << " vectors compared per query on average\n";
}

void describe(const FlatIndex& index, std::ostream& out) {
    out << "type:       flat\n"
        << "metric:     " << metric_name(index.metric()) << "\n"
        << "dimension:  " << index.dim() << "\n"
        << "vectors:    " << index.size() << "\n";
}

void describe(const IvfIndex& index, std::ostream& out) {
    std::vector<std::size_t> sizes;
    for (std::size_t c = 0; c < index.nlist(); ++c) {
        sizes.push_back(index.boundaries()[c + 1] - index.boundaries()[c]);
    }
    const auto [smallest, largest] = std::minmax_element(sizes.begin(), sizes.end());
    out << "type:       ivf\n"
        << "metric:     " << metric_name(index.metric()) << "\n"
        << "dimension:  " << index.dim() << "\n"
        << "vectors:    " << index.size() << "\n"
        << "clusters:   " << index.nlist() << " ("
        << std::count(sizes.begin(), sizes.end(), std::size_t{0}) << " empty)\n"
        << "vectors per cluster: smallest " << *smallest << ", average "
        << static_cast<double>(index.size()) / static_cast<double>(index.nlist())
        << ", largest " << *largest << "\n";
}

void info(const Options& options, std::ostream& out) {
    const std::string& path = options.text("--index");
    const AnyIndex index = load_index(path);
    std::visit([&out](const auto& loaded) { describe(loaded, out); }, index);
    out << "file size:  " << std::filesystem::file_size(path) << " bytes\n";
}

void dispatch(const std::vector<std::string>& arguments, std::ostream& out, std::ostream& err) {
    if (arguments.empty()) throw UsageError("no command given");
    const std::string& command = arguments[0];
    if (command == "build") {
        build(Options(arguments, {"--input", "--output", "--type", "--metric", "--limit",
                                  "--nlist", "--seed", "--rounds", "--train"}),
              out);
    } else if (command == "search") {
        search(Options(arguments, {"--index", "--queries", "--k", "--nprobe", "--limit"}), out,
               err);
    } else if (command == "info") {
        info(Options(arguments, {"--index"}), out);
    } else if (command == "help" || command == "--help" || command == "-h") {
        out << usage;
    } else {
        throw UsageError("unknown command '" + command + "'");
    }
    if (!out.flush()) throw std::runtime_error("writing the output failed");
}

}

int run_command(const std::vector<std::string>& arguments, std::ostream& out, std::ostream& err) {
    try {
        dispatch(arguments, out, err);
        return 0;
    } catch (const UsageError& e) {
        err << "error: " << e.what() << "\nRun 'vf help' to see the options.\n";
        return 2;
    } catch (const std::exception& e) {
        err << "error: " << e.what() << "\n";
        return 1;
    }
}

}
