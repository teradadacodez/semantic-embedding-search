#include "serialization.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "bytes.h"
#include "check.h"

using namespace vf;
using Vec = std::vector<float>;

namespace {

const std::filesystem::path path = "test_serialization.tmpdata";
const std::filesystem::path temporary_path = "test_serialization.tmpdata.tmp";
const std::vector<Metric> all_metrics{Metric::Euclidean, Metric::DotProduct, Metric::Cosine};

constexpr std::size_t version_at = 4;
constexpr std::size_t type_at = 8;
constexpr std::size_t metric_at = 12;
constexpr std::size_t dim_at = 16;
constexpr std::size_t count_at = 24;
constexpr std::size_t nlist_at = 32;
constexpr std::size_t header_size = 40;

KMeansSettings clusters(std::size_t count) {
    KMeansSettings settings;
    settings.clusters = count;
    return settings;
}

Vec random_vector(std::mt19937_64& rng, std::size_t dim) {
    Vec vector(dim);
    for (float& x : vector) x = static_cast<float>(rng() % 2000001) / 1000000.0f - 1.0f;
    return vector;
}

VectorStore random_store(std::size_t count, std::size_t dim, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    VectorStore store(dim);
    for (std::size_t i = 0; i < count; ++i) {
        const VectorId id = static_cast<VectorId>(count - i) * 5000000000 - 7;
        store.add(id, random_vector(rng, dim));
    }
    return store;
}

VectorStore small_store() {
    VectorStore store(2);
    store.add_batch({10, 20, 30, 40}, {1, 1, 1, 2, 9, 9, 9, 8});
    return store;
}

bool same_results(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](const SearchResult& x, const SearchResult& y) {
                          return x.id == y.id && x.distance == y.distance;
                      });
}

std::string file_bytes() {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void write_bytes(const std::string& bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

template <typename Value>
std::string bytes_of(Value value) {
    unsigned char bytes[sizeof(Value)];
    encode(value, bytes);
    return {reinterpret_cast<const char*>(bytes), sizeof(Value)};
}

template <typename Value>
std::string with(std::string bytes, std::size_t position, Value value) {
    return bytes.replace(position, sizeof(Value), bytes_of(value));
}

std::string error_from_loading() {
    try {
        load_index(path);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

bool refuses(const std::string& bytes, const std::string& words) {
    write_bytes(bytes);
    const std::string error = error_from_loading();
    if (error.find(words) != std::string::npos &&
        error.find(path.string()) != std::string::npos) {
        return true;
    }
    std::cerr << "expected '" << words << "', got '" << error << "'\n";
    return false;
}

std::string flat_file() {
    save_index(path, FlatIndex(small_store(), Metric::Euclidean));
    return file_bytes();
}

std::string ivf_file(Metric metric = Metric::Euclidean) {
    save_index(path, IvfIndex(small_store(), metric, clusters(2)));
    return file_bytes();
}

void flat_round_trip() {
    std::mt19937_64 rng(51);
    const VectorStore store = random_store(3000, 13, 52);
    for (const Metric metric : all_metrics) {
        const FlatIndex index(store, metric);
        save_index(path, index);
        const AnyIndex loaded = load_index(path);
        CHECK(std::holds_alternative<FlatIndex>(loaded));
        const FlatIndex& again = std::get<FlatIndex>(loaded);
        CHECK(again.metric() == metric);
        CHECK(again.dim() == 13);
        CHECK(again.store().ids() == store.ids());
        CHECK(std::equal(store.data(), store.data() + 3000 * 13, again.store().data()));
        for (int q = 0; q < 10; ++q) {
            const Vec query = random_vector(rng, 13);
            for (const std::size_t k : std::vector<std::size_t>{1, 10, 4000}) {
                CHECK(same_results(again.search(query, k), index.search(query, k)));
            }
        }
    }
}

void ivf_round_trip() {
    std::mt19937_64 rng(53);
    const VectorStore store = random_store(3000, 13, 54);
    for (const Metric metric : all_metrics) {
        const IvfIndex index(store, metric, clusters(40));
        save_index(path, index);
        const AnyIndex loaded = load_index(path);
        CHECK(std::holds_alternative<IvfIndex>(loaded));
        const IvfIndex& again = std::get<IvfIndex>(loaded);
        CHECK(again.metric() == metric);
        CHECK(again.dim() == 13);
        CHECK(again.ids() == index.ids());
        CHECK(again.values() == index.values());
        CHECK(again.centres() == index.centres());
        CHECK(again.boundaries() == index.boundaries());
        for (int q = 0; q < 10; ++q) {
            const Vec query = random_vector(rng, 13);
            for (const std::size_t nprobe : std::vector<std::size_t>{1, 6, 40}) {
                const auto expected = index.search(query, 10, nprobe);
                const auto found = again.search(query, 10, nprobe);
                CHECK(same_results(found.results, expected.results));
                CHECK(found.comparisons == expected.comparisons);
            }
        }
    }
}

void extreme_values_survive() {
    const VectorId lowest = std::numeric_limits<VectorId>::min();
    const VectorId highest = std::numeric_limits<VectorId>::max();
    VectorStore store(2);
    store.add_batch({lowest, highest, 26}, {1e-40f, -0.0f, 3.4e38f, 10.0f, 0.1f, -7.25f});
    save_index(path, FlatIndex(store, Metric::Euclidean));
    const AnyIndex loaded = load_index(path);
    const VectorStore& again = std::get<FlatIndex>(loaded).store();
    CHECK(again.ids() == store.ids());
    for (std::size_t i = 0; i < 6; ++i) {
        CHECK(bytes_of(again.data()[i]) == bytes_of(store.data()[i]));
    }

    save_index(path, FlatIndex(VectorStore(3), Metric::DotProduct));
    const AnyIndex empty = load_index(path);
    CHECK(std::get<FlatIndex>(empty).size() == 0);
    CHECK(std::get<FlatIndex>(empty).dim() == 3);
}

void bytes_are_as_documented() {
    VectorStore store(2);
    store.add_batch({7, 8}, {1.0f, -2.0f, 1.0f, -2.0f});
    const std::string body = bytes_of(std::int64_t{7}) + bytes_of(std::int64_t{8}) +
                             bytes_of(1.0f) + bytes_of(-2.0f) + bytes_of(1.0f) + bytes_of(-2.0f);

    save_index(path, FlatIndex(store, Metric::DotProduct));
    CHECK(file_bytes() == std::string("VFIX\x01\0\0\0\x01\0\0\0\x02\0\0\0"
                                      "\x02\0\0\0\0\0\0\0\x02\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
                                      header_size) +
                              body);

    save_index(path, IvfIndex(store, Metric::Euclidean, clusters(1)));
    CHECK(file_bytes() == std::string("VFIX\x01\0\0\0\x02\0\0\0\x01\0\0\0"
                                      "\x02\0\0\0\0\0\0\0\x02\0\0\0\0\0\0\0\x01\0\0\0\0\0\0\0",
                                      header_size) +
                              body + bytes_of(1.0f) + bytes_of(-2.0f) +
                              bytes_of(std::uint64_t{0}) + bytes_of(std::uint64_t{2}));
}

void every_cut_and_extra_byte_is_refused() {
    for (const std::string& whole : {flat_file(), ivf_file()}) {
        CHECK(refuses("", "is empty"));
        for (std::size_t length = 1; length < whole.size(); ++length) {
            CHECK(refuses(whole.substr(0, length), length < 4 ? "not a VectorForge" : "cut off"));
        }
        CHECK(refuses(whole + '\0', "extra data"));
        write_bytes(whole);
        CHECK(error_from_loading().empty());
    }
}

void bad_headers_are_refused() {
    const std::uint64_t huge = std::numeric_limits<std::uint64_t>::max();
    for (const std::string& whole : {flat_file(), ivf_file()}) {
        CHECK(refuses("XFIX" + whole.substr(4), "not a VectorForge"));
        CHECK(refuses("VFIY" + whole.substr(4), "not a VectorForge"));
        CHECK(refuses(with(whole, version_at, std::uint32_t{2}), "format version 2"));
        CHECK(refuses(with(whole, version_at, std::uint32_t{0}), "format version 0"));
        CHECK(refuses(with(whole, type_at, std::uint32_t{3}), "unknown index type (3)"));
        CHECK(refuses(with(whole, metric_at, std::uint32_t{0}), "unknown metric (0)"));
        CHECK(refuses(with(whole, metric_at, std::uint32_t{4}), "unknown metric (4)"));
        CHECK(refuses(with(whole, dim_at, std::uint64_t{0}), "dimension is 0"));
        CHECK(refuses(with(whole, dim_at, std::uint64_t{3}), "cut off"));
        CHECK(refuses(with(whole, dim_at, std::uint64_t{1}), "extra data"));
        CHECK(refuses(with(whole, dim_at, huge), "impossible"));
        CHECK(refuses(with(whole, dim_at, huge / 4 + 2), "impossible"));
        CHECK(refuses(with(whole, dim_at, std::uint64_t{1} << 40), "cut off"));
        CHECK(refuses(with(whole, count_at, std::uint64_t{5}), "cut off"));
        CHECK(refuses(with(whole, count_at, huge), "impossible"));
        CHECK(refuses(with(whole, count_at, std::uint64_t{1} << 40), "cut off"));
    }
    CHECK(refuses(with(flat_file(), nlist_at, std::uint64_t{2}), "clusters do not fit"));
    CHECK(refuses(with(ivf_file(), nlist_at, std::uint64_t{0}), "clusters do not fit"));
    CHECK(refuses(with(ivf_file(), nlist_at, std::uint64_t{5}), "clusters do not fit"));
    CHECK(refuses(with(ivf_file(), nlist_at, huge), "clusters do not fit"));
    CHECK(refuses(with(ivf_file(), nlist_at, std::uint64_t{3}), "cut off"));
    CHECK(refuses(with(ivf_file(), type_at, std::uint32_t{1}), "clusters do not fit"));
}

void bad_contents_are_refused() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::size_t vectors_at = header_size + 4 * 8;
    const std::size_t centres_at = vectors_at + 8 * 4;
    const std::size_t boundaries_at = centres_at + 4 * 4;

    for (const std::string& whole : {flat_file(), ivf_file()}) {
        const std::int64_t second_id = decode<std::int64_t>(
            reinterpret_cast<const unsigned char*>(whole.data()) + header_size + 8);
        CHECK(refuses(with(whole, header_size, second_id),
                      "damaged: ID " + std::to_string(second_id)));
        CHECK(refuses(with(whole, vectors_at + 4, nan), "NaN"));
        const std::string zero = with(with(whole, vectors_at, 0.0f), vectors_at + 4, 0.0f);
        CHECK(refuses(with(zero, metric_at, std::uint32_t{3}), "all zeros"));
    }
    const std::string whole = ivf_file();
    CHECK(whole.size() == boundaries_at + 3 * 8);
    CHECK(refuses(with(whole, centres_at, nan), "centres contain NaN"));
    CHECK(refuses(with(whole, boundaries_at, std::uint64_t{1}), "boundaries"));
    CHECK(refuses(with(whole, boundaries_at + 8, std::uint64_t{5}), "outside the vectors"));
    CHECK(refuses(with(whole, boundaries_at + 16, std::uint64_t{3}), "boundaries"));
}

void saving_replaces_the_old_file_only_when_finished() {
    save_index(path, FlatIndex(random_store(50, 4, 55), Metric::Cosine));
    save_index(path, FlatIndex(small_store(), Metric::Euclidean));
    const AnyIndex replaced = load_index(path);
    CHECK(std::get<FlatIndex>(replaced).size() == 4);
    CHECK(!std::filesystem::exists(temporary_path));

    const std::string before = file_bytes();
    std::filesystem::create_directory(temporary_path);
    CHECK_THROWS(save_index(path, FlatIndex(random_store(50, 4, 56), Metric::Cosine)),
                 std::runtime_error);
    CHECK(file_bytes() == before);
    CHECK(std::filesystem::is_directory(temporary_path));
    std::filesystem::remove(temporary_path);
}

void a_failed_save_leaves_no_temporary_file() {
    std::filesystem::remove(path);
    std::filesystem::create_directory(path);
    CHECK_THROWS(save_index(path, FlatIndex(small_store(), Metric::Euclidean)),
                 std::runtime_error);
    CHECK(!std::filesystem::exists(temporary_path));
    CHECK(error_from_loading().find("cannot open") != std::string::npos);
    std::filesystem::remove(path);
    CHECK(error_from_loading().find("cannot open") != std::string::npos);
    CHECK_THROWS(
        save_index("no_such_folder/index.vfidx", FlatIndex(small_store(), Metric::Euclidean)),
        std::runtime_error);
}

}

int main() {
    flat_round_trip();
    ivf_round_trip();
    extreme_values_survive();
    bytes_are_as_documented();
    every_cut_and_extra_byte_is_refused();
    bad_headers_are_refused();
    bad_contents_are_refused();
    saving_replaces_the_old_file_only_when_finished();
    a_failed_save_leaves_no_temporary_file();
    std::filesystem::remove(path);
    return check::finish("test_serialization");
}
