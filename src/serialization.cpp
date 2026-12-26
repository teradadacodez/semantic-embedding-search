#include "serialization.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "bytes.h"

namespace vf {

namespace {

const std::string marker = "VFIX";
constexpr std::uint32_t format_version = 1;
constexpr std::uint32_t flat_type = 1;
constexpr std::uint32_t ivf_type = 2;
constexpr std::size_t buffer_bytes = 65536;

struct Header {
    std::uint32_t type = 0;
    Metric metric = Metric::Euclidean;
    std::uint64_t dim = 0;
    std::uint64_t count = 0;
    std::uint64_t nlist = 0;
};

std::string quoted(const std::filesystem::path& path) {
    return "'" + path.string() + "'";
}

std::uint32_t metric_code(Metric metric) {
    switch (metric) {
        case Metric::Euclidean:
            return 1;
        case Metric::DotProduct:
            return 2;
        case Metric::Cosine:
            return 3;
    }
    throw std::invalid_argument("unknown metric");
}

std::optional<Metric> metric_from(std::uint32_t code) {
    for (const Metric metric : {Metric::Euclidean, Metric::DotProduct, Metric::Cosine}) {
        if (metric_code(metric) == code) return metric;
    }
    return std::nullopt;
}

class TemporaryFile {
public:
    explicit TemporaryFile(std::filesystem::path path)
        : path_(std::move(path)), stream_(path_, std::ios::binary | std::ios::trunc) {
        if (!stream_) {
            throw std::runtime_error("cannot create " + quoted(path_));
        }
    }
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    ~TemporaryFile() {
        if (renamed_) return;
        stream_.close();
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }

    std::ofstream& stream() { return stream_; }

    void rename_to(const std::filesystem::path& target) {
        stream_.close();
        if (!stream_) {
            throw std::runtime_error("writing " + quoted(path_) + " failed");
        }
        std::error_code error;
        std::filesystem::rename(path_, target, error);
        if (error) {
            throw std::runtime_error("cannot replace " + quoted(target) + ": " +
                                     error.message());
        }
        renamed_ = true;
    }

private:
    std::filesystem::path path_;
    std::ofstream stream_;
    bool renamed_ = false;
};

class Writer {
public:
    explicit Writer(std::ofstream& file) : file_(file) { buffer_.reserve(buffer_bytes); }

    template <typename Value>
    void value(Value item) {
        if (buffer_.size() + sizeof(Value) > buffer_bytes) flush();
        const std::size_t start = buffer_.size();
        buffer_.resize(start + sizeof(Value));
        encode(item, buffer_.data() + start);
    }

    template <typename Value>
    void values(const Value* items, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) value(items[i]);
    }

    void flush() {
        file_.write(reinterpret_cast<const char*>(buffer_.data()),
                    static_cast<std::streamsize>(buffer_.size()));
        buffer_.clear();
    }

private:
    std::ofstream& file_;
    std::vector<unsigned char> buffer_;
};

template <typename WriteBody>
void save(const std::filesystem::path& path, const Header& header, WriteBody write_body) {
    std::filesystem::path temporary_path = path;
    temporary_path += ".tmp";

    TemporaryFile temporary(temporary_path);
    temporary.stream().write(marker.data(), static_cast<std::streamsize>(marker.size()));

    Writer writer(temporary.stream());
    writer.value(format_version);
    writer.value(header.type);
    writer.value(metric_code(header.metric));
    writer.value(header.dim);
    writer.value(header.count);
    writer.value(header.nlist);
    write_body(writer);
    writer.flush();
    temporary.rename_to(path);
}

class Reader {
public:
    explicit Reader(const std::filesystem::path& path) : name_(quoted(path)) {
        std::error_code error;
        bytes_left_ = std::filesystem::file_size(path, error);
        file_.open(path, std::ios::binary);
        if (error || !file_) {
            throw std::runtime_error("cannot open " + name_);
        }
    }

    const std::string& name() const { return name_; }
    std::uintmax_t bytes_left() const { return bytes_left_; }

    std::string text(std::size_t length) {
        std::string result(length, '\0');
        fetch(result.data(), length);
        return result;
    }

    template <typename Value>
    Value value() {
        unsigned char bytes[sizeof(Value)];
        fetch(reinterpret_cast<char*>(bytes), sizeof(Value));
        return decode<Value>(bytes);
    }

    template <typename Value>
    std::vector<Value> values(std::size_t count) {
        std::vector<Value> result(count);
        std::vector<unsigned char> buffer(buffer_bytes);
        const std::size_t per_buffer = buffer_bytes / sizeof(Value);
        for (std::size_t done = 0; done < count;) {
            const std::size_t now = std::min(per_buffer, count - done);
            fetch(reinterpret_cast<char*>(buffer.data()), now * sizeof(Value));
            for (std::size_t i = 0; i < now; ++i) {
                result[done + i] = decode<Value>(buffer.data() + i * sizeof(Value));
            }
            done += now;
        }
        return result;
    }

private:
    void fetch(char* target, std::size_t length) {
        if (bytes_left_ < length) {
            throw std::runtime_error(name_ + " is cut off");
        }
        if (!file_.read(target, static_cast<std::streamsize>(length))) {
            throw std::runtime_error("reading " + name_ + " failed");
        }
        bytes_left_ -= length;
    }

    std::string name_;
    std::ifstream file_;
    std::uintmax_t bytes_left_ = 0;
};

class SizeSum {
public:
    void add_product(std::uint64_t a, std::uint64_t b, std::uint64_t c) {
        add(times(times(a, b), c));
    }

    bool fits() const { return fits_; }
    std::uint64_t total() const { return total_; }

private:
    static constexpr std::uint64_t highest = std::numeric_limits<std::uint64_t>::max();

    std::uint64_t times(std::uint64_t a, std::uint64_t b) {
        if (b != 0 && a > highest / b) {
            fits_ = false;
            return 0;
        }
        return a * b;
    }

    void add(std::uint64_t amount) {
        if (amount > highest - total_) {
            fits_ = false;
            return;
        }
        total_ += amount;
    }

    std::uint64_t total_ = 0;
    bool fits_ = true;
};

Header read_header(Reader& reader) {
    const std::string& name = reader.name();
    if (reader.bytes_left() == 0) {
        throw std::runtime_error(name + " is empty");
    }
    if (reader.bytes_left() < marker.size() || reader.text(marker.size()) != marker) {
        throw std::runtime_error(name + " is not a VectorForge index");
    }
    const auto version = reader.value<std::uint32_t>();
    if (version != format_version) {
        throw std::runtime_error(name + " uses format version " + std::to_string(version) +
                                 ", but this program reads only version " +
                                 std::to_string(format_version));
    }

    Header header;
    header.type = reader.value<std::uint32_t>();
    if (header.type != flat_type && header.type != ivf_type) {
        throw std::runtime_error(name + " has an unknown index type (" +
                                 std::to_string(header.type) + ")");
    }
    const auto code = reader.value<std::uint32_t>();
    const std::optional<Metric> metric = metric_from(code);
    if (!metric) {
        throw std::runtime_error(name + " has an unknown metric (" + std::to_string(code) + ")");
    }
    header.metric = *metric;
    header.dim = reader.value<std::uint64_t>();
    header.count = reader.value<std::uint64_t>();
    header.nlist = reader.value<std::uint64_t>();
    return header;
}

void check_sizes(const Reader& reader, const Header& header) {
    const std::string& name = reader.name();
    if (header.dim == 0) {
        throw std::runtime_error(name + " is damaged: the dimension is 0");
    }
    const bool is_flat = header.type == flat_type;
    if (is_flat ? header.nlist != 0 : header.nlist == 0 || header.nlist > header.count) {
        throw std::runtime_error(name + " is damaged: " + std::to_string(header.nlist) +
                                 " clusters do not fit " + (is_flat ? "a flat" : "an IVF") +
                                 " index of " + std::to_string(header.count) + " vectors");
    }

    SizeSum needed;
    needed.add_product(header.count, 1, sizeof(VectorId));
    needed.add_product(header.count, header.dim, sizeof(float));
    if (!is_flat) {
        needed.add_product(header.nlist, header.dim, sizeof(float));
        needed.add_product(header.nlist + 1, 1, sizeof(std::uint64_t));
    }
    if (!needed.fits() || needed.total() > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error(name + " is damaged: the sizes in its header are impossible");
    }
    if (needed.total() != reader.bytes_left()) {
        const bool too_short = reader.bytes_left() < needed.total();
        throw std::runtime_error(name + (too_short ? " is cut off" : " has extra data") +
                                 ": the header promises " + std::to_string(needed.total()) +
                                 " more bytes, the file has " +
                                 std::to_string(reader.bytes_left()));
    }
}

AnyIndex read_body(Reader& reader, const Header& header) {
    const std::size_t dim = static_cast<std::size_t>(header.dim);
    const std::size_t count = static_cast<std::size_t>(header.count);
    std::vector<VectorId> ids = reader.values<VectorId>(count);
    std::vector<float> values = reader.values<float>(count * dim);

    if (header.type == flat_type) {
        VectorStore store(dim);
        store.add_batch(ids, values);
        return FlatIndex(std::move(store), header.metric);
    }

    const std::size_t nlist = static_cast<std::size_t>(header.nlist);
    IvfParts parts;
    parts.dim = dim;
    parts.metric = header.metric;
    parts.ids = std::move(ids);
    parts.values = std::move(values);
    parts.centres = reader.values<float>(nlist * dim);
    const std::vector<std::uint64_t> boundaries = reader.values<std::uint64_t>(nlist + 1);
    parts.boundaries.reserve(boundaries.size());
    for (const std::uint64_t boundary : boundaries) {
        if (boundary > header.count) {
            throw std::invalid_argument("a cluster boundary lies outside the vectors");
        }
        parts.boundaries.push_back(static_cast<std::size_t>(boundary));
    }
    return IvfIndex(std::move(parts));
}

}

void save_index(const std::filesystem::path& path, const FlatIndex& index) {
    const Header header{flat_type, index.metric(), index.dim(), index.size(), 0};
    save(path, header, [&index](Writer& writer) {
        writer.values(index.store().ids().data(), index.size());
        writer.values(index.store().data(), index.size() * index.dim());
    });
}

void save_index(const std::filesystem::path& path, const IvfIndex& index) {
    const Header header{ivf_type, index.metric(), index.dim(), index.size(), index.nlist()};
    save(path, header, [&index](Writer& writer) {
        writer.values(index.ids().data(), index.ids().size());
        writer.values(index.values().data(), index.values().size());
        writer.values(index.centres().data(), index.centres().size());
        for (const std::size_t boundary : index.boundaries()) {
            writer.value(static_cast<std::uint64_t>(boundary));
        }
    });
}

AnyIndex load_index(const std::filesystem::path& path) {
    Reader reader(path);
    const Header header = read_header(reader);
    check_sizes(reader, header);
    try {
        return read_body(reader, header);
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error(reader.name() + " is damaged: " + e.what());
    }
}

}
