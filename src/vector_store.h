#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace vf {

using VectorId = std::int64_t;

// Keeps vectors of one fixed dimension, each with a unique ID.
//
// All numbers sit in one continuous array: the vector at position i starts at
// data() + i * dim(). Scanning them in order is then as cheap as possible.
//
// Every insert either succeeds completely or changes nothing.
class VectorStore {
public:
    // Throws std::invalid_argument if dim is 0.
    explicit VectorStore(std::size_t dim);

    // Throws std::invalid_argument if the length is wrong, the ID is already
    // used, or a value is NaN or infinite.
    void add(VectorId id, const std::vector<float>& values);

    // Adds many vectors at once. `values` holds them back to back, so it must
    // have ids.size() * dim() numbers. The whole batch is checked before any of
    // it is stored, with the same rules as add().
    void add_batch(const std::vector<VectorId>& ids, const std::vector<float>& values);

    std::size_t dim() const { return dim_; }
    std::size_t size() const { return ids_.size(); }
    bool empty() const { return ids_.empty(); }

    // Position of an ID, or nothing if it is not stored.
    std::optional<std::size_t> find(VectorId id) const;

    // Both throw std::out_of_range for a bad position. The pointer refers to
    // dim() floats and stays valid until the next insert.
    const float* vector_at(std::size_t position) const;
    VectorId id_at(std::size_t position) const;

    // Unchecked access for search loops.
    const float* data() const { return values_.data(); }
    const std::vector<VectorId>& ids() const { return ids_; }

private:
    void append(const VectorId* ids, std::size_t count, const float* values);

    std::size_t dim_;
    std::vector<float> values_;
    std::vector<VectorId> ids_;
    std::unordered_map<VectorId, std::size_t> position_of_;
};

}  // namespace vf
