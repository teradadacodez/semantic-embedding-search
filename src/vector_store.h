#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace vf {

using VectorId = std::int64_t;

class VectorStore {
public:
    explicit VectorStore(std::size_t dim);

    void add(VectorId id, const std::vector<float>& values);

    void add_batch(const std::vector<VectorId>& ids, const std::vector<float>& values);

    std::size_t dim() const { return dim_; }
    std::size_t size() const { return ids_.size(); }
    bool empty() const { return ids_.empty(); }

    std::optional<std::size_t> find(VectorId id) const;

    const float* vector_at(std::size_t position) const;
    VectorId id_at(std::size_t position) const;

    const float* data() const { return values_.data(); }
    const std::vector<VectorId>& ids() const { return ids_; }

private:
    void append(const VectorId* ids, std::size_t count, const float* values);

    std::size_t dim_;
    std::vector<float> values_;
    std::vector<VectorId> ids_;
    std::unordered_map<VectorId, std::size_t> position_of_;
};

}
