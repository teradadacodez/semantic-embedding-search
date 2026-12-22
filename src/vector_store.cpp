#include "vector_store.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vf {

VectorStore::VectorStore(std::size_t dim) : dim_(dim) {
    if (dim == 0) {
        throw std::invalid_argument("vector dimension must be at least 1");
    }
}

void VectorStore::add(VectorId id, const std::vector<float>& values) {
    if (values.size() != dim_) {
        throw std::invalid_argument("expected a vector of dimension " + std::to_string(dim_) +
                                    ", got " + std::to_string(values.size()));
    }
    append(&id, 1, values.data());
}

void VectorStore::add_batch(const std::vector<VectorId>& ids, const std::vector<float>& values) {
    // Dividing instead of computing ids.size() * dim_ avoids integer overflow.
    if (values.size() % dim_ != 0 || values.size() / dim_ != ids.size()) {
        throw std::invalid_argument("batch has " + std::to_string(ids.size()) + " IDs but " +
                                    std::to_string(values.size()) + " values (dimension " +
                                    std::to_string(dim_) + ")");
    }
    append(ids.data(), ids.size(), values.data());
}

void VectorStore::append(const VectorId* ids, std::size_t count, const float* values) {
    // Step 1: check everything. Nothing is stored yet.
    for (std::size_t i = 0; i < count; ++i) {
        if (position_of_.count(ids[i]) != 0) {
            throw std::invalid_argument("ID " + std::to_string(ids[i]) + " is already stored");
        }
        const float* vector = values + i * dim_;
        if (!std::all_of(vector, vector + dim_, [](float x) { return std::isfinite(x); })) {
            throw std::invalid_argument("vector with ID " + std::to_string(ids[i]) +
                                        " contains NaN or infinity");
        }
    }

    // The same ID twice inside one batch. Sorting puts repeats side by side.
    std::vector<VectorId> sorted(ids, ids + count);
    std::sort(sorted.begin(), sorted.end());
    const auto repeat = std::adjacent_find(sorted.begin(), sorted.end());
    if (repeat != sorted.end()) {
        throw std::invalid_argument("ID " + std::to_string(*repeat) +
                                    " appears more than once in the batch");
    }

    // Step 2: store it. If memory runs out halfway, undo what was added.
    const std::size_t old_count = ids_.size();
    try {
        values_.insert(values_.end(), values, values + count * dim_);
        ids_.insert(ids_.end(), ids, ids + count);
        for (std::size_t i = 0; i < count; ++i) {
            position_of_.emplace(ids[i], old_count + i);
        }
    } catch (...) {
        values_.resize(old_count * dim_);
        ids_.resize(old_count);
        for (std::size_t i = 0; i < count; ++i) {
            position_of_.erase(ids[i]);
        }
        throw;
    }
}

std::optional<std::size_t> VectorStore::find(VectorId id) const {
    const auto it = position_of_.find(id);
    if (it == position_of_.end()) return std::nullopt;
    return it->second;
}

const float* VectorStore::vector_at(std::size_t position) const {
    if (position >= size()) {
        throw std::out_of_range("no vector at position " + std::to_string(position));
    }
    return values_.data() + position * dim_;
}

VectorId VectorStore::id_at(std::size_t position) const {
    if (position >= size()) {
        throw std::out_of_range("no vector at position " + std::to_string(position));
    }
    return ids_[position];
}

}  // namespace vf
