#pragma once

#include <cstddef>
#include <vector>

#include "distance.h"
#include "vector_store.h"

namespace vf {

void check_vectors(const std::vector<VectorId>& ids, const float* values, std::size_t dim,
                   Metric metric);

void check_query(const std::vector<float>& query, std::size_t dim, Metric metric);

}
