#pragma once

#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

#include "ivf_index.h"
#include "topk.h"

namespace vf {

std::vector<SearchResult> closest_by_heap(const std::vector<float>& distances, std::size_t k);

std::vector<SearchResult> closest_by_full_sort(const std::vector<float>& distances,
                                               std::size_t k);

std::vector<std::size_t> clusters_to_search(const IvfIndex& index, const std::vector<float>& query,
                                            std::size_t nprobe);

std::vector<SearchResult> scan_cluster_order(const IvfIndex& index,
                                             const std::vector<std::size_t>& clusters,
                                             const std::vector<float>& query, std::size_t k);

std::vector<SearchResult> scan_input_order(const IvfIndex& index,
                                           const std::vector<float>& input_values,
                                           const std::vector<std::size_t>& clusters,
                                           const std::vector<float>& query, std::size_t k);

int run_design_command(const std::vector<std::string>& arguments, std::ostream& out,
                       std::ostream& err);

}
