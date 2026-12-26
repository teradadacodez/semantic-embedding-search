#pragma once

#include <filesystem>
#include <variant>

#include "flat_index.h"
#include "ivf_index.h"

namespace vf {

using AnyIndex = std::variant<FlatIndex, IvfIndex>;

void save_index(const std::filesystem::path& path, const FlatIndex& index);
void save_index(const std::filesystem::path& path, const IvfIndex& index);

AnyIndex load_index(const std::filesystem::path& path);

}
