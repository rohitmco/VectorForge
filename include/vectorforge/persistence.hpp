#pragma once

#include "storage.hpp"

#include <filesystem>

namespace vf {

void save_storage(const VectorStorage& storage,
                  const std::filesystem::path& path);
VectorStorage load_storage(const std::filesystem::path& path);

} // namespace vf
