#pragma once

#include "metrics.hpp"
#include "storage.hpp"

namespace vf {

std::vector<SearchResult> brute_force_search(const VectorStorage& storage,
                                             const std::vector<float>& query,
                                             std::size_t k,
                                             Metric metric = Metric::Cosine);

} // namespace vf
