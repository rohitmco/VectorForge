#include "vectorforge/exact_search.hpp"

#include <algorithm>

namespace vf {

std::vector<SearchResult> brute_force_search(const VectorStorage& storage,
                                             const std::vector<float>& query,
                                             std::size_t k,
                                             Metric metric) {
    validate_vector(query, storage.dimension());
    if (k == 0) {
        return {};
    }

    // Exact search checks every stored vector. This is also our recall baseline.
    const auto records = storage.snapshot();
    std::vector<SearchResult> results;
    results.reserve(records.size());

    for (const auto& record : records) {
        results.push_back({record.id, score(query, record.values, metric)});
    }

    const std::size_t result_count = std::min(k, results.size());
    std::partial_sort(
        results.begin(), results.begin() + static_cast<std::ptrdiff_t>(result_count),
        results.end(),
        [](const SearchResult& first, const SearchResult& second) {
            return first.score > second.score;
        });

    results.resize(result_count);
    return results;
}

} // namespace vf
