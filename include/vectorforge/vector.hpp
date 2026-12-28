#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace vf {

using VectorId = std::uint64_t;

struct VectorRecord {
    VectorId id{};
    std::vector<float> values;
};

struct SearchResult {
    VectorId id{};
    float score{};
};

enum class Metric {
    Cosine,
    Euclidean,
    DotProduct
};

inline void validate_vector(const std::vector<float>& values,
                            std::size_t expected_dimension = 0) {
    if (values.empty()) {
        throw std::invalid_argument("vectors must not be empty");
    }
    if (expected_dimension != 0 && values.size() != expected_dimension) {
        throw std::invalid_argument("vector dimension mismatch");
    }
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("vector values must be finite");
        }
    }
}

} // namespace vf
