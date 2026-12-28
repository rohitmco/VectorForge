#pragma once

#include "vector.hpp"

namespace vf {

float dot_product(const std::vector<float>& first,
                  const std::vector<float>& second);
float euclidean_distance(const std::vector<float>& first,
                         const std::vector<float>& second);
float cosine_similarity(const std::vector<float>& first,
                        const std::vector<float>& second);
float score(const std::vector<float>& first,
            const std::vector<float>& second,
            Metric metric);

} // namespace vf
