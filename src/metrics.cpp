#include "vectorforge/metrics.hpp"

#include <cmath>

namespace vf {
namespace {

void check_dimensions(const std::vector<float>& first,
                      const std::vector<float>& second) {
    if (first.empty() || first.size() != second.size()) {
        throw std::invalid_argument("vector dimension mismatch");
    }
}

float dot_product_unchecked(const std::vector<float>& first,
                            const std::vector<float>& second) {
    check_dimensions(first, second);
    double total = 0.0;
    for (std::size_t i = 0; i < first.size(); ++i) {
        total += static_cast<double>(first[i]) * second[i];
    }
    return static_cast<float>(total);
}

float euclidean_distance_unchecked(const std::vector<float>& first,
                                   const std::vector<float>& second) {
    check_dimensions(first, second);
    double total = 0.0;
    for (std::size_t i = 0; i < first.size(); ++i) {
        const double difference = static_cast<double>(first[i]) - second[i];
        total += difference * difference;
    }
    return static_cast<float>(std::sqrt(total));
}

float cosine_similarity_unchecked(const std::vector<float>& first,
                                  const std::vector<float>& second) {
    check_dimensions(first, second);
    double product = 0.0;
    double first_length = 0.0;
    double second_length = 0.0;
    for (std::size_t i = 0; i < first.size(); ++i) {
        product += static_cast<double>(first[i]) * second[i];
        first_length += static_cast<double>(first[i]) * first[i];
        second_length += static_cast<double>(second[i]) * second[i];
    }
    if (first_length == 0.0 || second_length == 0.0) {
        return 0.0f;
    }
    return static_cast<float>(product / std::sqrt(first_length * second_length));
}

} // namespace

float dot_product(const std::vector<float>& first,
                  const std::vector<float>& second) {
    validate_vector(first);
    validate_vector(second, first.size());
    return dot_product_unchecked(first, second);
}

float euclidean_distance(const std::vector<float>& first,
                         const std::vector<float>& second) {
    validate_vector(first);
    validate_vector(second, first.size());
    return euclidean_distance_unchecked(first, second);
}

float cosine_similarity(const std::vector<float>& first,
                        const std::vector<float>& second) {
    validate_vector(first);
    validate_vector(second, first.size());
    return cosine_similarity_unchecked(first, second);
}

float score(const std::vector<float>& first,
            const std::vector<float>& second,
            Metric metric) {
    switch (metric) {
    case Metric::Cosine:
        return cosine_similarity_unchecked(first, second);
    case Metric::DotProduct:
        return dot_product_unchecked(first, second);
    case Metric::Euclidean:
        // Search results are sorted from highest score to lowest score.
        return -euclidean_distance_unchecked(first, second);
    }
    return 0.0f;
}

} // namespace vf
