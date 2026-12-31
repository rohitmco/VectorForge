#pragma once

#include "exact_search.hpp"

#include <filesystem>

namespace vf {

class IVFIndex {
public:
    explicit IVFIndex(std::size_t dimension,
                      std::size_t clusters,
                      std::size_t iterations = 20,
                      std::uint32_t seed = 42);

    void build(const VectorStorage& storage);
    std::vector<SearchResult> search(const VectorStorage& storage,
                                     const std::vector<float>& query,
                                     std::size_t k,
                                     std::size_t probes,
                                     Metric metric) const;

    std::size_t cluster_count() const noexcept { return centroids_.size(); }
    std::size_t memory_bytes() const noexcept;
    void save(const std::filesystem::path& path) const;
    void load(const std::filesystem::path& path);

private:
    std::size_t dimension_;
    std::size_t clusters_;
    std::size_t iterations_;
    std::uint32_t seed_;
    std::uint64_t built_version_{0};
    std::vector<std::vector<float>> centroids_;
    std::vector<std::vector<VectorId>> lists_;
};

} // namespace vf
