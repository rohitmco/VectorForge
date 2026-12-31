#pragma once

#include "exact_search.hpp"

#include <filesystem>
#include <unordered_map>

namespace vf {

class LSHIndex {
public:
    LSHIndex(std::size_t dimension,
             std::size_t tables = 8,
             std::size_t bits = 12,
             std::uint32_t seed = 31);

    void build(const VectorStorage& storage);
    std::size_t memory_bytes() const noexcept;
    void save(const std::filesystem::path& path) const;
    void load(const std::filesystem::path& path);

    std::vector<SearchResult> search(const VectorStorage& storage,
                                     const std::vector<float>& query,
                                     std::size_t k,
                                     Metric metric = Metric::Cosine) const;

private:
    std::size_t dimension_;
    std::size_t tables_;
    std::size_t bits_;
    std::uint64_t built_version_{0};
    bool built_{false};
    std::vector<std::vector<std::vector<float>>> planes_;
    std::vector<std::unordered_map<std::uint64_t, std::vector<VectorId>>> buckets_;

    std::uint64_t hash(const std::vector<float>& values,
                       const std::vector<std::vector<float>>& planes) const;
};

} // namespace vf
