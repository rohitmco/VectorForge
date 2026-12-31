#pragma once

#include "exact_search.hpp"

#include <filesystem>
#include <random>
#include <unordered_map>

namespace vf {

// Hierarchical Navigable Small World (HNSW) approximate nearest-neighbour index.
// Each node is assigned a random maximum level and stores links at every level
// from zero up to that level.
class HNSWIndex {
public:
    HNSWIndex(std::size_t dimension,
              std::size_t M = 12,
              std::size_t ef_construction = 100,
              std::uint32_t seed = 17);

    void build(const VectorStorage& storage,
               Metric metric = Metric::Cosine);
    std::vector<SearchResult> search(const VectorStorage& storage,
                                     const std::vector<float>& query,
                                     std::size_t k,
                                     std::size_t ef_search = 64,
                                     Metric metric = Metric::Cosine) const;

    std::size_t size() const noexcept { return nodes_.size(); }
    std::size_t max_level() const noexcept { return max_level_; }
    std::size_t M() const noexcept { return M_; }
    std::size_t memory_bytes() const noexcept;
    void save(const std::filesystem::path& path) const;
    void load(const std::filesystem::path& path);

private:
    struct Node {
        VectorId id{};
        std::vector<float> values;
        int level{};
        std::vector<std::vector<std::size_t>> links;
    };

    using Candidate = std::pair<float, std::size_t>;

    std::vector<Candidate> search_layer(
        const VectorStorage& storage,
        const std::vector<float>& query,
        const std::vector<std::size_t>& entries,
        std::size_t ef,
        int level,
        Metric metric,
        std::size_t visit_multiplier = 8) const;

    void prune_neighbours(const VectorStorage& storage,
                          std::size_t node_index,
                          int level,
                          Metric metric);

    std::size_t dimension_;
    std::size_t M_;
    std::size_t ef_construction_;
    std::uint32_t seed_;
    Metric metric_;
    int max_level_;
    std::size_t entry_point_;
    bool built_;
    std::uint64_t built_version_{0};
    std::vector<Node> nodes_;
};

} // namespace vf
