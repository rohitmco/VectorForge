#pragma once

#include "vector.hpp"

#include <optional>
#include <shared_mutex>
#include <unordered_map>

namespace vf {

struct StorageSnapshot {
    std::vector<VectorRecord> records;
    std::uint64_t version{};
};

class VectorStorage {
public:
    explicit VectorStorage(std::size_t dimension);

    VectorStorage(const VectorStorage&) = delete;
    VectorStorage& operator=(const VectorStorage&) = delete;
    VectorStorage(VectorStorage&& other) noexcept;
    VectorStorage& operator=(VectorStorage&& other) noexcept;

    void insert(VectorId id, std::vector<float> values);
    void bulk_insert(std::vector<VectorRecord> records);
    bool erase(VectorId id);

    // Return a copy so the caller cannot hold a reference after the lock is released.
    std::optional<VectorRecord> get(VectorId id) const;
    std::vector<VectorRecord> snapshot() const;
    StorageSnapshot snapshot_with_version() const;

    std::size_t size() const;
    std::size_t dimension() const noexcept { return dimension_; }
    std::uint64_t version() const;
    void set_version(std::uint64_t version);

private:
    std::size_t dimension_;
    mutable std::shared_mutex mutex_;
    std::unordered_map<VectorId, VectorRecord> records_;
    std::uint64_t version_{0};
};

} // namespace vf
