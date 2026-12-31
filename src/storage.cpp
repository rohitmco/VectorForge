#include "vectorforge/storage.hpp"

#include <algorithm>

#include <mutex>
#include <unordered_set>

namespace vf {

VectorStorage::VectorStorage(std::size_t dimension) : dimension_(dimension) {
    if (dimension == 0) {
        throw std::invalid_argument("dimension must be positive");
    }
}

VectorStorage::VectorStorage(VectorStorage&& other) noexcept
    : dimension_(other.dimension_) {
    std::unique_lock lock(other.mutex_);
    records_ = std::move(other.records_);
}

VectorStorage& VectorStorage::operator=(VectorStorage&& other) noexcept {
    if (this != &other) {
        std::scoped_lock lock(mutex_, other.mutex_);
        dimension_ = other.dimension_;
        records_ = std::move(other.records_);
    }
    return *this;
}

void VectorStorage::insert(VectorId id, std::vector<float> values) {
    validate_vector(values, dimension_);

    std::unique_lock lock(mutex_);
    const auto result = records_.emplace(id, VectorRecord{id, std::move(values)});
    if (!result.second) {
        throw std::invalid_argument("duplicate vector id");
    }
    ++version_;
}

void VectorStorage::bulk_insert(std::vector<VectorRecord> batch) {
    // Validate the complete batch first, so a bad row does not cause a partial insert.
    std::unordered_set<VectorId> ids_in_batch;
    ids_in_batch.reserve(batch.size());

    for (const auto& record : batch) {
        validate_vector(record.values, dimension_);
        if (!ids_in_batch.insert(record.id).second) {
            throw std::invalid_argument("duplicate id in batch");
        }
    }

    std::unique_lock lock(mutex_);
    for (const auto& record : batch) {
        if (records_.contains(record.id)) {
            throw std::invalid_argument("duplicate vector id");
        }
    }

    records_.reserve(records_.size() + batch.size());
    for (auto& record : batch) {
        records_.emplace(record.id, std::move(record));
    }
    if (!batch.empty()) {
        ++version_;
    }
}

bool VectorStorage::erase(VectorId id) {
    std::unique_lock lock(mutex_);
    const bool removed = records_.erase(id) > 0;
    if (removed) {
        ++version_;
    }
    return removed;
}

std::optional<VectorRecord> VectorStorage::get(VectorId id) const {
    std::shared_lock lock(mutex_);
    const auto found = records_.find(id);
    if (found == records_.end()) {
        return std::nullopt;
    }
    return found->second;
}

std::vector<VectorRecord> VectorStorage::snapshot() const {
    std::shared_lock lock(mutex_);
    std::vector<VectorRecord> result;
    result.reserve(records_.size());

    for (const auto& [id, record] : records_) {
        (void)id;
        result.push_back(record);
    }
    // Sort by ID so snapshot() order is deterministic across standard libraries.
    std::sort(result.begin(), result.end(),
              [](const VectorRecord& a, const VectorRecord& b) { return a.id < b.id; });
    return result;
}

std::size_t VectorStorage::size() const {
    std::shared_lock lock(mutex_);
    return records_.size();
}

std::uint64_t VectorStorage::version() const {
    std::shared_lock lock(mutex_);
    return version_;
}

void VectorStorage::set_version(std::uint64_t version) {
    std::unique_lock lock(mutex_);
    version_ = version;
}

} // namespace vf
