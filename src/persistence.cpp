#include "vectorforge/persistence.hpp"

#include <fstream>
#include <limits>

namespace vf {
namespace {

constexpr std::uint64_t FILE_MAGIC = 0x56464f5247453031ULL;

} // namespace

void save_storage(const VectorStorage& storage,
                  const std::filesystem::path& path) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("cannot open output file");
    }

    const std::uint64_t magic = FILE_MAGIC;
    const std::uint64_t dimension = storage.dimension();
    const auto snapshot = storage.snapshot_with_version();
    const auto& records = snapshot.records;
    const std::uint64_t count = records.size();
    const std::uint64_t version = snapshot.version;

    output.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    output.write(reinterpret_cast<const char*>(&dimension), sizeof(dimension));
    output.write(reinterpret_cast<const char*>(&count), sizeof(count));
    output.write(reinterpret_cast<const char*>(&version), sizeof(version));

    for (const auto& record : records) {
        output.write(reinterpret_cast<const char*>(&record.id), sizeof(record.id));
        output.write(reinterpret_cast<const char*>(record.values.data()),
                     static_cast<std::streamsize>(dimension * sizeof(float)));
    }

    if (!output) {
        throw std::runtime_error("failed writing storage");
    }
}

VectorStorage load_storage(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open index file");
    }

    std::uint64_t magic = 0;
    std::uint64_t dimension = 0;
    std::uint64_t count = 0;
    std::uint64_t version = 0;

    input.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    input.read(reinterpret_cast<char*>(&dimension), sizeof(dimension));
    input.read(reinterpret_cast<char*>(&count), sizeof(count));
    input.read(reinterpret_cast<char*>(&version), sizeof(version));

    // Basic limits prevent corrupted headers from requesting unreasonable memory.
    if (!input || magic != FILE_MAGIC || dimension == 0 || dimension > 100000 ||
        count > 100000000 || dimension * count > 1000000000ULL) {
        throw std::runtime_error("invalid VectorForge file");
    }

    VectorStorage storage(static_cast<std::size_t>(dimension));
    for (std::uint64_t i = 0; i < count; ++i) {
        VectorId id = 0;
        std::vector<float> values(static_cast<std::size_t>(dimension));

        input.read(reinterpret_cast<char*>(&id), sizeof(id));
        input.read(reinterpret_cast<char*>(values.data()),
                   static_cast<std::streamsize>(dimension * sizeof(float)));
        if (!input) {
            throw std::runtime_error("truncated VectorForge file");
        }

        storage.insert(id, std::move(values));
    }

    storage.set_version(version);
    return storage;
}

} // namespace vf
