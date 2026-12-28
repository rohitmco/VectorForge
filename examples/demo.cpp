#include "vectorforge/vectorforge.hpp"

#include <iostream>

int main() {
    vf::VectorStorage database(3);
    database.bulk_insert({
        {10, {1.0f, 0.0f, 0.0f}},
        {11, {0.9f, 0.1f, 0.0f}},
        {12, {0.0f, 1.0f, 0.0f}},
        {13, {0.0f, 0.0f, 1.0f}},
        {14, {-1.0f, 0.0f, 0.0f}},
    });

    const std::vector<float> query = {1.0f, 0.0f, 0.0f};
    const auto exact = vf::brute_force_search(
        database, query, 3, vf::Metric::Cosine);

    vf::IVFIndex ivf(3, 2, 15);
    ivf.build(database);
    const auto approximate = ivf.search(
        database, query, 3, 2, vf::Metric::Cosine);

    std::cout << "Exact top-3:\n";
    for (const auto& result : exact) {
        std::cout << result.id << " score=" << result.score << '\n';
    }

    std::cout << "\nIVF top-3:\n";
    for (const auto& result : approximate) {
        std::cout << result.id << " score=" << result.score << '\n';
    }

    vf::save_storage(database, "vectorforge.vf");
    const auto restored = vf::load_storage("vectorforge.vf");
    std::cout << "\nRestored vectors: " << restored.size() << '\n';

    return 0;
}
