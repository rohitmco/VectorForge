# VectorForge — Demo Video Script & Recording Guide

This guide provides a concise 2–3 minute walkthrough for recording the VectorForge assignment demo video.

## Preparation before recording

1. Build the project in Release mode and verify tests pass:
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j
   ctest --test-dir build --output-on-failure
   ```
2. Open a clean terminal in the `VectorForge` root directory.

## Demo script (~2.5 minutes)

### 1. Project overview & test suite (30s)
- Briefly introduce VectorForge: a C++20 vector search engine implementing exact search, IVF (K-means), multilayer HNSW, and random-hyperplane LSH without external ANN libraries.
- Run the test suite:
  ```bash
  ctest --test-dir build --output-on-failure
  ```

### 2. C++ library demo (30s)
- Run the small C++ example showing exact search, IVF, and binary persistence:
  ```bash
  ./build/vectorforge_demo
  ```

### 3. CLI workflow: import, build, and query (45s)
- Show importing a CSV, inspecting the collection, and querying with HNSW:
  ```bash
  ./build/vf_cli import examples/sample.csv /tmp/demo.vf 3
  ./build/vf_cli info /tmp/demo.vf
  ./build/vf_cli hnsw-build /tmp/demo.vf /tmp/demo.hnsw cosine
  ./build/vf_cli hnsw-query /tmp/demo.vf /tmp/demo.hnsw cosine 2 16 "1.0,0.0,0.0"
  ```

### 4. Practical document retrieval application (30s)
- Run the feature-hashed document search example:
  ```bash
  python3 application/semantic_search.py "graph nearest neighbour search" --top-k 3
  ```
- Note that it uses deterministic feature hashing into 256-D vectors with cosine similarity (not a trained neural embedding model).

### 5. Benchmark & trade-offs (30s)
- Run a quick benchmark (1,000 vectors, 128 dimensions, `efSearch=64`):
  ```bash
  ./build/vf_benchmark 1000 128 /tmp/demo_bench.csv 20 64
  cat /tmp/demo_bench.csv
  ```
- Point out the latency vs. Recall@10 trade-off between exact search, IVF, HNSW, and LSH.
