# VectorForge assignment checklist

This checklist distinguishes implemented features from benchmark evidence and
manual submission tasks. Statuses below refer to files currently committed in
the repository; do not treat uncommitted local output as submission evidence.

| Requirement | Status | Evidence / location |
|---|---|---|
| Vector storage and bulk insertion | Implemented | `include/vectorforge/storage.hpp`, `src/storage.cpp` |
| Cosine, Euclidean and dot-product metrics | Implemented | `src/metrics.cpp` |
| Exact Top-K baseline | Implemented | `src/exact_search.cpp` |
| IVF / K-means ANN | Implemented | `src/ivf_index.cpp` |
| Multilayer HNSW ANN | Implemented | `src/hnsw_index.cpp` |
| Random-hyperplane LSH ANN | Implemented | `src/lsh_index.cpp` |
| Binary persistence | Implemented | `src/persistence.cpp` and index save/load methods |
| CLI import, info, exact and ANN queries | Implemented | `src/cli.cpp` |
| Automated correctness tests | Implemented | `tests/test_core.cpp`; CI workflow |
| macOS and Ubuntu CI | Verified on latest reported run | GitHub Actions CI |
| Python feature-hashed retrieval example | Implemented | `application/semantic_search.py` |
| Benchmark executable and runner | Implemented | `benchmarks/benchmark.cpp`, `benchmarks/run_benchmarks.py` |
| Committed benchmark evidence | Partial | `results/benchmark-mac-1000x128.csv` |
| 10k/100k and 256D benchmark evidence | Not established by currently verified committed files | Run and commit raw/aggregated CSVs before claiming completion |
| Benchmark plots | Not established by currently verified committed files | Generate from committed CSV evidence |
| Project report | Updated draft | `docs/PROJECT_REPORT.md` |
| Demo recording | Outstanding manual task | Follow `docs/DEMO_SCRIPT.md` |

## Before submission

1. Run the benchmark protocol and commit raw CSVs, the aggregated CSV, and plots
   for every dataset/dimension claimed in the report.
2. Verify report tables against those exact CSV files.
3. Review the implementation and be prepared to explain IVF, HNSW, LSH,
   persistence, and the measured trade-offs.
4. Record the actual project demonstration video and submit it through the
   required course/assignment channel. The repository does not claim a video
   exists.
