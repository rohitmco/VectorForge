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
| macOS and Ubuntu CI | Passed for final audit PR: Ubuntu and macOS configure, build and CTest jobs succeeded | GitHub Actions run 53109822794 |
| Python feature-hashed retrieval example | Implemented | `application/semantic_search.py` |
| Benchmark executable and runner | Implemented | `benchmarks/benchmark.cpp`, `benchmarks/run_benchmarks.py` |
| Original benchmark evidence | Verified | `benchmarks/results.csv`, 12 raw repetitions for 1k/10k × 128D/256D |
| Scaling benchmark evidence | Verified | `benchmarks/scaling/results.csv`, nine raw repetitions for 1k/10k/100k × 128D, plus scaling plots |
| 10k HNSW efSearch sweep | Verified | `benchmarks/sweeps/hnsw_ef_10k.csv` and recall/latency plot |
| 10k HNSW, IVF and LSH parameter sweeps | Verified (10k only; 100k skipped) | `benchmarks/sweeps/*_sweep_10000.csv`, `benchmarks/sweeps/sweep_recall_vs_*_10k.png` |
| Benchmark plots | Verified | `benchmarks/latency_comparison*.png`, `benchmarks/recall*.png` |
| Project report | Implementation, benchmark limitations and AI assistance disclosure documented; student should verify factual accuracy before submission | `docs/PROJECT_REPORT.md` |
| Demo recording | Outstanding manual task | Follow `docs/DEMO_SCRIPT.md` |

## Before submission

1. Keep the two benchmark series distinct in any presentation: the original
   1k/10k × 128D/256D series and the scaling 1k/10k/100k × 128D series use
   separate runs and aggregates. The earlier standalone 100k CSV is not part
   of the scaling aggregate.
2. Review the implementation and be prepared to explain IVF, HNSW, LSH,
   persistence, benchmark methodology, the HNSW efSearch sweep, and measured
   recall/latency/build-time/memory trade-offs.
3. Record the actual project demonstration video and submit it through the
   required course/assignment channel. The repository does not claim a video
   exists.
