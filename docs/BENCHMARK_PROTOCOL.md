# Benchmark protocol

## Dataset and reproducibility

The native benchmark generates Gaussian random float vectors and query vectors using a fixed seed. This makes a run repeatable for a given compiler/build configuration. The default assignment-scale experiment uses 128 dimensions and 1,000, 10,000 and 100,000 vectors. Additional 256-dimensional runs are included for the smaller two sizes.

## Measurements

For each dataset the benchmark records:

- vector collection insertion time;
- IVF, HNSW and LSH index build time;
- average and p95 query latency for exact and approximate search;
- Recall@10 for each approximate method against exact cosine Top-10;
- raw vector bytes and estimated bytes owned by each ANN index.

Recall@10 is the number of approximate Top-10 IDs that also appear in the exact Top-10 divided by 10. If fewer than ten candidates are returned, the missing candidates count as misses.

## Run commands

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
python3 -m pip install -r requirements.txt

python3 benchmarks/run_benchmarks.py \
    --binary ./build/vf_benchmark \
    --sizes 1000,10000,100000 \
    --dimensions 128 \
    --queries 20 \
    --repeats 3
```

To include a second dimension for the smaller datasets:

```bash
python3 benchmarks/run_benchmarks.py \
    --binary ./build/vf_benchmark \
    --sizes 1000,10000 \
    --dimensions 128,256 \
    --queries 20
```

The runner writes a raw CSV for every repetition, an aggregated `results.csv`, a latency plot and a recall plot for each requested dimension.

## Parameters in the checked-in experiment

- IVF: 16 clusters (or fewer than the dataset size), 3 K-means iterations and 4 probes.
- HNSW: M = 12, efConstruction = 100, efSearch = 64 (configurable via 5th CLI argument; the older checked-in CSVs used efSearch = 2048). A construction visit budget is used to bound build work.
- LSH: 16 tables and 8 bits per table.
- K = 10 for recall.

These are fixed experimental settings, not claimed to be universally optimal. HNSW recall can vary substantially with dataset size and query distribution.

## Interpreting memory

The `*_index_bytes` fields are estimates based on dynamic buffers owned by each index. They are not process resident-set-size measurements. They omit allocator overhead, hash-table bucket arrays and other runtime memory. `raw_vector_bytes` is only `N * D * sizeof(float)`.

## Reporting machine details

The checked-in sample CSVs were generated in a Linux x86-64 container with a virtualized AMD EPYC CPU allocation (3 visible vCPUs), GCC 14.2.0, CMake 3.31.6 and Release build. The container reported approximately 5.8 GiB RAM. These are container measurements, not the user's laptop specifications. Rerun the experiment on the actual presentation machine and replace the environment details if those results are used in a final report.
