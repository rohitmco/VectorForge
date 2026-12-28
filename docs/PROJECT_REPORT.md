# VectorForge — Project Report

**Student:** [Add your name]  
**Roll number:** [Add your roll number]  
**Department / chapter:** [Add details]  
**Project:** VectorForge — a vector search engine from scratch

## Abstract

VectorForge is an educational vector search engine implemented in C++20. It stores fixed-dimensional vectors and supports exact nearest-neighbour search and three approximate search methods: IVF, multilayer HNSW and random-hyperplane LSH. The project also includes binary persistence, a command-line interface, a Python benchmark runner and a small text-document retrieval example. The algorithms are implemented in the project without using an external vector indexing library.

## Problem statement

Given a collection of vectors and a query vector, the goal is to return the K most similar vectors. Exact search compares the query with every stored vector and provides the correct answer, but the query cost grows with the collection size. Approximate nearest-neighbour algorithms examine a smaller candidate set to reduce query latency, at the cost of possibly missing some true neighbours. VectorForge implements and compares these approaches.

## Objectives

1. Implement fixed-dimensional vector storage and bulk insertion.
2. Implement cosine similarity, Euclidean distance and dot product.
3. Implement exact Top-K search as the ground-truth baseline.
4. Implement IVF, multilayer HNSW and LSH without external ANN libraries.
5. Save and load vector collections and ANN index structures.
6. Measure build time, query latency, recall and index memory estimates.
7. Demonstrate a practical document retrieval use case.

## Implementation overview

The core library is written in C++20. `VectorStorage` owns vector records and provides validated insertion, lookup, deletion and snapshots. The exact search function evaluates every vector. IVF uses K-means clusters and inverted lists. HNSW builds a multilayer graph and performs greedy descent followed by a wider layer-zero search. LSH uses random hyperplanes to form signatures and gathers candidates from matching buckets.

Binary persistence is implemented for storage and each ANN index. The CLI can import a CSV collection, run exact queries, build indexes, save them and query the saved index files. The Python document example uses feature hashing to turn text into fixed-size vectors and ranks the sample documents by cosine similarity.

## Experimental setup

The checked-in benchmark results were produced in the development container. This environment is not the student's laptop and should be replaced with the actual machine details if the report is submitted with newly measured results.

| Item | Checked-in experiment |
|---|---|
| Operating system | Linux x86-64 container |
| CPU allocation | AMD EPYC virtual CPU, 3 visible vCPUs |
| Reported RAM | Approximately 5.8 GiB in container |
| Compiler | GCC 14.2.0 |
| Build system | CMake 3.31.6 |
| Build type | Release |
| Dimensions | 128 (1k, 10k, 100k); 256 (1k, 10k) |
| Queries | 5 for all checked-in runs |
| Metric | Cosine similarity |
| K | 10 |

## Results

The following table is taken from `benchmarks/results.csv`. Times are milliseconds. Recall is measured against exact Top-10 results. These are one-run sample measurements, not averaged across repeated trials.

| Vectors | Dim. | Exact avg | IVF avg | HNSW avg | LSH avg | IVF recall | HNSW recall | LSH recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 128 | 0.405 | 0.220 | 1.113 | 0.091 | 0.56 | 1.00 | 0.10 |
| 10,000 | 128 | 2.726 | 1.887 | 7.989 | 0.621 | 0.58 | 0.84 | 0.22 |
| 100,000 | 128 | 29.200 | 18.331 | 17.494 | 7.113 | 0.44 | 0.54 | 0.34 |
| 1,000 | 256 | 0.492 | 0.312 | 0.908 | 0.071 | 0.74 | 1.00 | 0.14 |
| 10,000 | 256 | 5.754 | 2.331 | 9.586 | 0.712 | 0.38 | 0.94 | 0.12 |

The measurements show the expected trade-off. At 100,000 vectors, all three ANN methods had lower average query latency than exact search in this run, but their recall values were below 1.0. At 10,000 vectors, IVF and LSH were faster than exact search, while HNSW's larger search breadth made it slower. At 1,000 vectors, exact search is already cheap and the overhead of an ANN index can outweigh its benefit. The results also show that the same HNSW parameters do not guarantee the same recall at every dataset size.

Index build time and memory also matter. HNSW took approximately 22.6 seconds to build for the 100,000-vector, 128-dimensional sample and its estimated index buffers used about 89 MB. The raw vector values alone used about 51 MB. The memory values are implementation estimates, not process RSS.

Plots are saved as `benchmarks/latency_comparison.png`, `benchmarks/recall.png` and the corresponding 256-dimensional plots. Raw and aggregated measurements are available in the CSV files.

## Practical application

The `application/semantic_search.py` program searches a small folder of text documents. It uses deterministic feature hashing to convert words into 256-dimensional vectors and cosine similarity to rank documents. This shows how the vector search idea can be applied to a document collection. It is not a pretrained language-model embedding system, and the report does not claim otherwise.

## Limitations and future improvements

- IVF currently uses random initial centroids and fixed-iteration K-means. K-means++ and multiple restarts could improve cluster quality.
- HNSW uses a bounded visit budget to prevent excessive construction and query work. This can reduce recall, so M, efConstruction and efSearch should be tuned for the target dataset.
- LSH candidate counts depend on the hash bucket distribution.
- Binary files use native machine representation and do not include collection checksums.
- The document retrieval example uses feature hashing instead of a learned embedding model.
- Benchmark memory values estimate index-owned buffers rather than total process memory.

## Conclusion

VectorForge demonstrates three different ANN approaches and compares them with exact nearest-neighbour search. The experiments show that approximate methods can reduce query latency on larger collections, but the benefit depends on recall, index build time and memory consumption. No single method is best for every dataset or parameter setting. The project makes these trade-offs measurable and keeps the implementation readable enough to study and explain.

## Personal learning reflection

[Write this section in your own words. Mention which parts you personally understood or changed, what debugging issue took the most time, and what you learned about the speed/recall trade-off. Do not claim personal work you did not do.]
