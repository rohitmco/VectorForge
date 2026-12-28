#!/usr/bin/env python3
"""Create a CSV file containing random vectors for the CLI or experiments."""

import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Generate a vector dataset")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="benchmarks/data/vectors.csv")
    args = parser.parse_args()

    if args.count < 1 or args.dimension < 1:
        parser.error("count and dimension must be positive")

    # The seed makes it possible to generate the same data again.
    random = np.random.default_rng(args.seed)
    vectors = random.normal(
        size=(args.count, args.dimension)
    ).astype(np.float32)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as file:
        writer = csv.writer(file)
        for vector_id, values in enumerate(vectors):
            writer.writerow([vector_id, *values.tolist()])

    print(f"Created {args.count} vectors with dimension {args.dimension}:")
    print(output_path)


if __name__ == "__main__":
    main()
