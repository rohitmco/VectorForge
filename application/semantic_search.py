#!/usr/bin/env python3
"""A small document-search example using feature-hashed text vectors."""

import argparse
import hashlib
import math
import re
from pathlib import Path


def make_vector(text, dimension=256):
    """Convert words into a simple fixed-size vector.

    This is feature hashing, not a learned language-model embedding.
    """
    vector = [0.0] * dimension
    words = re.findall(r"[a-z0-9]+", text.lower())

    for word in words:
        value = int(hashlib.blake2b(word.encode(), digest_size=8).hexdigest(), 16)
        position = value % dimension
        sign = 1.0 if (value >> 8) & 1 else -1.0
        vector[position] += sign

    length = math.sqrt(sum(value * value for value in vector))
    if length == 0:
        return vector

    return [value / length for value in vector]


def cosine_similarity(first, second):
    return sum(a * b for a, b in zip(first, second))


def load_documents(folder):
    documents = []
    folder = Path(folder)

    if folder.exists():
        for path in sorted(folder.glob("*.txt")):
            documents.append((path.name, path.read_text(errors="ignore")))

    return documents


def main():
    parser = argparse.ArgumentParser(description="Search the sample text collection")
    parser.add_argument("query", help="words to search for")
    parser.add_argument("--docs", default="application/documents")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    documents = load_documents(args.docs)
    if not documents:
        print("No .txt documents found in", args.docs)
        return

    query_vector = make_vector(args.query)
    results = []

    for name, content in documents:
        document_vector = make_vector(content)
        similarity = cosine_similarity(query_vector, document_vector)
        results.append((similarity, name, content))

    results.sort(key=lambda item: item[0], reverse=True)

    for similarity, name, content in results[:args.top_k]:
        print(f"[{similarity:.3f}] {name}")
        print(content[:500].strip())
        print()


if __name__ == "__main__":
    main()
