#!/usr/bin/env python3
"""A small document-search example using feature-hashed text vectors."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import urllib.request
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


def ask_llm(question, contexts, api_key, model="gpt-4o-mini"):
    """Send retrieved document context and question to an OpenAI-compatible API."""
    prompt = "Answer the question using only the context below.\n\n"
    for name, content in contexts:
        prompt += f"[{name}]\n{content[:800].strip()}\n\n"
    prompt += f"Question: {question}"

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def main():
    parser = argparse.ArgumentParser(description="Search the sample text collection using VectorForge")
    parser.add_argument("query", help="words to search for")
    parser.add_argument("--docs", default="application/documents")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--cli", default="./build/vf_cli", help="path to vf_cli binary")
    parser.add_argument("--rag", action="store_true", help="send retrieved context to an LLM API")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    documents = load_documents(args.docs)
    if not documents:
        print("No .txt documents found in", args.docs)
        return

    cli = Path(args.cli)
    if not cli.exists():
        raise SystemExit(f"vf_cli not found at {cli}; build the C++ project first.")

    query_vector = make_vector(args.query)
    query_str = ",".join(f"{v:.6f}" for v in query_vector)

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "docs.csv"
        vf_path = Path(tmpdir) / "docs.vf"
        hnsw_path = Path(tmpdir) / "docs.hnsw"

        with csv_path.open("w", encoding="utf-8") as f:
            for idx, (_, content) in enumerate(documents, start=1):
                vec = make_vector(content)
                f.write(f"{idx}," + ",".join(f"{v:.6f}" for v in vec) + "\n")

        subprocess.run([str(cli), "import", str(csv_path), str(vf_path), "256"],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run([str(cli), "hnsw-build", str(vf_path), str(hnsw_path), "cosine"],
                       check=True, stdout=subprocess.DEVNULL)
        res = subprocess.run(
            [str(cli), "hnsw-query", str(vf_path), str(hnsw_path),
             "cosine", str(args.top_k), "32", query_str],
            check=True, capture_output=True, text=True,
        )

    retrieved = []
    for line in res.stdout.strip().splitlines():
        if not line:
            continue
        doc_id_str, score_str = line.split(",", 1)
        name, content = documents[int(doc_id_str) - 1]
        similarity = float(score_str)
        retrieved.append((name, content))
        print(f"[{similarity:.3f}] {name}")
        print(content[:500].strip())
        print()

    if args.rag:
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        if not api_key:
            print("RAG skipped: set OPENAI_API_KEY or LLM_API_KEY in your environment.")
        else:
            print("=== RAG Answer ===")
            print(ask_llm(args.query, retrieved, api_key))


if __name__ == "__main__":
    main()
