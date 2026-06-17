#!/usr/bin/env python3
"""
search.py - Semantic search over the QA knowledge base using ChromaDB.

Loads a pre-built ChromaDB collection, embeds the user query, and
returns the top-k most relevant QA pairs as JSON to stdout.
"""

# ---- Environment sanitization (must run BEFORE importing httpx/hf_hub) ----
import os
for _k in ("CONSUL_HTTP_HOST", "CONSUL_HTTP_ADDR"):
    os.environ.pop(_k, None)


def _sanitize_no_proxy(val: str) -> str:
    """Drop IPv6 entries which break httpx URL parsing."""
    parts = [p.strip() for p in val.split(",") if p.strip()]
    return ",".join(p for p in parts if "::" not in p and not p.startswith("["))


for _k in ("NO_PROXY", "no_proxy"):
    if _k in os.environ:
        os.environ[_k] = _sanitize_no_proxy(os.environ[_k])
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# ---------------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


COLLECTION_NAME = "qa_knowledge_base"
DEFAULT_MODEL = "all-MiniLM-L6-v2"
LOCAL_MODEL_DIR = Path(__file__).resolve().parent.parent / "data" / "embedding_model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search the QA knowledge base using semantic vector search."
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="The search query string (required).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top results to return. (default: 5)",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "chroma_db",
        help="Directory for the persistent ChromaDB database. "
             "(default: ../data/chroma_db)",
    )
    return parser.parse_args()


def load_collection(db_dir: Path) -> tuple[chromadb.Collection, str]:
    """Load the ChromaDB collection and return it along with the model name."""
    if not db_dir.exists():
        raise FileNotFoundError(
            f"ChromaDB directory not found: {db_dir}. "
            "Run build_index.py first to create the index."
        )

    client = chromadb.PersistentClient(path=str(db_dir))

    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME not in existing:
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' not found in {db_dir}. "
            "Run build_index.py first to create the index."
        )

    collection = client.get_collection(name=COLLECTION_NAME)
    model_name = collection.metadata.get("model", DEFAULT_MODEL) if collection.metadata else DEFAULT_MODEL

    return collection, model_name


def search(
    query: str,
    top_k: int,
    db_dir: Path,
) -> list[dict]:
    """Perform semantic search and return formatted results."""
    collection, model_name = load_collection(db_dir)

    # Load the same model used during indexing
    # Load the same model used during indexing — prefer local cache.
    print(f"[INFO] Loading model: {model_name}", file=sys.stderr)
    if LOCAL_MODEL_DIR.exists() and (LOCAL_MODEL_DIR / "config.json").exists():
        print(f"[INFO] Using local model cache: {LOCAL_MODEL_DIR}", file=sys.stderr)
        model = SentenceTransformer(str(LOCAL_MODEL_DIR))
    else:
        # First run: download from HF Hub and persist locally for next time.
        print("[INFO] Local cache not found, downloading from HF Hub ...", file=sys.stderr)
        model = SentenceTransformer(model_name)
        try:
            LOCAL_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
            model.save(str(LOCAL_MODEL_DIR))
            print(f"[INFO] Saved model to {LOCAL_MODEL_DIR}", file=sys.stderr)
        except Exception as _e:
            print(f"[WARN] Could not persist model cache: {_e}", file=sys.stderr)

    # Embed the query with the same prefix used during indexing
    query_text = f"Question: {query}"
    print(f"[INFO] Searching for: {query}", file=sys.stderr)
    query_embedding = model.encode([query_text]).tolist()

    # Query ChromaDB
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    # Format results
    output: list[dict] = []
    ids = results["ids"][0]
    metadatas = results["metadatas"][0]
    documents = results["documents"][0]
    distances = results["distances"][0]

    for qa_id, meta, doc, distance in zip(ids, metadatas, documents, distances):
        meta = meta or {}
        # answer is stored as the document; question/category live in metadata
        output.append(
            {
                "id": qa_id,
                "question": meta.get("question", ""),
                "answer": meta.get("answer") or doc or "",
                "category": meta.get("category", ""),
                "tags": meta.get("tags", ""),
                "deeplink": meta.get("deeplink", ""),
                "score": round(1.0 - distance, 4),  # Convert cosine distance to similarity
            }
        )

    return output


def main() -> None:
    args = parse_args()

    try:
        results = search(
            query=args.query,
            top_k=args.top_k,
            db_dir=args.db_dir,
        )

        # Output results as JSON to stdout
        json_output = json.dumps(results, indent=2, ensure_ascii=False)
        print(json_output)

        # Log summary to stderr
        print(
            f"[INFO] Returned {len(results)} result(s) for query: {args.query}",
            file=sys.stderr,
        )

    except FileNotFoundError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Search failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
