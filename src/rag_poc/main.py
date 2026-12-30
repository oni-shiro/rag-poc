import argparse
from pathlib import Path

from rag_poc.ingestion.service import IngestionService
from rag_poc.retrieval.service import RetrievalService


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")

    ingest_parser = commands.add_parser("ingest", help="Ingest a text file")
    ingest_parser.add_argument("path", nargs="?", type=Path)

    retrieve_parser = commands.add_parser(
        "retrieve",
        help="Find relevant ingested chunks",
    )
    retrieve_parser.add_argument("query", nargs="?")
    retrieve_parser.add_argument("--limit", type=int, default=5)

    args = parser.parse_args()
    if args.command == "retrieve":
        if args.limit <= 0:
            parser.error("--limit must be greater than zero")
        query = args.query if args.query is not None else input("Query: ")
        if not query.strip():
            parser.error("query must not be empty")
        _retrieve(query, args.limit)
        return

    default_path = Path(__file__).parent.parent.parent / "documents" / "intro.txt"
    path = args.path if args.command == "ingest" and args.path else default_path
    print(path)

    result = IngestionService().ingest(path)
    print(f"Total chunks: {result.chunk_count}")
    print(f"Total embeddings: {result.embedding_count}")
    print(
        "Vector dimensions: "
        f"{result.vector_dimensions[0] if result.vector_dimensions else 0}"
    )

    for index, dimensions in enumerate(result.vector_dimensions):
        print(f"Chunk {index}: vector dimensions = {dimensions}")


def _retrieve(query: str, limit: int) -> None:
    results = RetrievalService().retrieve(query, limit)
    if not results:
        print("No matching chunks found.")
        return

    for rank, result in enumerate(results, start=1):
        payload = result.payload or {}
        print(f"[{rank}] Score: {result.score:.4f}")
        print(f"Source: {payload.get('source', 'unknown')}")
        print(f"Chunk: {payload.get('chunk_index', 'unknown')}")
        print(payload.get("text", ""))


if __name__ == "__main__":
    main()
