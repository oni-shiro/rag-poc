from dataclasses import dataclass
from pathlib import Path

from rag_poc.ingestion.chunker import Chunker
from rag_poc.ingestion.embedder import Embedder
from rag_poc.ingestion.parser import Parser
from rag_poc.ingestion.vectore_store import VectorStore


@dataclass(frozen=True)
class IngestionResult:
    chunk_count: int
    embedding_count: int
    vector_dimensions: tuple[int, ...]


class IngestionService:
    def __init__(self) -> None:
        self.parser = Parser()
        self.chunker = Chunker(chunk_size=100, chunk_overlap=10)
        self.embedder = Embedder()

    def ingest(self, path: str | Path) -> IngestionResult:
        documents = self.parser.load_text(path)
        chunks = self.chunker.chunk(documents)
        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.embedder.embed_documents(texts)

        vector_store = VectorStore()
        vector_store.upload_chunks(chunks=chunks, embeddings=embeddings)

        return IngestionResult(
            chunk_count=len(chunks),
            embedding_count=len(embeddings),
            vector_dimensions=tuple(len(vector) for vector in embeddings),
        )
