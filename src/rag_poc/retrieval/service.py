from qdrant_client.http.models import ScoredPoint

from rag_poc.ingestion.embedder import Embedder
from rag_poc.ingestion.vectore_store import VectorStore


class RetrievalService:
    def __init__(self) -> None:
        self.embedder = Embedder()

    def retrieve(self, query: str, limit: int = 5) -> list[ScoredPoint]:
        if not query.strip():
            raise ValueError("Query must not be empty")
        if limit <= 0:
            raise ValueError("Limit must be greater than zero")

        query_vector = self.embedder.embed_query(query.strip())
        vector_store = VectorStore()
        try:
            return vector_store.search(query_vector, limit)
        finally:
            vector_store.close()
