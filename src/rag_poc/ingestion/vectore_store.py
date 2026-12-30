from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models


class VectorStore:
    def __init__(
        self,
        collection_name: str = "documents",
        url: str = "http://localhost:6333",
    ):
        self.collection_name = collection_name
        self.client = QdrantClient(url=url)

    def create_collection(self, vector_size: int) -> None:
        if self.client.collection_exists(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    def upload_chunks(
        self,
        chunks: list,
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match")

        if not chunks:
            return

        self.create_collection(vector_size=len(embeddings[0]))

        points = []

        for index, (chunk, embedding) in enumerate(
            zip(chunks, embeddings)
        ):
            source = chunk.metadata.get("source", "unknown")

            point_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{source}:{index}",
                )
            )

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload={
                        "text": chunk.page_content,
                        "source": source,
                        "chunk_index": index,
                        **chunk.metadata,
                    },
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
    ) -> list[models.ScoredPoint]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        return response.points

    def close(self) -> None:
        self.client.close()



