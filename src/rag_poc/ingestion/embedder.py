import ollama


class Embedder:
    def __init__(self, model: str = "embeddinggemma"):
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        response = ollama.embed(
            model=self.model,
            input=texts,
        )

        return [list(vector) for vector in response.embeddings]

    def embed_query(self, text: str) -> list[float]:
        response = ollama.embed(
            model=self.model,
            input=text,
        )

        return list(response.embeddings[0])