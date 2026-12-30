
from pathlib import Path

from rag_poc.ingestion.embedder import Embedder
from rag_poc.ingestion.parser import Parser
from rag_poc.ingestion.chunker import Chunker
from rag_poc.ingestion.vectore_store import VectorStore


def main():
    path = Path(__file__).parent.parent.parent / "documents" / "intro.txt"
    print(path)

    parser = Parser()
    documents = parser.load_text(path)

    chunker = Chunker(100, 10)
    chunks = chunker.chunk(documents)

    embedder = Embedder()

    # Extract text from Document objects
    texts = [chunk.page_content for chunk in chunks]

    # Generate embeddings
    embedded = embedder.embed_documents(texts)

    print(f"Total chunks: {len(chunks)}")
    print(f"Total embeddings: {len(embedded)}")
    print(f"Vector dimensions: {len(embedded[0]) if embedded else 0}")

    for index, vector in enumerate(embedded):
        print(f"Chunk {index}: vector dimensions = {len(vector)}")

    # Store in Vector DB
    vector_store = VectorStore()

    vector_store.upload_chunks(chunks=chunks, embeddings=embedded)


if __name__ == "__main__":
    main()
