from langchain_text_splitters import RecursiveCharacterTextSplitter as Splitter
from langchain_core.documents import Document

class Chunker:
    def __init__(
            self,
            chunk_size: int = 500,
            chunk_overlap: int=100,
            ):
            self.splitter = Splitter(
                  chunk_size = chunk_size,
                  chunk_overlap = chunk_overlap,
                  separators=["\n\n", "\n", ".", " ",  ",", ""]
            )

    def chunk(self, docs: list[Document]) -> list[Document]:
        return self.splitter.split_documents(docs)

        