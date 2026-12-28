from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document


class Parser:
    def __init__(self):
        pass

    def load_text(self, path: str | Path) -> list[Document]:
        loader = TextLoader(str(path), encoding="utf-8")
        return loader.load()