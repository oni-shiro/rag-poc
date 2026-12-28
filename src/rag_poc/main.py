from pathlib import Path

from rag_poc.ingestion.parser import Parser


def main():
    path = Path(__file__).parent / "ingestion" / "data" / "intro.txt"
    parser = Parser()
    documents = parser.load_text(path)

    for document in documents:
        print(document.page_content)
        print(document.metadata)



if __name__ == "__main__":
    main()
