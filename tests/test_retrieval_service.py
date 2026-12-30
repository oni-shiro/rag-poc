import unittest
from unittest.mock import patch

from rag_poc.retrieval.service import RetrievalService


class RetrievalServiceTests(unittest.TestCase):
    @patch("rag_poc.retrieval.service.VectorStore")
    @patch("rag_poc.retrieval.service.Embedder")
    def test_retrieve_embeds_query_and_searches_with_limit(
        self,
        embedder_type,
        vector_store_type,
    ):
        embedder = embedder_type.return_value
        embedder.embed_query.return_value = [0.1, 0.2]
        vector_store = vector_store_type.return_value
        matches = [object()]
        vector_store.search.return_value = matches

        results = RetrievalService().retrieve("  a query  ", limit=3)

        embedder.embed_query.assert_called_once_with("a query")
        vector_store.search.assert_called_once_with([0.1, 0.2], 3)
        vector_store.close.assert_called_once_with()
        self.assertIs(results, matches)

    @patch("rag_poc.retrieval.service.Embedder")
    def test_retrieve_rejects_blank_query(self, embedder_type):
        with self.assertRaisesRegex(ValueError, "Query must not be empty"):
            RetrievalService().retrieve("   ")

        embedder_type.return_value.embed_query.assert_not_called()


if __name__ == "__main__":
    unittest.main()
