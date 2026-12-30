import json
import unittest
from unittest.mock import patch

from rag.context_builder import ContextBuilder
from rag.reranker import Reranker
from rag.types import RAGContext, RetrievedChunk
from tasks.search_rank import search_rank


def request(query, groups):
    return {
        "query": query,
        "_input_artifacts": {
            "search_candidates": json.dumps({"groups": groups}).encode(),
        },
    }


class SearchRankTests(unittest.TestCase):
    def test_empty_groups_do_not_load_the_model(self):
        with patch.object(search_rank, "_encoder") as encoder:
            payload = request(["a", "b"], [{"hits": []}, {"hits": []}])
            self.assertEqual(search_rank.rank_candidates(payload), {"scores": [[], []]})
            encoder.assert_not_called()

    def test_rejects_mismatched_groups(self):
        with self.assertRaises(ValueError):
            search_rank.rank_candidates(request("a", []))

    def test_preserves_query_and_passage_positions(self):
        with (
            patch.object(search_rank, "_encoder") as encoder,
            patch.object(search_rank, "get_embedding_service"),
        ):
            encoder.return_value.name = "test"
            encoder.return_value.score.return_value = [0.2, 0.9]
            payload = request(["a", "b"], [
                {"hits": []}, {"hits": [{"text": "first"}, {"text": "second"}]},
            ])
            result = search_rank.rank_candidates(payload)
            self.assertEqual(result, {"scores": [[], [0.2, 0.9]]})
            encoder.return_value.score.assert_called_once_with("b", ["first", "second"])

    def test_ranks_with_the_source_title_when_available(self):
        hits = [
            {"sourceName": "  City history  ", "text": "Founded in 1800."},
            {"sourceName": None, "text": "Untitled."},
            {"sourceName": "  ", "text": "Blank title."},
        ]
        with patch.object(search_rank, "_encoder") as encoder, patch.object(search_rank, "get_embedding_service"):
            encoder.return_value.name = "test"
            encoder.return_value.score.return_value = [0.8, 0.2, 0.1]
            result = search_rank.rank_candidates(request("when", [{"hits": hits}]))
            encoder.return_value.score.assert_called_once_with(
                "when", ["City history\nFounded in 1800.", "Untitled.", "Blank title."],
            )
            self.assertEqual(result, {"scores": [[0.8, 0.2, 0.1]]})

    def test_ask_keeps_backend_order_and_deduplicates_neighbors(self):
        context = RAGContext(query="question", chunks=[
            RetrievedChunk("second", 0.6, context={"before": ["first"], "after": ["third"]}),
            RetrievedChunk("third", 0.9),
            RetrievedChunk("second", 0.6),
        ])
        Reranker(preserve_order=True).run(context)
        self.assertEqual([x.text for x in context.ranked_chunks], ["second", "third"])
        ContextBuilder().run(context)
        self.assertEqual(context.context_text, "first\n\n---\n\nsecond\n\n---\n\nthird")
