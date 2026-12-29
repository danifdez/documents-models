import json
import base64
import unittest
from unittest.mock import patch

from common.vector_contract import (
    EMBEDDING_DIMENSIONS,
    load_vector_candidates,
    rank_vector_candidates,
    vector_points_for_chunks,
    vector_points_output,
)
from common.execution_registry import TASK_HANDLERS
from lib.execution.step_executor import execute_assignment
from utils.task_dispatch import ensure_task_handler


def embedding(first: float, second: float = 0.0):
    return [first, second, *([0.0] * (EMBEDDING_DIMENSIONS - 2))]


class _Embedding(list):
    """Stand-in for the numpy rows returned by the embedding service."""

    def tolist(self):
        return list(self)


class VectorContractTest(unittest.TestCase):
    def test_workspace_search_returns_only_the_query_embedding(self):
        from tasks.search.search import search_snippets

        with patch("tasks.search.search.get_embedding_service") as service:
            service.return_value.encode_query.return_value = _Embedding(embedding(1))
            result = search_snippets({"query": "where", "limit": 10})
            service.return_value.encode_query.assert_called_once_with("where")
        self.assertEqual(result, {"queryEmbedding": embedding(1)})

    def test_batched_search_returns_one_validated_vector_per_query(self):
        from tasks.search.search import search_snippets

        texts = ["first", "second"]
        rows = [_Embedding(embedding(1)), _Embedding(embedding(0, 1))]
        with patch("tasks.search.search.get_embedding_service") as service:
            encode = service.return_value.encode_queries
            encode.return_value = rows
            self.assertEqual(search_snippets({"query": texts}), {"queryEmbeddings": rows})
            encode.assert_called_once_with(texts)
            for invalid in [rows[:1], [rows[0], _Embedding(embedding(0))]]:
                encode.return_value = invalid
                with self.assertRaises(ValueError):
                    search_snippets({"query": texts})

    def test_invalid_query_batches_do_not_run_the_model(self):
        from tasks.search.search import search_snippets

        with patch("tasks.search.search.get_embedding_service") as service:
            for queries in ([], [" "], ["a", 1], ["q"] * 21):
                with self.assertRaises(ValueError):
                    search_snippets({"query": queries})
            service.assert_not_called()

    def test_ask_embedding_preserves_selection_from_models_configuration(self):
        from tasks.search.search import search_snippets

        with (
            patch("tasks.search.search.get_embedding_service") as service,
            patch("tasks.search.search.get_task_config", return_value={"rag_default_limit": 8}),
            patch("tasks.search.search.get_rag_config", return_value={"default_limit": 4, "score_threshold": 0.0}),
        ):
            service.return_value.encode_query.return_value = _Embedding(embedding(1))
            result = search_snippets({"query": "where", "retrievalProfile": "ask"})
        self.assertEqual(result, {"queryEmbedding": embedding(1), "limit": 8, "score_threshold": 0.0})

    def test_rejects_unusable_query_vectors_before_acknowledgement(self):
        from tasks.search.search import search_snippets

        with patch("tasks.search.search.get_embedding_service") as service:
            for vector in (embedding(0), embedding(float("nan")), [1]):
                service.return_value.encode_query.return_value = _Embedding(vector)
                with self.assertRaises(ValueError):
                    search_snippets({"query": "where", "retrievalProfile": "ask"})

    def test_loads_candidates_from_assignment_artifact(self):
        candidates = [
            {"id": "one", "embedding": embedding(1.0), "payload": {"text": "A"}}
        ]
        loaded = load_vector_candidates(
            {
                "_input_artifacts": {
                    "vector_candidates": json.dumps(
                        {"candidates": candidates}
                    ).encode("utf-8")
                }
            }
        )
        self.assertEqual(loaded, candidates)

    def test_ranks_candidates_without_database_access(self):
        candidates = [
            {"id": "low", "embedding": embedding(0.0, 1.0), "payload": {}},
            {"id": "high", "embedding": embedding(1.0), "payload": {}},
        ]
        ranked = rank_vector_candidates(embedding(1.0), candidates, 2)
        self.assertEqual([item["id"] for item in ranked], ["high", "low"])
        self.assertAlmostEqual(ranked[0]["score"], 1.0)

    def test_builds_one_point_per_chunk_with_source_metadata(self):
        points = vector_points_for_chunks(
            "doc_7",
            ["First", "Second"],
            [_Embedding(embedding(1.0)), _Embedding(embedding(0.0, 1.0))],
            {"doc_id": 7},
        )

        self.assertEqual([point["id"] for point in points], ["doc_7:1", "doc_7:2"])
        self.assertEqual(
            points[0]["payload"],
            {
                "doc_id": 7,
                "text": "First",
                "source_id": "doc_7",
                "part_number": 1,
                "total_chunks": 2,
            },
        )
        self.assertEqual(points[1]["embedding"], embedding(0.0, 1.0))

    def test_chunk_identity_cannot_be_overridden_by_metadata(self):
        points = vector_points_for_chunks(
            "doc_7",
            ["First"],
            [_Embedding(embedding(1.0))],
            {"text": "Spoofed", "source_id": "other"},
        )

        self.assertEqual(points[0]["payload"]["text"], "First")
        self.assertEqual(points[0]["payload"]["source_id"], "doc_7")

    def test_rejects_mismatched_chunk_and_embedding_counts(self):
        embeddings = [_Embedding(embedding(1.0))]
        with self.assertRaisesRegex(ValueError, "counts must match"):
            vector_points_for_chunks("doc_7", ["First", "Second"], embeddings)

    def test_rejects_missing_candidates_artifact(self):
        with self.assertRaisesRegex(ValueError, "artifact is required"):
            load_vector_candidates({})

    def test_removed_storage_tasks_cannot_be_dispatched(self):
        for task_type in (
            "delete-vectors",
            "memory-delete-vectors",
            "indexed-file-delete-vectors",
        ):
            with self.subTest(task_type=task_type):
                self.assertFalse(ensure_task_handler(task_type))

    def test_vector_points_leave_the_structured_result_as_artifacts(self):
        task_type = "vector-artifact-test"
        points = [
            {
                "id": f"resource_1:{index}",
                "embedding": embedding(1.0),
                "payload": {"text": f"Chunk {index}"},
            }
            for index in range(1, 258)
        ]
        TASK_HANDLERS[task_type] = lambda _payload: vector_points_output(
            {"sourceId": "resource_1", "chunks": 257}, points
        )
        assignment = {
            "executionId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca701",
            "stepId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca702",
            "operationId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca703",
            "attemptId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca704",
            "stepKind": "service",
            "work": {"taskType": task_type, "payload": {}},
        }
        uploads = []
        try:
            with patch(
                "lib.execution.step_executor.ensure_task_handler",
                return_value=True,
            ):
                result = execute_assignment(
                    assignment, output_artifacts=uploads
                )
        finally:
            TASK_HANDLERS.pop(task_type, None)

        self.assertEqual(
            result["output"]["value"],
            {"sourceId": "resource_1", "chunks": 257, "pointCount": 257},
        )
        self.assertNotIn("points", result["output"]["value"])
        self.assertEqual(len(result["artifactRefs"]), 2)
        self.assertEqual(
            [ref["revision"] for ref in result["artifactRefs"]], [1, 2]
        )
        documents = [
            json.loads(base64.b64decode(upload["bodyBase64"]))
            for upload in uploads
        ]
        self.assertEqual(
            [len(document["points"]) for document in documents], [256, 1]
        )
        self.assertEqual(
            documents[0]["points"] + documents[1]["points"], points
        )


if __name__ == "__main__":
    unittest.main()
