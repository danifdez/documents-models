import unittest
from unittest.mock import Mock, patch

from common.execution_registry import TASK_HANDLERS
from lib.execution.step_executor import execute_assignment
from lib.llm.config import get_task_config
from utils.task_dispatch import preload_task_models
from tasks.relationship_extraction.relationship_extraction import (
    _relation_definitions,
    relationship_extraction_map,
    relationship_extraction_reduce,
)


def _relationship(subject, predicate, obj, confidence=0.5):
    return {
        "subject": subject,
        "predicate": predicate,
        "object": obj,
        "confidence": confidence,
        "context": "",
    }


def _classifier(scores):
    def classify(context, *, candidate_labels, hypothesis_template, **kwargs):
        ranked = sorted(candidate_labels, key=lambda text: scores.get(text, 0), reverse=True)
        return {"labels": ranked, "scores": [scores.get(text, 0) for text in ranked]}

    return Mock(side_effect=classify)


class RelationshipExtractionStepTest(unittest.TestCase):
    @patch(
        "tasks.relationship_extraction.relationship_extraction._get_relationship_pipeline"
    )
    def test_preloads_the_configured_classifier(self, get_pipeline):
        preload_task_models(["relationship-extraction-map"])
        get_pipeline.assert_called_once_with(get_task_config("relationship-extraction-map"))

    def test_all_standard_relations_have_two_distinct_paraphrases(self):
        config = get_task_config("relationship-extraction-map")
        for definition in _relation_definitions(config):
            with self.subTest(predicate=definition["predicate"]):
                sentences = {f"A {definition['label']} B."}
                sentences.update(
                    text.format(subject="A", object="B")
                    for text in definition["templates"]
                )
                self.assertEqual(len(sentences), 3)

    def test_custom_relation_can_use_just_its_label(self):
        definition, = _relation_definitions({
            "relations": [{"predicate": "supports", "label": "supports"}]
        })
        self.assertEqual(definition["templates"], [])

    def test_registers_only_durable_relationship_extraction_capabilities(self):
        self.assertIn("relationship-extraction-map", TASK_HANDLERS)
        self.assertIn("relationship-extraction-reduce", TASK_HANDLERS)
        self.assertNotIn("relationship-extraction", TASK_HANDLERS)
        self.assertNotIn("relationship-query", TASK_HANDLERS)
        self.assertNotIn("relationship-modify", TASK_HANDLERS)

    @patch(
        "tasks.relationship_extraction.relationship_extraction._get_relationship_pipeline"
    )
    def test_map_classifies_only_configured_relationships(self, get_pipeline):
        classifier = _classifier({
            "Ada Lovelace created Analytical Engine.": 0.99,
            "Ada Lovelace is the creator of Analytical Engine.": 0.95,
            "Analytical Engine was created by Ada Lovelace.": 0.88,
        })
        get_pipeline.return_value = classifier

        result = relationship_extraction_map(
            {
                "content": "Ada Lovelace created the Analytical Engine.",
                "entities": [
                    {"id": 1, "name": "Ada Lovelace", "type": "PERSON"},
                    {
                        "id": 2,
                        "name": "Analytical Engine",
                        "type": "PRODUCT",
                    },
                ],
            }
        )

        self.assertEqual(
            result["relationships"][0]["predicate"], "created"
        )
        self.assertAlmostEqual(result["relationships"][0]["confidence"], 0.94)
        classifier.assert_called_once()
        self.assertEqual(
            classifier.call_args.args, ("Ada Lovelace created the Analytical Engine.",)
        )

    @patch(
        "tasks.relationship_extraction.relationship_extraction.get_task_config"
    )
    @patch(
        "tasks.relationship_extraction.relationship_extraction._get_relationship_pipeline"
    )
    def test_map_scores_entries_with_the_same_predicate_independently(
        self, get_pipeline, get_config
    ):
        scores = {
            "Acme backs Globex.": 0.96,
            "Acme endorses Globex.": 0.20,
            "Acme supports Globex.": 0.88,
        }
        for labels in (("backs", "endorses"), ("endorses", "backs")):
            with self.subTest(labels=labels):
                get_config.return_value = {
                    "relations": [
                        {"predicate": "supports", "label": label} for label in labels
                    ],
                    "additional_hypotheses": {
                        "supports": ["{subject} supports {object}."],
                    },
                    "score_threshold": 0.8,
                }
                classifier = _classifier(scores)
                get_pipeline.return_value = classifier

                result = relationship_extraction_map(
                    {
                        "content": "Acme backs Globex.",
                        "entities": [{"name": "Acme"}, {"name": "Globex"}],
                    }
                )

                self.assertEqual(len(result["relationships"]), 1)
                relationship, = result["relationships"]
                self.assertEqual(relationship["predicate"], "supports")
                self.assertAlmostEqual(relationship["confidence"], 0.92)
                self.assertCountEqual(
                    classifier.call_args_list[0].kwargs["candidate_labels"], scores
                )

    @patch(
        "tasks.relationship_extraction.relationship_extraction._get_relationship_pipeline"
    )
    def test_map_accepts_documents_organization_type(self, get_pipeline):
        get_pipeline.return_value = _classifier({
            "Lena Ashford founded Silver Birch Archive.": 0.98,
            "Lena Ashford established Silver Birch Archive.": 0.99,
            "Silver Birch Archive was founded by Lena Ashford.": 0.96,
        })

        result = relationship_extraction_map(
            {
                "content": "Lena Ashford founded Silver Birch Archive.",
                "entities": [
                    {"name": "Lena Ashford", "type": "PERSON"},
                    {"name": "Silver Birch Archive", "type": "ORGANIZATION"},
                ],
            }
        )

        relationship, = result["relationships"]
        self.assertEqual(relationship["predicate"], "founded")
        self.assertEqual(relationship["object"], "Silver Birch Archive")
        candidates = get_pipeline.return_value.call_args_list[0].kwargs
        self.assertEqual(candidates["hypothesis_template"], "{}")
        self.assertIn("Silver Birch Archive was founded by Lena Ashford.", candidates["candidate_labels"])

    @patch(
        "tasks.relationship_extraction.relationship_extraction._get_relationship_pipeline"
    )
    def test_map_rejects_scores_below_the_configured_threshold(self, get_pipeline):
        classifier = _classifier({
            "Ada Lovelace works for Babbage Ltd.": 0.99,
            "Ada Lovelace is employed by Babbage Ltd.": 0.69,
            "Babbage Ltd employs Ada Lovelace.": 0.69,
        })
        get_pipeline.return_value = classifier

        result = relationship_extraction_map(
            {
                "content": "Ada Lovelace worked for Babbage Ltd.",
                "entities": [
                    {"name": "Ada Lovelace", "type": "PERSON"},
                    {"name": "Babbage Ltd", "type": "ORG"},
                ],
            }
        )

        self.assertEqual(result, {"relationships": []})

    @patch(
        "tasks.relationship_extraction.relationship_extraction._get_relationship_pipeline"
    )
    def test_map_uses_highest_score_across_predicates_and_directions(self, get_pipeline):
        get_pipeline.return_value = _classifier({
            "Acme owns Globex.": 0.91,
            "Acme is the owner of Globex.": 0.91,
            "Globex is owned by Acme.": 0.91,
            "Globex is part of Acme.": 0.85,
            "Globex forms part of Acme.": 0.97,
            "Acme includes Globex as one of its parts.": 0.97,
        })

        result = relationship_extraction_map(
            {
                "content": "Globex is part of Acme.",
                "entities": [
                    {"name": "Acme", "type": "ORG"},
                    {"name": "Globex", "type": "ORG"},
                ],
            }
        )

        relationship, = result["relationships"]
        self.assertEqual(relationship["subject"], "Globex")
        self.assertEqual(relationship["predicate"], "part_of")
        self.assertEqual(relationship["object"], "Acme")
        self.assertAlmostEqual(relationship["confidence"], 0.93)

    @patch(
        "tasks.relationship_extraction.relationship_extraction._get_relationship_pipeline"
    )
    def test_map_collapses_reverse_symmetric_relationships(self, get_pipeline):
        classifier = _classifier({
            "Acme is partnered with Globex.": 0.95,
            "Acme and Globex formed a partnership.": 0.95,
            "Globex is a partner of Acme.": 0.95,
            "Globex is partnered with Acme.": 0.96,
            "Globex and Acme formed a partnership.": 0.96,
            "Acme is a partner of Globex.": 0.96,
        })
        get_pipeline.return_value = classifier

        result = relationship_extraction_map(
            {
                "content": "Acme is partnered with Globex.",
                "entities": [
                    {"name": "Acme", "type": "ORG"},
                    {"name": "Globex", "type": "ORG"},
                ],
            }
        )

        self.assertEqual(len(result["relationships"]), 1)
        self.assertEqual(
            {
                key: value
                for key, value in result["relationships"][0].items()
                if key != "confidence"
            },
            {
                "subject": "Acme",
                "predicate": "partnered_with",
                "object": "Globex",
                "context": "Acme is partnered with Globex.",
            },
        )
        self.assertAlmostEqual(result["relationships"][0]["confidence"], 0.96)

    @patch(
        "tasks.relationship_extraction.relationship_extraction._get_relationship_pipeline"
    )
    def test_map_skips_entities_absent_from_the_chunk(self, get_pipeline):
        classifier = Mock()
        get_pipeline.return_value = classifier

        result = relationship_extraction_map(
            {
                "content": "Ada Lovelace wrote notes.",
                "entities": [
                    {"name": "Ada Lovelace", "type": "PERSON"},
                    {"name": "Analytical Engine", "type": "PRODUCT"},
                ],
            }
        )

        self.assertEqual(result, {"relationships": []})
        classifier.assert_not_called()

    def test_reduce_deduplicates_in_map_order_and_keeps_best_confidence(self):
        low = _relationship("Ada", "created", "Notes", 0.4)
        high = _relationship("Ada", "created", "Notes", 0.9)
        other = _relationship("Notes", "describes", "Engine", 0.5)

        result = relationship_extraction_reduce(
            {"partials": [[low], [], [other, high]]}
        )

        self.assertEqual(result["relationships"], [high, other])

    def test_map_rejects_an_unbounded_entity_list(self):
        entities = [
            {"id": index, "name": f"Entity {index}", "type": "ORG"}
            for index in range(201)
        ]

        with self.assertRaisesRegex(ValueError, "too many entities"):
            relationship_extraction_map(
                {"content": "Entity 1 works with Entity 2.", "entities": entities}
            )

    def test_map_failure_becomes_a_failed_inference_result(self):
        assignment = {
            "executionId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca701",
            "stepId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca702",
            "operationId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca703",
            "attemptId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca704",
            "stepKind": "inference",
            "work": {
                "taskType": "relationship-extraction-map",
                "payload": {"content": "", "entities": []},
            },
        }

        result = execute_assignment(assignment)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["output"]["outcome"], {"kind": "failed"})

    def test_reduce_executes_as_replayable_code_assignment(self):
        assignment = {
            "executionId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca701",
            "stepId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca702",
            "operationId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca703",
            "attemptId": "018f1d8a-54d7-7d63-a1ee-5e9a6adca704",
            "stepKind": "code",
            "work": {
                "taskType": "relationship-extraction-reduce",
                "payload": {"partials": [[]]},
            },
        }

        result = execute_assignment(assignment)

        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(
            result["output"],
            {"kind": "code", "value": {"relationships": []}},
        )


if __name__ == "__main__":
    unittest.main()
