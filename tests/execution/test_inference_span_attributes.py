import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from lib import telemetry


class InferenceSpanAttributesTest(unittest.TestCase):
    def capture_span(self, payload):
        captured = []
        span = object()
        client = object()
        trace = ModuleType("opentelemetry.trace")
        trace.SpanKind = SimpleNamespace(CLIENT=client)

        @contextmanager
        def capture(name, *, attributes, kind):
            captured.append((name, attributes, kind))
            yield span

        with patch.dict(sys.modules, {"opentelemetry.trace": trace}), \
             patch.object(telemetry, "initialize", return_value=object()), \
             patch.object(telemetry, "span", capture):
            with telemetry.inference_span(payload) as current:
                self.assertIs(current, span)

        (name, attrs, kind), = captured
        self.assertIs(kind, client)
        return name, attrs

    def test_numeric_token_limit_precedence(self):
        key = "gen_ai.request.max_tokens"
        for payload, expected in (
            ({"max_tokens": 128, "n_predict": 64}, 64),
            ({"max_tokens": 128, "n_predict": True}, 128),
            ({"max_tokens": "128", "n_predict": 1_000_001}, None),
        ):
            with self.subTest(payload=payload):
                _, attrs = self.capture_span(payload)
                if expected is None:
                    self.assertNotIn(key, attrs)
                else:
                    self.assertEqual(attrs[key], expected)

    def test_request_attribute_filters(self):
        name, attrs = self.capture_span({
            "model": "model-id", "temperature": -1, "top_p": -1.01,
            "top_k": 1_000_000, "seed": 2_147_483_647,
            "stream": False, "response_format": {"type": "json_schema"},
        })
        self.assertEqual(name, "chat model-id")
        self.assertEqual(attrs["gen_ai.request.model"], "model-id")
        self.assertEqual(attrs["gen_ai.request.temperature"], -1)
        self.assertEqual(attrs["gen_ai.request.top_k"], 1_000_000)
        self.assertEqual(attrs["gen_ai.request.seed"], 2_147_483_647)
        self.assertNotIn("gen_ai.request.top_p", attrs)
        self.assertIs(attrs["gen_ai.request.stream"], False)
        self.assertEqual(attrs["gen_ai.output.type"], "json")

        name, attrs = self.capture_span({
            "model": "invalid model", "seed": 2_147_483_648,
            "stream": 1, "response_format": {"type": "unsupported"},
        })
        self.assertEqual(name, "chat")
        self.assertEqual(attrs, {
            "gen_ai.operation.name": "chat", "gen_ai.provider.name": "llama.cpp",
        })

    def test_disabled_telemetry_does_not_read_payload(self):
        with patch.object(telemetry, "initialize", return_value=None):
            with telemetry.inference_span(None) as current:
                self.assertIsNone(current)
