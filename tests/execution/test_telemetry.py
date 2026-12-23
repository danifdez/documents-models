import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
import unittest
from unittest.mock import patch

from lib import telemetry
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from services.llm_service import LLMService


class TelemetryBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider(resource=Resource({"service.name": "test"}), shutdown_on_exit=False)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.old = telemetry._provider, telemetry._initialized
        telemetry._provider, telemetry._initialized = self.provider, True

    def tearDown(self):
        self.provider.shutdown()
        telemetry._provider, telemetry._initialized = self.old

    def test_only_w3c_identifiers_cross_boundary(self):
        parent = "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"
        self.assertEqual(telemetry.safe_trace_context({"traceparent": parent, "baggage": "secret"}), {"traceparent": parent})
        for value in (None, {}, {"traceparent": parent + "\n"}, {"traceparent": "00-" + "0" * 32 + "-0123456789abcdef-01"}):
            self.assertEqual(telemetry.safe_trace_context(value), {})

    def test_remote_endpoints_require_tls(self):
        for value in ("https://collector.example/v1/traces", "http://127.0.0.1:4318/v1/traces"):
            self.assertTrue(telemetry.safe_endpoint(value))
        for value in ("http://collector.example", "https://user:secret@host", "https://host?token=secret", "https://host/#secret", "file:///tmp/traces", "https://host/\n"):
            self.assertFalse(telemetry.safe_endpoint(value))

    def test_assignment_and_inference_share_trace_without_content(self):
        parent = "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"
        private = "PRIVATE_DOCUMENT_PASSWORD_AUTHORIZATION_PROMPT_RESPONSE"

        @telemetry.assignment_context
        def operation(assignment):
            with telemetry.inference_span({"messages": [{"content": private}], "temperature": 0.2}) as current:
                telemetry.inference_response(current, {"model": "model-id", "choices": [{"message": {"content": private}}], "usage": {"prompt_tokens": 12, "completion_tokens": 8}})
            return {"status": "succeeded", "result": private}

        result = operation({"work": {"traceContext": {"traceparent": parent, "baggage": private}}})
        self.assertEqual(result["result"], private)
        spans = self.exporter.get_finished_spans()
        self.assertEqual(len(spans), 1, "The backend ledger already owns attempt lifecycle")
        inference = spans[0]
        self.assertEqual(inference.kind.name, "CLIENT")
        self.assertEqual(inference.context.trace_id, int(parent[3:35], 16))
        self.assertEqual(inference.parent.span_id, int(parent[36:52], 16))
        self.assertEqual(inference.attributes["gen_ai.usage.input_tokens"], 12)
        self.assertNotIn(private, inference.to_json())

    def test_model_calls_are_children_of_inference_steps_and_code_steps_are_traced(self):
        parent = "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"

        @telemetry.assignment_context
        def run(assignment):
            if assignment["stepKind"] == "inference":
                with telemetry.inference_span({"model": "model-id"}, "chat"):
                    pass
            return {"status": "succeeded"}

        carrier = {"traceparent": parent}
        run({"stepKind": "code", "work": {"taskType": "detect-language", "traceContext": carrier}})
        run({"stepKind": "inference", "work": {
            "taskType": "translate", "spanName": "Translate text", "traceContext": carrier,
        }})

        code, inference, worker = self.exporter.get_finished_spans()
        self.assertEqual(code.name, "detect-language")
        self.assertEqual(code.kind.name, "CONSUMER")
        self.assertEqual(code.attributes["execution.step.task_type"], "detect-language")
        self.assertEqual(worker.name, "Translate text")
        self.assertEqual(worker.kind.name, "CONSUMER")
        self.assertEqual(worker.attributes["execution.step.task_type"], "translate")
        self.assertEqual(inference.name, "chat model-id")
        self.assertEqual(inference.kind.name, "CLIENT")
        self.assertEqual(inference.parent.span_id, worker.context.span_id)
        self.assertEqual(worker.context.trace_id, code.context.trace_id)

    def test_local_inference_records_model_and_content_for_non_chat_operations(self):
        for configured in (False, True):
            with patch.object(telemetry, "_capture_content", configured):
                with telemetry.inference_span(
                    {"model": "Helsinki-NLP/opus-mt-en-es"}, "translate",
                    provider="huggingface", local=True,
                ) as current:
                    telemetry.capture_input_messages(current, {"messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "user", "content": "Goodbye"},
                    ]})
                    telemetry.capture_output_messages(current, ["Hola", "Adiós"])
            span = self.exporter.get_finished_spans()[-1]
            self.assertEqual(span.kind.name, "INTERNAL")
            self.assertEqual(span.attributes["gen_ai.operation.name"], "translate")
            self.assertEqual(span.attributes["gen_ai.request.model"], "Helsinki-NLP/opus-mt-en-es")
            self.assertEqual(span.attributes["gen_ai.provider.name"], "huggingface")
            if configured:
                self.assertEqual(len(json.loads(span.attributes["gen_ai.input.messages"])), 2)
                self.assertEqual(json.loads(span.attributes["gen_ai.output.messages"])[1]["parts"][0]["content"], "Adiós")
            else:
                self.assertNotIn("gen_ai.input.messages", span.attributes)
                self.assertNotIn("gen_ai.output.messages", span.attributes)

    def test_genai_messages_require_export_configuration(self):
        @telemetry.trace_post
        def post(_url, _payload, stream=False):
            return {"id": "response-1", "model": "model-id",
                    "choices": [{"message": {"role": "assistant", "content": "example answer"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 4,
                              "prompt_tokens_details": {"cached_tokens": 3}}}

        for configured in (False, True):
            with patch.object(telemetry, "_capture_content", configured):
                post("http://127.0.0.1/v1/chat/completions", {"messages": [{"role": "user", "content": "example question"}]})
            attrs = self.exporter.get_finished_spans()[-1].attributes
            self.assertEqual(attrs["gen_ai.usage.cache_read.input_tokens"], 3)
            self.assertEqual(tuple(attrs["gen_ai.response.finish_reasons"]), ("stop",))
            if configured:
                self.assertEqual(json.loads(attrs["gen_ai.input.messages"]),
                                 [{"role": "user", "parts": [{"type": "text", "content": "example question"}]}])
                self.assertEqual(json.loads(attrs["gen_ai.output.messages"])[0]["finish_reason"], "stop")
            else:
                self.assertNotIn("gen_ai.input.messages", attrs)
                self.assertNotIn("gen_ai.output.messages", attrs)

    def test_assignment_context_is_restored_after_failure(self):
        from opentelemetry import trace
        before = trace.get_current_span().get_span_context()
        @telemetry.assignment_context
        def operation(_assignment):
            raise RuntimeError("private")
        with self.assertRaises(RuntimeError):
            operation({"work": {"traceContext": {"traceparent": "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"}}})
        self.assertEqual(trace.get_current_span().get_span_context(), before)
        self.assertEqual(self.exporter.get_finished_spans(), ())

    def test_exception_message_is_never_recorded(self):
        error = RuntimeError("private password or document content")
        trace_span = telemetry.span("test")
        with self.assertRaisesRegex(RuntimeError, "private"):
            with trace_span:
                raise error
        span = self.exporter.get_finished_spans()[0]
        self.assertEqual(span.status.status_code.name, "ERROR")
        self.assertNotIn("private", span.to_json())

    def test_disabled_has_no_exporter(self):
        telemetry._provider, telemetry._initialized = None, False
        with patch.dict("os.environ", {"OTEL_SDK_DISABLED": "true", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "https://collector.example/v1/traces"}):
            with telemetry.span("disabled") as current:
                self.assertIsNone(current)

    def test_capture_environment_precedence(self):
        cases = (
            ({"OTEL_CAPTURE_CONTENT": "SPAN_ONLY"}, True),
            ({"OTEL_CAPTURE_CONTENT": "NO_CONTENT"}, False),
            ({"OTEL_CAPTURE_CONTENT": "SPAN_ONLY",
              "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT": "NO_CONTENT"}, False),
            ({"OTEL_CAPTURE_CONTENT": "NO_CONTENT",
              "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT": "SPAN_ONLY"}, True),
        )
        previous_capture = telemetry._capture_content
        try:
            for variables, expected in cases:
                telemetry._provider, telemetry._initialized = None, False
                with patch.dict("os.environ", {
                    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://127.0.0.1:4318/v1/traces",
                    **variables,
                }, clear=True):
                    provider = telemetry._initialize()
                    self.assertIsNotNone(provider)
                    self.assertEqual(telemetry._capture_content, expected)
                    if provider:
                        provider.shutdown()
        finally:
            telemetry._capture_content = previous_capture

    def test_simple_environment_enables_capture_and_false_disables_export(self):
        previous_capture = telemetry._capture_content
        try:
            for enabled in ("true", "false"):
                telemetry._provider, telemetry._initialized = None, False
                with patch.dict("os.environ", {
                    "TELEMETRY": enabled,
                    "TELEMETRY_URL": "http://127.0.0.1:4318/v1/traces",
                }, clear=True):
                    provider = telemetry._initialize()
                    self.assertEqual(provider is not None, enabled == "true")
                    if provider:
                        self.assertTrue(telemetry._capture_content)
                        provider.shutdown()
        finally:
            telemetry._capture_content = previous_capture

    def test_simple_environment_exports_experiment_header(self):
        received = []

        class Receiver(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                received.append(self.headers.get("x-mlflow-experiment-id"))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *_args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Receiver)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        previous_capture = telemetry._capture_content
        try:
            for experiment in (None, "42"):
                telemetry._provider, telemetry._initialized = None, False
                variables = {
                    "TELEMETRY": "true",
                    "TELEMETRY_URL": f"http://127.0.0.1:{server.server_port}/v1/traces",
                }
                if experiment:
                    variables["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] = f"x-mlflow-experiment-id={experiment}"
                with patch.dict("os.environ", variables, clear=True):
                    provider = telemetry._initialize()
                    self.assertIsNotNone(provider)
                    with provider.get_tracer(__name__).start_as_current_span("test"):
                        pass
                    self.assertTrue(provider.force_flush())
                    provider.shutdown()
                self.assertEqual(received[-1], experiment or "0")
        finally:
            telemetry._capture_content = previous_capture
            server.shutdown()
            thread.join()
            server.server_close()

    def test_assignments_export_to_their_own_experiment(self):
        received = []
        previous_capture = telemetry._capture_content

        class Receiver(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                received.append((self.headers.get("x-mlflow-experiment-id"), body))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *_args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Receiver)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        telemetry._provider, telemetry._initialized = None, False
        try:
            with patch.dict("os.environ", {
                "TELEMETRY": "true",
                "TELEMETRY_URL": f"http://127.0.0.1:{server.server_port}/v1/traces",
            }, clear=True):
                @telemetry.assignment_context
                def process(_assignment):
                    with telemetry.span("inner"):
                        pass
                    return {"status": "succeeded"}

                for experiment, task in (("11", "task-eleven"), ("12", "task-twelve")):
                    process({"stepKind": "inference", "work": {
                        "taskType": task, "traceContext": {
                            "traceparent": "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01",
                            "experimentId": experiment,
                        },
                    }})
                    self.assertTrue(any(
                        header == experiment and task.encode() in body
                        for header, body in received
                    ))
                telemetry.shutdown()
            for experiment, own, other in (("11", b"task-eleven", b"task-twelve"),
                                            ("12", b"task-twelve", b"task-eleven")):
                bodies = b"".join(body for header, body in received if header == experiment)
                self.assertIn(own, bodies)
                self.assertNotIn(other, bodies)
                self.assertIn(b"inner", bodies)
        finally:
            telemetry._capture_content = previous_capture
            server.shutdown()
            thread.join()
            server.server_close()

    def test_stream_timing_uses_first_output_including_reasoning(self):
        client = object.__new__(LLMService)
        client.url = "http://127.0.0.1:18082"
        role = {"choices": [{"delta": {"role": "assistant"}}]}
        reasoning = {"choices": [{"delta": {"reasoning_content": "PRIVATE_REASONING"}}]}
        text = {"choices": [{"delta": {"content": "example answer"}}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}}

        for events, expected_text, first_chunk in (
            ([role, reasoning, text, usage], ["example answer"], 0.5),
            ([role, usage], [], None),
        ):
            response = io.BytesIO(b"".join(
                b"data: " + json.dumps(event).encode() + b"\n\n" for event in events
            ))
            with (
                patch.object(client, "_model_field", return_value={"model": "model-id"}),
                patch.object(client, "_sampling_kwargs", return_value={}),
                patch.object(client, "_prepare_request", return_value=({"engine": None, "adapter": None}, {})),
                patch("services.llm_service._post", return_value=response),
                patch("services.llm_service.time") as clock,
            ):
                clock.monotonic.side_effect = [10.0, 10.1, 10.5]
                self.assertEqual(list(client.chat_stream([])), expected_text)
            span = self.exporter.get_finished_spans()[-1]
            self.assertEqual(span.attributes.get("gen_ai.response.time_to_first_chunk"), first_chunk)
            self.assertNotIn("PRIVATE_REASONING", span.to_json())

    def test_stream_content_follows_export_configuration(self):
        client = object.__new__(LLMService)
        client.url = "http://127.0.0.1:18082"
        chunk = {"choices": [{"delta": {"content": "example answer"}}]}
        for configured in (False, True):
            response = io.BytesIO(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            with (
                patch.object(telemetry, "_capture_content", configured),
                patch.object(client, "_model_field", return_value={"model": "model-id"}),
                patch.object(client, "_sampling_kwargs", return_value={}),
                patch.object(client, "_prepare_request", return_value=({"engine": None, "adapter": None}, {})),
                patch("services.llm_service._post", return_value=response),
            ):
                self.assertEqual(list(client.chat_stream([
                    {"role": "user", "content": "example question"},
                ])), ["example answer"])
            attributes = self.exporter.get_finished_spans()[-1].attributes
            self.assertEqual("gen_ai.input.messages" in attributes, configured)
            self.assertEqual("gen_ai.output.messages" in attributes, configured)


if __name__ == "__main__":
    unittest.main()
