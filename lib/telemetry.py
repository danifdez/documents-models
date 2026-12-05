"""OpenTelemetry for worker assignments and model calls."""
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import logging
import os
import re
from urllib.parse import urlsplit
from lib.execution.inference_capture import (
    current_capture, observe_inference, response_metadata, update_observation,
)

_provider = None
_initialized = False
_capture_content = False
_MAX_CONTENT_BYTES = 64 * 1024
_execution_ids = ContextVar("documents_execution_ids", default=None)
_parent = re.compile(r"00-(?!0{32}-)[0-9a-f]{32}-(?!0{16}-)[0-9a-f]{16}-0[01]\Z")


def safe_trace_context(value):
    parent = value.get("traceparent") if isinstance(value, dict) else None
    return {"traceparent": parent} if isinstance(parent, str) and _parent.fullmatch(parent) else {}


def safe_endpoint(value):
    try:
        url = urlsplit(value)
        return len(value) <= 2048 and not any(ord(c) <= 32 or ord(c) >= 127 for c in value) and "\\" not in value and bool(url.hostname) and not (url.username or url.password or url.query or url.fragment) and (
            url.scheme == "https" or (url.scheme == "http" and url.hostname in {"127.0.0.1", "::1"})
        )
    except ValueError:
        return False


def initialize():
    try:
        return _initialize()
    finally:
        # Spawned handlers initialize before launching ffmpeg or model tools.
        # The exporter retains its private copy, including TLS settings; subprocesses
        # need no OTLP endpoint or credentials.
        for key in tuple(os.environ):
            if key.startswith("OTEL_EXPORTER_OTLP"):
                os.environ.pop(key, None)


def _initialize():
    global _provider, _initialized, _capture_content
    if _initialized:
        return _provider
    _initialized = True
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    base = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if os.environ.get("OTEL_SDK_DISABLED") == "true" or not (endpoint or base):
        return None
    endpoint = endpoint or base.rstrip("/") + "/v1/traces"
    protocol = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf"))
    if not safe_endpoint(endpoint) or protocol != "http/protobuf":
        logging.getLogger(__name__).warning("OpenTelemetry disabled: invalid endpoint or protocol")
        return None
    _capture_content = os.getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT", "NO_CONTENT").upper() in {
        "SPAN_ONLY", "SPAN_AND_EVENT",
    }
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider, SpanLimits
        from opentelemetry.sdk.trace.sampling import ParentBased, ALWAYS_ON
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        _provider = TracerProvider(
            resource=Resource({"service.name": "documents-models"}),
            sampler=ParentBased(ALWAYS_ON),
            span_limits=SpanLimits(
                max_attributes=32,
                max_attribute_length=_MAX_CONTENT_BYTES if _capture_content else 160,
                max_events=0, max_links=0,
            ),
            shutdown_on_exit=False,
        )
        # Respect SDK timeout configuration; a slow acknowledgement must not
        # inherit the former three-second request/flush cutoff.
        _provider.add_span_processor(BatchSpanProcessor(
            OTLPSpanExporter(endpoint=endpoint), max_queue_size=512,
            max_export_batch_size=64, schedule_delay_millis=1000,
        ))
        atexit.register(shutdown)
    except Exception:
        # Configuration/dependency failures must not break product execution or
        # expose endpoint credentials in a diagnostic exception.
        logging.getLogger(__name__).warning("OpenTelemetry could not be initialized")
        _provider = None
    return _provider


def shutdown():
    if _provider:
        _provider.shutdown()


def flush():
    if _provider:
        _provider.force_flush()


@contextmanager
def span(name, carrier=None, attributes=None, kind=None):
    provider = initialize()
    if provider is None:
        yield None
        return
    from opentelemetry.trace import Status, StatusCode, SpanKind
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    from opentelemetry.context import Context
    parent = None if carrier is None else TraceContextTextMapPropagator().extract(safe_trace_context(carrier), context=Context())
    with provider.get_tracer("documents-models").start_as_current_span(
        name, context=parent, attributes=attributes or {},
        kind=SpanKind.INTERNAL if kind is None else kind,
        record_exception=False, set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except BaseException:
            current.set_status(Status(StatusCode.ERROR))
            raise


def assignment_context(function):
    """Time worker processing under the context carried by the assignment."""
    @wraps(function)
    def wrapped(assignment, *args, **kwargs):
        if initialize() is None:
            return function(assignment, *args, **kwargs)
        from opentelemetry.context import Context, attach, detach
        from opentelemetry.trace import SpanKind
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
        work = assignment.get("work") or {}
        carrier = safe_trace_context(work.get("traceContext"))
        token = attach(TraceContextTextMapPropagator().extract(carrier, context=Context()))
        ids = {}
        for key in ("executionId", "stepId", "operationId", "attemptId"):
            value = assignment.get(key)
            if isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F-]{36}", value):
                ids["execution." + key] = value
        ids_token = _execution_ids.set(ids)
        try:
            step_kind = assignment.get("stepKind")
            if step_kind not in ("code", "inference", "service", "tool"):
                return function(assignment, *args, **kwargs)
            attrs = {**ids, "execution.step.kind": step_kind}
            name = "Process step"
            task_type = work.get("taskType")
            if isinstance(task_type, str) and re.fullmatch(r"[a-z][a-z0-9._-]{0,79}", task_type):
                attrs["execution.step.task_type"] = task_type
                name = task_type
            span_name = work.get("spanName")
            if isinstance(span_name, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9 ._-]{0,79}", span_name):
                name = span_name
            with span(name, attributes=attrs, kind=SpanKind.CONSUMER) as current:
                result = function(assignment, *args, **kwargs)
                status = result.get("status") if isinstance(result, dict) else None
                if current is not None and status in ("succeeded", "failed", "cancelled"):
                    current.set_attribute("execution.status", status)
                    if status == "failed":
                        from opentelemetry.trace import Status, StatusCode
                        current.set_status(Status(StatusCode.ERROR))
                return result
        finally:
            _execution_ids.reset(ids_token)
            detach(token)
    return wrapped


@contextmanager
def inference_span(payload, operation="chat"):
    if initialize() is None:
        yield None
        return
    from opentelemetry.trace import SpanKind

    attrs = {**(_execution_ids.get() or {}), "gen_ai.operation.name": operation, "gen_ai.provider.name": "llama.cpp"}
    model = payload.get("model")
    if isinstance(model, str) and re.fullmatch(r"[\w.:-]{1,120}", model, flags=re.ASCII):
        attrs["gen_ai.request.model"] = model
    for key, attr in (
        ("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
        ("max_tokens", "max_tokens"), ("n_predict", "max_tokens"),
        ("frequency_penalty", "frequency_penalty"), ("presence_penalty", "presence_penalty"),
    ):
        value = payload.get(key)
        if type(value) in (int, float) and -1 <= value <= 1_000_000:
            attrs["gen_ai.request." + attr] = value
    if isinstance(payload.get("stream"), bool):
        attrs["gen_ai.request.stream"] = payload["stream"]
    response_format = payload.get("response_format")
    if isinstance(response_format, dict):
        output_type = response_format.get("type")
        if output_type in ("text", "json_object", "json_schema"):
            attrs["gen_ai.output.type"] = "text" if output_type == "text" else "json"
    with span(f"{operation} {model}" if "gen_ai.request.model" in attrs else operation,
              attributes=attrs, kind=SpanKind.CLIENT) as current:
        yield current


def inference_response(current, response, observation=None):
    metadata = response_metadata(response)
    update_observation(observation, metadata)
    if current is None:
        return
    for key, attr in (("promptTokens", "input_tokens"), ("completionTokens", "output_tokens")):
        value = metadata['usage'][key]
        if value is not None:
            current.set_attribute("gen_ai.usage." + attr, value)
    if metadata["effectiveModel"]:
        current.set_attribute("gen_ai.response.model", metadata["effectiveModel"])
    if not isinstance(response, dict):
        return
    response_id = response.get("id")
    if isinstance(response_id, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,120}", response_id):
        current.set_attribute("gen_ai.response.id", response_id)
    choices = response.get("choices")
    reasons = [choice.get("finish_reason") if isinstance(choice, dict) else None
               for choice in choices] if isinstance(choices, list) else []
    if reasons and all(reason in ("stop", "length", "tool_calls", "function_call", "content_filter")
                       for reason in reasons):
        current.set_attribute("gen_ai.response.finish_reasons", reasons)
    elif not reasons and metadata["finishReason"]:
        current.set_attribute("gen_ai.response.finish_reasons", [metadata["finishReason"]])
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return
    for group, key, attr in (
        ("prompt_tokens_details", "cached_tokens", "cache_read.input_tokens"),
        ("prompt_tokens_details", "cache_creation_tokens", "cache_write.input_tokens"),
        ("completion_tokens_details", "reasoning_tokens", "reasoning.output_tokens"),
    ):
        details = usage.get(group)
        value = details.get(key) if isinstance(details, dict) else None
        if type(value) is int and 0 <= value <= 1_000_000:
            current.set_attribute("gen_ai.usage." + attr, value)


def trace_post(function):
    @wraps(function)
    def wrapped(url, payload, stream=False, identity=None):
        # Streaming spans must be owned by the consumer, until the final chunk.
        if stream:
            return function(url, payload, stream=True)
        operation = "chat" if "messages" in payload else "text_completion"
        with inference_span(payload, operation) as current, observe_inference(payload, identity) as observation:
            capture = current is not None and _capture_content and current_capture() is not None
            if capture:
                messages = payload.get("messages")
                if messages is None and isinstance(payload.get("prompt"), str):
                    messages = [{"role": "user", "content": payload["prompt"]}]
                _set_messages(current, "gen_ai.input.messages", _text_messages(messages))
            response = function(url, payload, stream=False)
            inference_response(current, response, observation)
            if capture and isinstance(response, dict):
                _set_messages(current, "gen_ai.output.messages", _output_messages(response))
            return response
    return wrapped


def _text_messages(messages):
    if not isinstance(messages, list):
        return []
    result = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
            "system", "developer", "user", "assistant", "tool",
        ):
            return []
        content = message.get("content")
        if not isinstance(content, str) or message.get("tool_calls"):
            return []
        result.append({"role": message["role"], "parts": [{"type": "text", "content": content}]})
    return result


def _output_messages(response):
    choices = response.get("choices")
    if not isinstance(choices, list):
        return _text_messages([{"role": "assistant", "content": response.get("content")}])
    result = []
    for choice in choices:
        if not isinstance(choice, dict):
            return []
        message = choice.get("message", {"role": "assistant", "content": choice.get("text")})
        messages = _text_messages([message])
        if not messages:
            return []
        reason = choice.get("finish_reason")
        if reason in ("stop", "length", "tool_calls", "function_call", "content_filter"):
            messages[0]["finish_reason"] = reason
        result.extend(messages)
    return result


def _set_messages(current, key, messages):
    if not messages:
        return
    encoded = json.dumps(messages, ensure_ascii=True, separators=(",", ":"))
    if len(encoded) <= _MAX_CONTENT_BYTES:
        current.set_attribute(key, encoded)
