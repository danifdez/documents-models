"""OpenTelemetry for worker assignments and model calls."""
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import logging
import os
import re
from threading import RLock
from urllib.parse import urlsplit
from lib.execution.inference_capture import (
    observe_inference, response_metadata, update_observation,
)

_provider = None
_initialized = False
_capture_content = False
_experiment_providers = {}
_provider_lock = RLock()
_exporter_config = {}
_experiment_id = ContextVar("documents_experiment_id", default=None)
_MAX_CONTENT_BYTES = 64 * 1024
_execution_ids = ContextVar("documents_execution_ids", default=None)
_inference_role = ContextVar("documents_inference_role", default=None)
_parent = re.compile(r"00-(?!0{32}-)[0-9a-f]{32}-(?!0{16}-)[0-9a-f]{16}-0[01]\Z")


def safe_trace_context(value):
    parent = value.get("traceparent") if isinstance(value, dict) else None
    if not isinstance(parent, str) or not _parent.fullmatch(parent):
        return {}
    result = {"traceparent": parent}
    experiment = value.get("experimentId")
    if isinstance(experiment, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,128}", experiment):
        result["experimentId"] = experiment
    return result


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


def _content_capture_enabled(simple_config):
    capture_mode = os.getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT")
    if capture_mode is None:
        capture_mode = os.getenv("OTEL_CAPTURE_CONTENT", "NO_CONTENT")
    return simple_config or capture_mode.upper() in {
        "SPAN_ONLY", "SPAN_AND_EVENT",
    }


def _read_exporter_config(endpoint, simple_config, compression_type):
    # Respect SDK timeout configuration; a slow acknowledgement must not
    # inherit the former three-second request/flush cutoff.
    headers = None
    if simple_config and not (os.getenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS") or os.getenv("OTEL_EXPORTER_OTLP_HEADERS")):
        headers = {"x-mlflow-experiment-id": "0"}
    from opentelemetry.util.re import parse_env_headers
    raw_headers = os.getenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS") or os.getenv("OTEL_EXPORTER_OTLP_HEADERS") or ""
    parsed_headers = parse_env_headers(raw_headers, liberal=True) if raw_headers else {}
    if headers:
        parsed_headers.update(headers)
    def env_setting(name):
        return os.getenv("OTEL_EXPORTER_OTLP_TRACES_" + name) or os.getenv("OTEL_EXPORTER_OTLP_" + name)
    exporter_config = {
        "endpoint": endpoint,
        "headers": parsed_headers,
        "certificate_file": env_setting("CERTIFICATE"),
        "client_key_file": env_setting("CLIENT_KEY"),
        "client_certificate_file": env_setting("CLIENT_CERTIFICATE"),
        "timeout": float(env_setting("TIMEOUT")) if env_setting("TIMEOUT") else None,
        "compression": compression_type(env_setting("COMPRESSION")) if env_setting("COMPRESSION") else None,
    }
    return headers, exporter_config


def _initialize():
    global _provider, _initialized, _capture_content, _experiment_providers, _exporter_config
    if _initialized:
        return _provider
    _initialized = True
    if os.environ.get("TELEMETRY") == "false":
        return None
    simple_config = os.environ.get("TELEMETRY") == "true"
    endpoint = os.environ.get("TELEMETRY_URL") if simple_config else os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    base = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if (not simple_config and os.environ.get("OTEL_SDK_DISABLED") == "true") or not (endpoint or (base and not simple_config)):
        return None
    endpoint = endpoint or base.rstrip("/") + "/v1/traces"
    protocol = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf"))
    if not safe_endpoint(endpoint) or (not simple_config and protocol != "http/protobuf"):
        logging.getLogger(__name__).warning("OpenTelemetry disabled: invalid endpoint or protocol")
        return None
    _capture_content = _content_capture_enabled(simple_config)
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider, SpanLimits
        from opentelemetry.sdk.trace.sampling import ParentBased, ALWAYS_ON
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter, Compression
        _experiment_providers = {}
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
        headers, _exporter_config = _read_exporter_config(endpoint, simple_config, Compression)
        _provider.add_span_processor(BatchSpanProcessor(
            OTLPSpanExporter(endpoint=endpoint, headers=headers), max_queue_size=512,
            max_export_batch_size=64, schedule_delay_millis=1000,
        ))
        atexit.register(shutdown)
    except Exception:
        # Configuration/dependency failures must not break product execution or
        # expose endpoint credentials in a diagnostic exception.
        logging.getLogger(__name__).warning("OpenTelemetry could not be initialized")
        _provider = None
    return _provider


def provider_for_experiment(experiment):
    with _provider_lock:
        return _provider_for_experiment(experiment)


def _provider_for_experiment(experiment):
    if not experiment or not _exporter_config:
        return _provider
    if experiment not in _experiment_providers:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider, SpanLimits
        from opentelemetry.sdk.trace.sampling import ParentBased, ALWAYS_ON
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        config = dict(_exporter_config)
        config["headers"] = {key: value for key, value in config["headers"].items()
                             if key.lower() != "x-mlflow-experiment-id"}
        config["headers"]["x-mlflow-experiment-id"] = experiment
        provider = TracerProvider(
            resource=Resource({"service.name": "documents-models"}),
            sampler=ParentBased(ALWAYS_ON),
            span_limits=SpanLimits(max_attributes=32, max_attribute_length=_MAX_CONTENT_BYTES if _capture_content else 160,
                                   max_events=0, max_links=0),
            shutdown_on_exit=False,
        )
        provider.add_span_processor(BatchSpanProcessor(
            OTLPSpanExporter(**config), max_queue_size=512, max_export_batch_size=64, schedule_delay_millis=1000,
        ))
        _experiment_providers[experiment] = provider
    return _experiment_providers[experiment]


def shutdown():
    global _provider
    with _provider_lock:
        providers = list(_experiment_providers.values())
        if _provider is not None:
            providers.insert(0, _provider)
        _provider = None
        _experiment_providers.clear()
    for provider in providers:
        provider.shutdown()


def flush():
    with _provider_lock:
        providers = list(_experiment_providers.values())
        if _provider is not None:
            providers.insert(0, _provider)
    logger = logging.getLogger(__name__)
    for provider in providers:
        try:
            if not provider.force_flush():
                logger.warning("OpenTelemetry span flush timed out")
        except Exception:
            logger.warning("OpenTelemetry span flush failed")


@contextmanager
def span(name, carrier=None, attributes=None, kind=None):
    provider = initialize()
    if provider is not None:
        provider = provider_for_experiment(_experiment_id.get())
    if provider is None:
        yield None
        return
    from opentelemetry.trace import Status, StatusCode, SpanKind, get_current_span
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    from opentelemetry.context import Context
    parent = None if carrier is None else TraceContextTextMapPropagator().extract(safe_trace_context(carrier), context=Context())
    span_attributes = dict(attributes or {})
    is_root = not get_current_span(parent).get_span_context().is_valid
    for attribute, variable in (("git.branch", "TRAINER_GIT_BRANCH"), ("git.commit", "TRAINER_GIT_COMMIT")):
        if value := os.getenv(variable):
            span_attributes[attribute] = value
            if is_root:
                span_attributes[f"mlflow.traceTag.{attribute}"] = value
    with provider.get_tracer("documents-models").start_as_current_span(
        name, context=parent, attributes=span_attributes,
        kind=SpanKind.INTERNAL if kind is None else kind,
        record_exception=False, set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except BaseException:
            current.set_status(Status(StatusCode.ERROR))
            raise


def _assignment_span_details(work, ids, step_kind):
    attrs = {**ids, "execution.step.kind": step_kind}
    name = "Process step"
    task_type = work.get("taskType")
    if isinstance(task_type, str) and re.fullmatch(r"[a-z][a-z0-9._-]{0,79}", task_type):
        attrs["execution.step.task_type"] = task_type
        name = task_type
    span_name = work.get("spanName")
    if isinstance(span_name, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9 ._-]{0,79}", span_name):
        name = span_name
    return name, attrs


def _record_assignment_status(current, result):
    status = result.get("status") if isinstance(result, dict) else None
    if current is not None and status in ("succeeded", "failed", "cancelled"):
        current.set_attribute("execution.status", status)
        if status == "failed":
            from opentelemetry.trace import Status, StatusCode
            current.set_status(Status(StatusCode.ERROR))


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
        experiment_token = _experiment_id.set(carrier.get("experimentId"))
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
            name, attrs = _assignment_span_details(work, ids, step_kind)
            with span(name, attributes=attrs, kind=SpanKind.CONSUMER) as current:
                result = function(assignment, *args, **kwargs)
                _record_assignment_status(current, result)
                return result
        finally:
            _execution_ids.reset(ids_token)
            _experiment_id.reset(experiment_token)
            detach(token)
            # The worker may be stopped as soon as its result is delivered.
            # Flush ended spans before returning the assignment outcome.
            flush()
    return wrapped


@contextmanager
def inference_role(role):
    token = _inference_role.set(role)
    try:
        yield
    finally:
        _inference_role.reset(token)


def _add_inference_request_attributes(attrs, payload):
    for key, attr in (
        ("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
        ("max_tokens", "max_tokens"), ("n_predict", "max_tokens"),
        ("frequency_penalty", "frequency_penalty"), ("presence_penalty", "presence_penalty"),
        ("seed", "seed"),
    ):
        value = payload.get(key)
        limit = 2_147_483_647 if key == "seed" else 1_000_000
        if type(value) in (int, float) and -1 <= value <= limit:
            attrs["gen_ai.request." + attr] = value
    if isinstance(payload.get("stream"), bool):
        attrs["gen_ai.request.stream"] = payload["stream"]
    response_format = payload.get("response_format")
    if isinstance(response_format, dict):
        output_type = response_format.get("type")
        if output_type in ("text", "json_object", "json_schema"):
            attrs["gen_ai.output.type"] = "text" if output_type == "text" else "json"


@contextmanager
def inference_span(payload, operation="chat", *, provider="llama.cpp", local=False):
    if initialize() is None:
        yield None
        return
    from opentelemetry.trace import SpanKind

    attrs = {**(_execution_ids.get() or {}), "gen_ai.operation.name": operation, "gen_ai.provider.name": provider}
    if role := _inference_role.get():
        attrs["execution.inference.role"] = role
    model = payload.get("model")
    if isinstance(model, str) and re.fullmatch(r"[\w./:-]{1,160}", model, flags=re.ASCII):
        attrs["gen_ai.request.model"] = model
    _add_inference_request_attributes(attrs, payload)
    with span(f"{operation} {model}" if "gen_ai.request.model" in attrs else operation,
              attributes=attrs, kind=SpanKind.INTERNAL if local else SpanKind.CLIENT) as current:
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
    _set_inference_usage_details(current, response)


def _set_inference_usage_details(current, response):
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
            capture = current is not None and _capture_content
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


def capture_input_messages(current, payload):
    if current is not None and _capture_content:
        _set_messages(current, "gen_ai.input.messages", _text_messages(payload.get("messages")))


def captures_inference_content(current):
    return current is not None and _capture_content


def capture_output_messages(current, text):
    if current is not None and _capture_content and text:
        texts = [text] if isinstance(text, str) else text
        _set_messages(current, "gen_ai.output.messages", _text_messages([
            {"role": "assistant", "content": value} for value in texts
        ]))
