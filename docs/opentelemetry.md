# Models OpenTelemetry

The Python dependency versions are pinned in `../requirements-telemetry.txt`.
The exporter is initialized independently inside each spawned handler process;
it is never inherited through a fork or used to determine result delivery.

Assignments restore the W3C trace context sent by Backend. The worker records
handler processing for every supported step kind, with any model call nested
inside it. Backend's committed execution events remain authoritative for
scheduling, attempts and terminal outcomes. The worker span measures local
processing, which can be shorter than the backend attempt.

The inference spans use [OpenTelemetry GenAI client conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-inference.md).
By default they carry metadata such as model, token usage and the completion
reason. Set `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_ONLY` to include
standard textual messages for supported non-streaming calls that also have an
explicit Documents evaluation capture grant. The existing evaluation evidence
export retains the authorized full exchanges.

The supervised and fallback llama-server launch paths remove all
`OTEL_EXPORTER_OTLP*` variables from the engine environment, preserving the
parent's configuration for future handler processes. Engine execution therefore
does not inherit exporter authentication headers or TLS credential paths.
