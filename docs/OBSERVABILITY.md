# Tracing Open Lexa

The shared monitoring stack is managed in `~/src/homelab/kubernetes/observability`.
The receiver and Whisper API enable asynchronous OTLP/HTTP tracing when
`OTEL_EXPORTER_OTLP_ENDPOINT` is set; without it tracing is disabled. The k3s
Deployments point to `http://alloy.monitoring.svc.cluster.local:4318`. The Alloy
Service load-balances across nodes; it does not guarantee a node-local agent.
Local runs remain unchanged unless the environment variable is set.

The receiver emits one `utterance` per accepted complete recording, with
`receive_audio`, `receiver_queue_wait`, `stt` and `llm` spans. Receive
and queue timestamps are derived from the receiver's monotonic clock and mapped
to wall time at worker start; they do not include capture or transport before
the first packet arrives. In dual mode `stt.local` and `stt.cloud` run in
parallel and retain their parent context. For the local HTTP backend, W3C trace
context crosses to `whisper.http`, `whisper.inference`,
`whisper.select_model` and `whisper.transcribe`; the Hailo calls still run on
their original single owner thread. The 32-bit session value is an attribute,
not a globally unique trace ID. Incomplete, rejected and dropped recordings do
not currently produce traces. Firmware capture, retransmissions, application
metrics, and explicit archive spans are not yet instrumented.

The `observability/` Kustomize component provisions the **Open Lexa — przegląd**
Grafana dashboard through the cluster's dashboard sidecar:

```sh
kubectl --context default apply -k observability
```

It shows Kubernetes availability, CPU, memory, throttling and Loki logs. An
errors and warnings section counts and lists ERROR/CRITICAL and WARNING lines
from all Open Lexa containers. The level is matched in the log text itself,
because Loki's `detected_level` stores Python ERROR lines as `unknown`. Its
Tempo panel displays traces from the instrumented receiver image;
stage latencies other than tool selection have no p50/p95 panels yet. This
component does not modify application deployments or require an image rebuild.

The **Wybór narzędzia: Chat Completions vs Decisions API** section compares the
two ways of choosing an MCP tool (see [HANDLERS.md](HANDLERS.md)). All panels are
LogQL over receiver logs, so they need the receiver image that logs
`agent_decision`:

- p50/p95 decision time per path (`agent_decision source=` `llm`, `decisions`,
  `decisions+extract`, `llm_fallback`), as a range summary and over time;
- p50/p95 of the individual API calls: `llm_request` (chat with every tool),
  `decision_request` (Decisions API) and `extract_request` (chat with one forced
  tool);
- share of decisions per path, fallbacks to chat (`decision_fallback`);
- Decisions confidence p10/p50 (`decision_result`) for tuning the threshold;
- in `shadow` mode: agreement rate, agreement over time and a log of
  disagreements (`decision_shadow`).

Percentiles from `quantile_over_time` are computed over individual log lines and
are noisy with few utterances; widen the time range for a stable comparison.

### End-to-end request timings

The dashboard also shows average, minimum and maximum **UDP → MCP** latency:
a summary for the last 24 hours and a seven-day chart with one sample per day.
Each chart point aggregates the preceding 24 hours (not browser-local calendar
days), attributed to the time the tool finishes. Loki aggregates individual
request samples across receivers, so the average is request-weighted and the
minimum/maximum are observed values, not histogram estimates.

The receiver logs `request_tool_total session=… tool=… status=… duration_ms=…`
using a monotonic clock, from the first accepted UDP packet until the MCP dispatch
returns. This includes UDP assembly/retries, queue wait, STT, tool discovery, LLM,
any pre-tool announcement and the tool call. It excludes archiving, post-tool
error announcements, recording on the ESP32 and transport before the first packet.
Completed dispatches of all statuses are included; empty transcripts, no-tool
decisions, pre-dispatch failures, dropped recordings and missing receive timestamps
produce no timing sample. Days without samples remain empty rather than zero.

**Roll out the updated receiver image as well as the dashboard** to collect these
timings. No Prometheus scrape configuration or OTLP tracing is required; the panels
use the existing Loki log pipeline. Earlier requests cannot be backfilled from
the existing worker-only `processing_total` records.

Log records generated inside an active span include `trace_id` and `span_id`.
Receiver logs also include the chosen `transcript`, MCP `mcp_call` with tool
name and arguments, and `mcp_result` with status and execution time. Each line
includes the recording `session` for correlation. Timing fields in milliseconds:
`stt_backend` for each local/cloud STT call, `stt_total` for the parallel STT
stage, `mcp_discovery`, `llm_request` for the model HTTP call alone,
`mcp_result` for tool execution, `agent_total` for discovery + LLM + tool, and
`processing_total` for the receiver worker (excluding reception and queue wait;
archive writing is asynchronous). Failures and a decision not to call a tool
are logged as well. Exceptions caught by STT, LLM, Sonos/Spotify and MCP are
logged with Python tracebacks and chained causes. A tool that returns `failed`
or `skipped` without raising logs its reason in `mcp_result`; there is no Python
traceback unless an exception was raised locally (remote MCP errors may only
provide a message). In Grafana Explore, use
`{namespace="open-lexa", container="receiver"}` and filter by `session=`.

These logs contain transcripts and tool arguments and may contain personal data.
Keys such as `password`, `token`, `api_key` and `secret` are masked recursively
in logged tool arguments, but values under other names and service errors may
still contain sensitive information. Protect access to Grafana/Loki and apply
an appropriate retention and privacy policy. Never put
session or trace IDs in metric labels. Trace payloads contain no audio, token or
transcript, but existing exception messages may contain service error details.
Telemetry export uses a bounded background batch processor and a short request
timeout; observability outages must not stop command handling. Verify on the
target cluster after deploying new images: send a test WAV and inspect a trace in
Grafana Explore. A Tempo trace alone does not establish end-user latency before
the first packet or audible Sonos playback completion.
