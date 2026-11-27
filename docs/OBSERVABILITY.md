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
not currently produce traces. Firmware capture, retransmissions, stage-latency
metrics and explicit archive spans are not yet instrumented.

## Token usage metrics

The receiver serves Prometheus metrics at `GET /metrics` on the health port
(8080). The `open-lexa` ServiceMonitor in `udp-receiver/deploy` (label
`release: monitoring`) makes kube-prometheus-stack scrape it every 30 s.

- `open_lexa_llm_tokens_total{api, model, endpoint, location, type}` counts
  tokens from the `usage` field of each response: `api="chat"` for Chat
  Completions tool calling and `api="transcription"` for
  token-billed STT (`gpt-*-transcribe`). Responses without `usage` add nothing. `type` is `input` or `output`; `endpoint` is the API
  host and `location` is `local` for in-cluster, LAN, tailnet (`*.ts.net`,
  100.64.0.0/10) or loopback hosts (hailo-llm, the local Whisper API),
  otherwise `cloud`. Truncated and filtered
  responses are counted because they are billed. These counters live in
  process memory and reset on restart, which `increase()` handles.
- `open_lexa_llm_tokens_period{period="day"|"month", type}` holds the cloud
  tokens used so far today and this month. A small ledger
  (`_metrics/llm_usage.json` on the archive share, 400 days of daily totals)
  keeps these values across restarts. It is written by a background thread every
  60 s and at shutdown, never from the request path. Day and month boundaries
  use `OPEN_LEXA_USAGE_TZ` (default `UTC`; the ConfigMap sets
  `Europe/Warsaw`). Up to 60 s of usage can be lost if the pod is killed
  without a clean shutdown.

### Device telemetry

The ESP32 sends an `OLT1` status datagram every 30 s (layout in
[UDP.md](UDP.md)). The receiver keeps the latest packet per device and serves
it on the same `/metrics`, labelled with `device` (the IPv4 the device reports):

- `open_lexa_device_up` – 1 if a packet arrived in the last 90 s; the device
  disappears from `/metrics` after an hour of silence.
- `open_lexa_device_last_seen_timestamp_seconds`, `open_lexa_device_uptime_seconds`
- `open_lexa_device_info{reset_reason}` – `esp_reset_reason()` of the current
  boot (`poweron`, `sw`, `panic`, `task_wdt`, `brownout`, …).
- `open_lexa_device_wifi_rssi_dbm`, `open_lexa_device_wifi_channel`
- `open_lexa_device_heap_free_bytes`, `open_lexa_device_heap_min_free_bytes`,
  `open_lexa_device_psram_free_bytes`, `open_lexa_device_audio_stack_free_bytes`
- Counters since device boot (`rate()`/`increase()` handle the reset on reboot):
  `open_lexa_device_wakes_total`, `open_lexa_device_uploads_total{result="ok"|"failed"}`,
  `open_lexa_device_no_speech_total`, `open_lexa_device_capture_errors_total`,
  `open_lexa_device_wifi_disconnects_total`
- `open_lexa_device_last_upload_seconds` – duration of the last recording upload.

After a receiver restart the values return with the next packet (≤ 30 s).

Not counted: OpenAI TTS for announcements (the response has no usage), the
admin's LLM connection test, and Whisper models billed by duration.

Prometheus in this cluster keeps 3 days of data (about 600 MB/day on a
10 GiB volume). Day and month totals on the dashboard therefore come from the
persisted gauges. `increase(...[30d])` over the counters would under-report.
To see monthly history on charts, raise
`prometheus.prometheusSpec.retention` and the volume in the homelab stack.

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
stage latencies other than tool selection have no p50/p95 panels yet. The token
section shows today's and this month's cloud tokens, day-to-date and
month-to-date curves, daily bars and tokens per API/model (see *Token usage
metrics*); it stays empty until a receiver image with `/metrics` is deployed.
The **Urządzenie ESP32** row shows whether the device is online, uptime, the
last reset reason, Wi-Fi RSSI, memory, activity counters and upload duration
(see *Device telemetry*).
This component does not modify application deployments.

The **Wybór narzędzia** section shows how an MCP tool is chosen (see
[HANDLERS.md](HANDLERS.md)). All panels are LogQL over receiver logs, so they
need the receiver image that logs `agent_decision`:

- p50/p95 decision time per path (`agent_decision source=` `fast` or `llm`), as
  a range summary and over time (`fast` = fixed phrase without a model call,
  always 0 ms);
- p50/p95 of the Chat Completions request itself (`llm_request`);
- share of decisions per path.

Sonos steps are logged as `sonos_step session=… step=… status=… duration_ms=…`:
`favorites`, `tunein_search`, `spotify_search`, `set_uri`, `play` (how long the
command waited for Play: `pending` = not answered within 0.5 s, the stream is
buffering), `play_ack` (when Sonos actually answered Play; `timeout`/`error` are
warnings), `first_playing` (transport reached PLAYING, or `stopped`/`timeout`),
and for queue playback `clear_queue`, `add_to_queue` and `play_from_queue`
(`source=spotify kind=track|album|playlist|artist` or `source=favorite`).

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
the part of the confirmation clip the tool waited for and the tool call. It
excludes archiving, confirmations played after the tool (stop, pause, volume,
next/previous), error announcements, recording on the ESP32 and transport before
the first packet. `announce_wait session=… tool=… order=before|overlap|after
duration_ms=…` shows how long that tool waited on its confirmation clip.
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
