"""Prometheus metrics for tokens billed by model APIs (LLM tool calls, cloud STT).

Two views of the same numbers:

* ``open_lexa_llm_tokens_total`` – process-local counters for ``rate()`` and
  ``increase()``. They reset on restart, which Prometheus handles, and are
  never restored from disk (a restored value that lags the last scrape would
  look like a reset and be counted twice).
* ``open_lexa_llm_tokens_period{period="day"|"month"}`` – day-to-date and
  month-to-date totals from a small ledger persisted to the archive store.
  They survive restarts and do not depend on Prometheus retention, which is
  too short in this cluster for ``increase(...[30d])``.

Labels are low-cardinality only: API, model, endpoint host, cloud/local and
token type. The persisted ledger counts cloud endpoints only.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, generate_latest, Histogram
from prometheus_client.core import GaugeMetricFamily


LOG = logging.getLogger('open_lexa.metrics')
USAGE_PATH = '_metrics/llm_usage.json'
TYPES = ('input', 'output')
KEEP_DAYS = 400

TOKENS = Counter('open_lexa_llm_tokens', 'Tokens reported in model API responses',
                 ['api', 'model', 'endpoint', 'location', 'type'])
SONOS_STEP_SECONDS = Histogram(
    'open_lexa_sonos_step_duration_seconds',          # prefix + base unit (Lesson 1)
    'Duration of one Sonos command step',
    ['step', 'status'],                                # bounded: ~10 steps × ok/error
    buckets=(.05, .1, .25, .5, 1, 2.5, 5, 10, 20),     # +Inf is added automatically
)


def endpoint_host(url) -> str:
    """Host of an API base URL; the OpenAI SDK default when none is set."""
    if url is None:
        return 'api.openai.com'
    return urlsplit(str(url)).hostname or 'unknown'


def is_local(host: str) -> bool:
    """In-cluster, LAN, tailnet or loopback endpoints (hailo-llm, the local Whisper API)."""
    if not host or host == 'unknown':
        return False
    if host == 'localhost' or '.' not in host or host.endswith(('.local', '.lan', '.svc', '.internal', '.ts.net')) \
            or '.svc.' in host:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return not address.is_global  # also Tailscale's 100.64.0.0/10


def _tokens(usage, *names) -> int:
    for name in names:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            return int(value)
    return 0


def record_usage(api: str, model: str, endpoint: str, usage) -> None:
    """Count tokens from a response's ``usage``; never raises.

    Chat Completions reports ``prompt_tokens``/``completion_tokens``, token-billed
    transcription ``input_tokens``/``output_tokens``. Duration-billed responses
    and servers without ``usage`` add nothing.
    """
    if usage is None:
        return
    try:
        counts = {'input': _tokens(usage, 'prompt_tokens', 'input_tokens'),
                  'output': _tokens(usage, 'completion_tokens', 'output_tokens')}
        if not any(counts.values()):
            return
        endpoint = endpoint or 'unknown'
        local = is_local(endpoint)
        for kind, count in counts.items():
            TOKENS.labels(api, model or 'unknown', endpoint,
                          'local' if local else 'cloud', kind).inc(count)
        if not local:
            LEDGER.add(counts)
    except Exception:
        LOG.warning('token usage not recorded api=%s model=%s', api, model, exc_info=True)


class UsageLedger:
    """Daily token totals by type, persisted off the hot path.

    The store may be SMB, which can hang, so ``add`` only touches memory; a
    background thread loads the saved ledger once and then writes it back when
    it changed. Until the load succeeds nothing is written, so a share that is
    briefly unavailable cannot overwrite the history with a partial ledger.
    """

    def __init__(self, tz: str = 'UTC', clock=time.time):
        self._lock = threading.Lock()
        self._days: dict[str, dict[str, int]] = {}
        self._clock = clock
        self._store = None
        self._loaded = False
        self._dirty = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.set_timezone(tz)

    def set_timezone(self, tz: str) -> None:
        try:
            self._tz = ZoneInfo(tz or 'UTC')
        except (ZoneInfoNotFoundError, ValueError):
            LOG.warning('Unknown OPEN_LEXA_USAGE_TZ %r; using UTC', tz)
            self._tz = timezone.utc

    def _day(self) -> str:
        return datetime.fromtimestamp(self._clock(), self._tz).strftime('%Y-%m-%d')

    def add(self, counts: dict[str, int]) -> None:
        day = self._day()
        with self._lock:
            bucket = self._days.setdefault(day, {})
            for kind, count in counts.items():
                bucket[kind] = bucket.get(kind, 0) + int(count)
            self._dirty = True

    def totals(self) -> dict[str, dict[str, int]]:
        """``{'day': {type: n}, 'month': {type: n}}`` for the current local day/month."""
        day = self._day()
        month = day[:7]
        result = {'day': dict.fromkeys(TYPES, 0), 'month': dict.fromkeys(TYPES, 0)}
        with self._lock:
            for key, bucket in self._days.items():
                for kind in TYPES:
                    if key == day:
                        result['day'][kind] += bucket.get(kind, 0)
                    if key[:7] == month:
                        result['month'][kind] += bucket.get(kind, 0)
        return result

    def load(self) -> bool:
        """Merge the saved ledger into memory; False if the store failed."""
        if self._store is None or self._loaded:
            return True
        try:
            saved = json.loads(self._store.read(USAGE_PATH)).get('days', {})
        except Exception as exc:
            from .store import missing  # store imports stt, which imports this module
            if not missing(exc):
                LOG.warning('Token usage ledger not loaded: %s', exc)
                return False
            saved = {}
        with self._lock:
            for day, bucket in saved.items():
                if not isinstance(bucket, dict):
                    continue
                merged = self._days.setdefault(str(day), {})
                for kind in TYPES:
                    value = bucket.get(kind)
                    if isinstance(value, int) and value >= 0:
                        merged[kind] = merged.get(kind, 0) + value
            self._loaded = True
            self._dirty = self._dirty or bool(saved)
        return True

    def flush(self) -> None:
        if self._store is None or not self.load():
            return
        with self._lock:
            if not self._dirty:
                return
            for day in sorted(self._days)[:-KEEP_DAYS]:
                del self._days[day]
            data = json.dumps({'days': self._days}, sort_keys=True).encode()
            self._dirty = False
        try:
            self._store.write_atomic(USAGE_PATH, data)
        except Exception as exc:
            with self._lock:
                self._dirty = True
            LOG.warning('Token usage ledger not saved: %s', exc)

    def start(self, store, interval: float = 60.0) -> None:
        self._store = store

        def run():
            self.load()
            while not self._stop.wait(interval):
                self.flush()
            self.flush()  # final write stays on this thread: SMB can block

        self._thread = threading.Thread(target=run, name='usage-ledger', daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Ask the thread for a final flush; never block shutdown longer than ``timeout``."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                LOG.warning('Token usage ledger still saving at shutdown; giving up')
            self._thread = None


class _PeriodCollector:
    def collect(self):
        family = GaugeMetricFamily(
            'open_lexa_llm_tokens_period',
            'Cloud API tokens used so far in the current day/month '
            '(OPEN_LEXA_USAGE_TZ), persisted across restarts',
            labels=['period', 'type'])
        for period, counts in LEDGER.totals().items():
            for kind, value in counts.items():
                family.add_metric([period, kind], value)
        yield family


LEDGER = UsageLedger(os.environ.get('OPEN_LEXA_USAGE_TZ', 'UTC'))
REGISTRY.register(_PeriodCollector())


def exposition() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
