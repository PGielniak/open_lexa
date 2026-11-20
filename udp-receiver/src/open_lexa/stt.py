"""Pluggable speech-to-text backends.

The UDP receiver only depends on the small :class:`Transcriber` protocol below.
The backend is selected at runtime so the UDP receiver can run against OpenAI
in the cloud, any OpenAI-compatible HTTP transcription API (such as the
in-cluster Hailo Whisper API in ``whisper-api/``), or both at once.

``DualTranscriber`` always calls a local Whisper endpoint and a cloud
``gpt-transcribe`` endpoint. The cloud transcript is preferred for command
handling and is saved as the automatically "correct" transcript in the admin
UI. The receiver does not wait for both: it continues as soon as the cloud
result is in (or, when local finishes first, after a short grace period). The
slower backend keeps running and its transcript still reaches the archive if
it finishes before the archive write; otherwise it is recorded as ``pending``.

Tuning (environment, all optional):

``OPENAI_STT_TIMEOUT_SECONDS`` (default 6) / ``OPENAI_STT_MAX_RETRIES`` (1)
    Request timeout and retries of the cloud client. Kept short because a hung
    connection otherwise stalls a voice command for ``timeout * (retries+1)``.
``STT_DUAL_GRACE_SECONDS`` (default 1.5)
    How long dual mode waits for the cloud result after local succeeded.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
import logging
import os
import time
from typing import Mapping, Protocol
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.propagate import inject

from .audio import wav_bytes
from .metrics import endpoint_host, record_usage

LOG = logging.getLogger('open_lexa.stt')
TRACER = trace.get_tracer('open_lexa.stt')

BACKENDS = ('dual', 'openai', 'http', 'local', 'openai-compatible')

# Realtime path: a voice command must not hang on a stalled cloud connection.
DEFAULT_CLOUD_TIMEOUT = 6.0
DEFAULT_CLOUD_MAX_RETRIES = 1
# The in-cluster Whisper keeps the previous generous limits (long audio on Hailo).
DEFAULT_HTTP_TIMEOUT = 45.0
DEFAULT_HTTP_MAX_RETRIES = 2
# Wait this long for the preferred (cloud) result once local has succeeded.
DEFAULT_DUAL_GRACE = 1.5


class ConfigError(ValueError):
    """Raised when a backend is selected without its required configuration."""


@dataclass(slots=True)
class TranscriptResult:
    """One backend's attempt at a recording.

    ``role`` is ``local`` or ``cloud`` for the dual backend and ``None`` for a
    single backend. ``text`` is ``None`` only when the backend failed; a
    successful empty transcription is stored as an empty string.
    """

    text: str | None
    backend: str
    model: str | None = None
    role: str | None = None
    error: str | None = None
    latency_ms: int | None = None
    #: True when the result arrived after the dual backend had already decided.
    late: bool = False
    #: Set while the backend is still running in the background (see ``settled``).
    future: Future | None = field(default=None, repr=False, compare=False)

    @property
    def pending(self) -> bool:
        return self.future is not None

    @property
    def status(self) -> str:
        """``ok``, ``failed`` or ``pending`` (still running when the result was chosen)."""
        if self.pending:
            return 'pending'
        return 'failed' if self.error else 'ok'

    def settled(self) -> 'TranscriptResult':
        """The finished result when a pending backend has completed meanwhile."""
        if self.future is None or not self.future.done():
            return self
        try:
            result = self.future.result()
        except Exception as exc:  # executor failure, not a backend failure
            result = TranscriptResult(None, self.backend, self.model, self.role, str(exc))
        return replace(result, late=True, future=None)

    def as_dict(self) -> dict:
        data: dict = {'backend': self.backend, 'text': self.text}
        for key in ('model', 'error', 'latency_ms'):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        if self.pending:
            data['status'] = 'pending'
        if self.late:
            data['late'] = True
        return data


class Transcriber(Protocol):
    """Minimal interface the receiver's worker thread needs."""

    name: str

    def warmup(self) -> None:
        """Load models or validate the remote endpoint before the first job."""

    def transcribe(self, pcm: bytes, language: str) -> str:
        """Return the transcript for mono PCM16LE/16 kHz audio."""

    def close(self) -> None:
        """Release any model/device resources. May be called more than once."""


class OpenAITranscriber:
    """OpenAI Audio Transcriptions (or any OpenAI-compatible endpoint)."""

    name = 'openai'

    def __init__(self, model: str, *, api_key: str | None = None,
                 base_url: str | None = None, client=None,
                 timeout: float = DEFAULT_CLOUD_TIMEOUT,
                 max_retries: int = DEFAULT_CLOUD_MAX_RETRIES):
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        if client is None:
            from openai import OpenAI

            kwargs: dict = {'timeout': timeout, 'max_retries': max_retries}
            if api_key:
                kwargs['api_key'] = api_key
            if base_url:
                kwargs['base_url'] = base_url
            client = OpenAI(**kwargs)
        self._client = client

    def warmup(self) -> None:
        # The OpenAI client is lazy; a real request happens with the first job.
        pass

    def transcribe(self, pcm: bytes, language: str) -> str:
        kwargs = {
            'model': self.model,
            'file': ('command.wav', wav_bytes(pcm), 'audio/wav'),
            'response_format': 'json',
        }
        if language and language != 'auto':
            # gpt-transcribe uses the newer `languages` list; classic Whisper
            # models on the same API still use the singular `language` field.
            if self.model.startswith('gpt-transcribe'):
                kwargs['extra_body'] = {'languages': [language]}
            else:
                kwargs['language'] = language
        if self.name == 'http':
            headers: dict[str, str] = {}
            inject(headers)
            if headers:
                kwargs['extra_headers'] = headers
        response = self._client.audio.transcriptions.create(**kwargs)
        # Token-billed models (gpt-*-transcribe) report usage; Whisper reports seconds.
        record_usage('transcription', self.model,
                     endpoint_host(getattr(self._client, 'base_url', None)),
                     getattr(response, 'usage', None))
        return response.text.strip()

    def transcribe_all(self, pcm: bytes, language: str) -> list[TranscriptResult]:
        """Call the backend and keep a failure as data instead of an exception."""
        started = time.monotonic()
        try:
            text = self.transcribe(pcm, language)
        except Exception as exc:
            LOG.exception('stt_backend_error backend=%s model=%s', self.name, self.model)
            return [TranscriptResult(None, self.name, self.model, error=str(exc),
                                     latency_ms=round((time.monotonic() - started) * 1000))]
        return [TranscriptResult(text, self.name, self.model,
                                 latency_ms=round((time.monotonic() - started) * 1000))]

    def close(self) -> None:
        close = getattr(self._client, 'close', None)
        if close is not None:
            close()


class OpenAICompatibleTranscriber(OpenAITranscriber):
    """An OpenAI-compatible transcription server, local or cloud-hosted."""

    name = 'http'

    def __init__(self, base_url: str, model: str, api_key: str = 'not-needed', *,
                 timeout: float = DEFAULT_HTTP_TIMEOUT,
                 max_retries: int = DEFAULT_HTTP_MAX_RETRIES):
        super().__init__(model, api_key=api_key, base_url=base_url,
                         timeout=timeout, max_retries=max_retries)


# Kept as a public alias for existing callers and configuration documentation.
LocalOpenAITranscriber = OpenAICompatibleTranscriber


class DualTranscriber:
    """Run the local Whisper API and the cloud GPT transcription in parallel.

    The cloud transcript wins when it is non-empty; the local one is used as a
    fallback. One failing backend never discards the other one's transcript.

    ``transcribe_all`` returns as soon as the outcome is known:

    * cloud succeeds with text -> return at once (local may still be pending);
    * local succeeds first -> wait at most ``grace`` seconds more for cloud,
      then use local and leave cloud pending;
    * a backend fails or cloud is empty -> wait for the other one.

    A pending result keeps running in the background; :func:`transcripts_meta`
    picks it up if it has finished by the time the archive is written.
    """

    name = 'dual'

    def __init__(self, local: Transcriber, cloud: Transcriber, *,
                 grace: float = DEFAULT_DUAL_GRACE):
        self.local = local
        self.cloud = cloud
        self.grace = grace
        # More than two workers: a backend still finishing in the background
        # must not delay the next recording's requests.
        self._executor = ThreadPoolExecutor(max_workers=6, thread_name_prefix='stt-dual')

    def warmup(self) -> None:
        failures = []
        for transcriber in (self.local, self.cloud):
            try:
                transcriber.warmup()
            except Exception as exc:  # keep the working backend
                failures.append(f'{transcriber.name}: {exc}')
                LOG.warning('Dual STT backend %s failed to warm up: %s', transcriber.name, exc)
        if len(failures) == 2:
            raise RuntimeError('; '.join(failures))

    def _run(self, role: str, transcriber: Transcriber, pcm: bytes, language: str) -> TranscriptResult:
        started = time.monotonic()
        try:
            text = transcriber.transcribe(pcm, language)
        except Exception as exc:
            LOG.exception('stt_backend_error role=%s backend=%s model=%s', role,
                          transcriber.name, getattr(transcriber, 'model', None))
            return TranscriptResult(None, transcriber.name, getattr(transcriber, 'model', None), role,
                                    str(exc), round((time.monotonic() - started) * 1000))
        return TranscriptResult(text, transcriber.name, getattr(transcriber, 'model', None), role,
                                latency_ms=round((time.monotonic() - started) * 1000))

    def _run_traced(self, ctx, role, transcriber, pcm, language):
        token = otel_context.attach(ctx)
        try:
            with TRACER.start_as_current_span('stt.' + role):
                return self._run(role, transcriber, pcm, language)
        finally:
            otel_context.detach(token)

    @staticmethod
    def _outcome(future: Future, role: str) -> TranscriptResult:
        try:
            return future.result()
        except Exception as exc:  # executor failure, not a backend failure
            return TranscriptResult(None, 'dual', role=role, error=str(exc))

    @staticmethod
    def _log_late(role: str, future: Future) -> None:
        result = DualTranscriber._outcome(future, role)
        LOG.info('stt_backend_late role=%s backend=%s model=%s status=%s duration_ms=%s',
                 role, result.backend, result.model or '-', result.status,
                 result.latency_ms if result.latency_ms is not None else '-')

    def transcribe_all(self, pcm: bytes, language: str) -> list[TranscriptResult]:
        ctx = otel_context.get_current()
        futures = {
            role: self._executor.submit(self._run_traced, ctx, role, transcriber, pcm, language)
            for role, transcriber in (('local', self.local), ('cloud', self.cloud))
        }
        local_f, cloud_f = futures['local'], futures['cloud']
        deadline: float | None = None
        while True:
            if cloud_f.done():
                if self._outcome(cloud_f, 'cloud').text or local_f.done():
                    break  # preferred result is in, or nothing left to wait for
                deadline = None  # cloud failed or empty: wait for local
            elif local_f.done():
                if self._outcome(local_f, 'local').error is not None:
                    deadline = None  # local failed: cloud is the only option, wait for it
                else:
                    if deadline is None:
                        deadline = time.monotonic() + self.grace
                    if time.monotonic() >= deadline:
                        break  # grace over: use local, leave cloud running
            timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            wait([f for f in (local_f, cloud_f) if not f.done()],
                 timeout=timeout, return_when=FIRST_COMPLETED)

        results = []
        for role, transcriber in (('local', self.local), ('cloud', self.cloud)):
            future = futures[role]
            if future.done():
                results.append(self._outcome(future, role))
            else:
                future.add_done_callback(lambda f, role=role: self._log_late(role, f))
                results.append(TranscriptResult(None, transcriber.name,
                                                getattr(transcriber, 'model', None), role,
                                                future=future))
        return results

    def transcribe(self, pcm: bytes, language: str) -> str:
        results = self.transcribe_all(pcm, language)
        chosen = preferred_result(results)
        if chosen is None:
            raise RuntimeError(format_errors(results) or 'STT returned no transcript')
        return chosen.text or ''

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        for transcriber in (self.local, self.cloud):
            try:
                transcriber.close()
            except Exception:
                LOG.exception('Closing %s failed', transcriber.name)


def transcribe_all(transcriber: Transcriber, pcm: bytes, language: str) -> list[TranscriptResult]:
    """Return all backend results, also for simple test/legacy transcribers."""
    method = getattr(transcriber, 'transcribe_all', None)
    if method is not None:
        return method(pcm, language)
    started = time.monotonic()
    try:
        text = transcriber.transcribe(pcm, language)
    except Exception as exc:
        LOG.exception('stt_backend_error backend=%s model=%s', transcriber.name,
                      getattr(transcriber, 'model', None))
        return [TranscriptResult(None, transcriber.name, getattr(transcriber, 'model', None),
                                 error=str(exc), latency_ms=round((time.monotonic() - started) * 1000))]
    return [TranscriptResult(text, transcriber.name, getattr(transcriber, 'model', None),
                             latency_ms=round((time.monotonic() - started) * 1000))]


def preferred_result(results: list[TranscriptResult]) -> TranscriptResult | None:
    """Cloud first, then local, then any non-empty text.

    An empty transcript is still a successful result (it triggers the receiver's
    default reply), so a successful empty result beats a failed one.
    """
    for role in ('cloud', 'local'):
        for result in results:
            if result.role == role and result.text:
                return result
    for role in ('cloud', 'local'):
        for result in results:
            if result.role == role and result.text is not None and result.error is None:
                return result
    for result in results:
        if result.text:
            return result
    for result in results:
        if result.text is not None and result.error is None:
            return result
    return None


def format_errors(results: list[TranscriptResult]) -> str:
    errors = [result for result in results if result.error]
    if not errors:
        return ''
    if len(errors) == 1:
        return errors[0].error or ''
    return '; '.join(f'{result.role or result.backend}: {result.error}' for result in errors)


def transcripts_meta(results: list[TranscriptResult]) -> dict:
    """JSON-ready map used in the archive sidecar (``local``/``cloud`` keys)."""
    results = [result.settled() for result in results]
    return {(result.role or result.backend): result.as_dict() for result in results}


def _env_number(env: Mapping[str, str], name: str, default, cast=float):
    """Tuning knob from ``env``, then the process environment (settings-file mode
    passes only endpoint keys), else ``default``. Invalid values are ignored."""
    raw = env.get(name) or os.environ.get(name)
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError:
        LOG.warning('Ignoring invalid %s=%r; using %s', name, raw, default)
        return default
    return value if value >= 0 else default


def _cloud_limits(env: Mapping[str, str]) -> dict:
    return {
        'timeout': _env_number(env, 'OPENAI_STT_TIMEOUT_SECONDS', DEFAULT_CLOUD_TIMEOUT),
        'max_retries': _env_number(env, 'OPENAI_STT_MAX_RETRIES', DEFAULT_CLOUD_MAX_RETRIES, int),
    }


def default_backend(env: Mapping[str, str]) -> str:
    """Dual when both endpoints are configured, otherwise the legacy cloud mode."""
    explicit = (env.get('STT_BACKEND') or '').strip()
    if explicit:
        return explicit
    if (env.get('STT_HTTP_URL') or env.get('STT_LOCAL_URL')) and env.get('OPENAI_API_KEY'):
        return 'dual'
    return 'openai'


def create_transcriber(backend: str | None = None, *, model: str | None = None,
                       env: Mapping[str, str] | None = None) -> Transcriber:
    """Build a backend from ``STT_BACKEND`` and the matching environment vars.

    Supported values: ``dual``, ``openai`` and ``http`` (also ``local`` or
    ``openai-compatible``). Without an explicit ``STT_BACKEND``, ``dual`` is
    selected when both a local URL and an OpenAI key are present; otherwise the
    legacy ``openai`` backend is kept. ``dual`` reads the local endpoint from
    ``STT_HTTP_URL``/``STT_HTTP_MODEL`` and the cloud one from
    ``OPENAI_API_KEY``/``OPENAI_STT_MODEL`` (optionally ``OPENAI_BASE_URL``);
    ``--model`` overrides the cloud model.
    """
    env = os.environ if env is None else env
    selected = (backend or default_backend(env)).strip().lower()

    if selected == 'dual':
        local_url = env.get('STT_HTTP_URL') or env.get('STT_LOCAL_URL')
        if not local_url:
            raise ConfigError('STT_HTTP_URL is required for STT_BACKEND=dual')
        api_key = env.get('OPENAI_API_KEY')
        if not api_key:
            raise ConfigError('OPENAI_API_KEY is required for STT_BACKEND=dual')
        local = OpenAICompatibleTranscriber(
            local_url,
            env.get('STT_HTTP_MODEL') or env.get('STT_LOCAL_MODEL', 'whisper-1'),
            api_key=env.get('STT_HTTP_API_KEY') or 'not-needed',
        )
        cloud = OpenAITranscriber(
            model or env.get('OPENAI_STT_MODEL', 'gpt-transcribe'),
            api_key=api_key,
            base_url=env.get('OPENAI_BASE_URL') or None,
            **_cloud_limits(env),
        )
        return DualTranscriber(local, cloud,
                               grace=_env_number(env, 'STT_DUAL_GRACE_SECONDS', DEFAULT_DUAL_GRACE))

    if selected == 'openai':
        api_key = env.get('OPENAI_API_KEY')
        if not api_key:
            raise ConfigError('OPENAI_API_KEY is required for STT_BACKEND=openai')
        return OpenAITranscriber(
            model or env.get('OPENAI_STT_MODEL', 'gpt-transcribe'),
            api_key=api_key,
            base_url=env.get('OPENAI_BASE_URL') or None,
            **_cloud_limits(env),
        )

    if selected in ('http', 'local', 'openai-compatible'):
        base_url = env.get('STT_HTTP_URL') or env.get('OPENAI_BASE_URL')
        if not base_url:
            raise ConfigError('STT_HTTP_URL is required for STT_BACKEND=http')
        return OpenAICompatibleTranscriber(
            base_url,
            model or env.get('STT_HTTP_MODEL', 'whisper-1'),
            api_key=env.get('STT_HTTP_API_KEY') or 'not-needed',
        )

    raise ConfigError(f'Unknown STT_BACKEND {selected!r}; choose one of: {", ".join(BACKENDS)}')
