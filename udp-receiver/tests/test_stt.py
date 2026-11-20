import threading
import time

import pytest

from open_lexa.stt import (ConfigError, DualTranscriber, LocalOpenAITranscriber,
                           OpenAITranscriber, create_transcriber, preferred_result,
                           transcribe_all, transcripts_meta)


class FakeTranscriber:
    """``delay`` sleeps before answering; ``release`` blocks until it is set (a hung call)."""

    def __init__(self, name, text=None, error=None, delay=0.0, release=None):
        self.name = name
        self.text = text
        self.error = error
        self.delay = delay
        self.release = release
        self.calls = []
        self.closed = False

    def warmup(self):
        pass

    def transcribe(self, pcm, language):
        self.calls.append((pcm, language))
        if self.delay:
            time.sleep(self.delay)
        if self.release is not None:
            self.release.wait(10)
        if self.error:
            raise self.error
        return self.text

    def close(self):
        self.closed = True


def test_openai_backend_requires_an_api_key():
    with pytest.raises(ConfigError, match='OPENAI_API_KEY'):
        create_transcriber('openai', env={})


def test_local_backend_requires_a_url_and_uses_compatible_defaults():
    with pytest.raises(ConfigError, match='STT_HTTP_URL'):
        create_transcriber('local', env={})
    transcriber = create_transcriber(
        'local', env={'STT_HTTP_URL': 'http://127.0.0.1:8080/v1'})
    assert isinstance(transcriber, LocalOpenAITranscriber)
    assert transcriber.model == 'whisper-1'


def test_unknown_backend_is_rejected():
    with pytest.raises(ConfigError, match='Unknown STT_BACKEND'):
        create_transcriber('telepathy', env={})


def test_hailo_is_not_a_receiver_backend():
    # Hailo runs only in the separate Whisper API; the receiver reaches it over HTTP.
    with pytest.raises(ConfigError, match='Unknown STT_BACKEND'):
        create_transcriber('hailo', env={})


def test_dual_backend_requires_both_endpoints():
    with pytest.raises(ConfigError, match='STT_HTTP_URL'):
        create_transcriber('dual', env={'OPENAI_API_KEY': 'sk-x'})
    with pytest.raises(ConfigError, match='OPENAI_API_KEY'):
        create_transcriber('dual', env={'STT_HTTP_URL': 'http://whisper:8080/v1'})


def test_dual_backend_builds_local_and_cloud_clients():
    transcriber = create_transcriber('dual', env={
        'STT_HTTP_URL': 'http://whisper:8080/v1',
        'STT_HTTP_MODEL': 'whisper-small',
        'OPENAI_API_KEY': 'sk-x',
        'OPENAI_BASE_URL': 'https://api.example.com/v1',
        'OPENAI_STT_MODEL': 'gpt-transcribe',
    })
    try:
        assert isinstance(transcriber, DualTranscriber)
        assert transcriber.name == 'dual'
        assert isinstance(transcriber.local, LocalOpenAITranscriber)
        assert transcriber.local.model == 'whisper-small'
        assert isinstance(transcriber.cloud, OpenAITranscriber)
        assert transcriber.cloud.model == 'gpt-transcribe'
    finally:
        transcriber.close()


def test_dual_is_automatic_when_both_endpoints_are_configured():
    assert isinstance(create_transcriber(None, env={'OPENAI_API_KEY': 'sk-x'}), OpenAITranscriber)
    assert isinstance(create_transcriber(None, env={
        'OPENAI_API_KEY': 'sk-x', 'STT_HTTP_URL': 'http://whisper:8080/v1'}), DualTranscriber)


def test_dual_prefers_the_cloud_transcript():
    local = FakeTranscriber('http', 'lokalna wersja')
    # Cloud slightly slower than local but inside the grace period: both are returned.
    cloud = FakeTranscriber('openai', 'poprawna wersja', delay=0.05)
    transcriber = DualTranscriber(local, cloud)
    try:
        results = transcribe_all(transcriber, b'pcm', 'pl')
        assert [(r.role, r.text) for r in results] == [
            ('local', 'lokalna wersja'), ('cloud', 'poprawna wersja')]
        assert preferred_result(results).role == 'cloud'
        assert local.calls == [(b'pcm', 'pl')] and cloud.calls == [(b'pcm', 'pl')]
        assert transcriber.transcribe(b'pcm', 'pl') == 'poprawna wersja'
        assert len(local.calls) == 2 and len(cloud.calls) == 2
    finally:
        transcriber.close()
    assert local.closed and cloud.closed


def test_dual_falls_back_to_local_when_cloud_fails():
    local = FakeTranscriber('http', 'lokalna wersja')
    cloud = FakeTranscriber('openai', error=RuntimeError('cloud down'))
    transcriber = DualTranscriber(local, cloud)
    try:
        results = transcribe_all(transcriber, b'pcm', 'pl')
        assert results[1].error == 'cloud down'
        assert preferred_result(results).role == 'local'
        assert transcriber.transcribe(b'pcm', 'pl') == 'lokalna wersja'
    finally:
        transcriber.close()


def test_dual_keeps_local_when_cloud_returns_empty_text():
    local = FakeTranscriber('http', 'lokalna wersja')
    cloud = FakeTranscriber('openai', '')
    transcriber = DualTranscriber(local, cloud)
    try:
        assert transcriber.transcribe(b'pcm', 'pl') == 'lokalna wersja'
    finally:
        transcriber.close()


def test_dual_returns_as_soon_as_cloud_succeeds_and_archives_local_later():
    release = threading.Event()
    local = FakeTranscriber('http', 'lokalna wersja', release=release)
    cloud = FakeTranscriber('openai', 'poprawna wersja')
    transcriber = DualTranscriber(local, cloud, grace=5)
    try:
        started = time.monotonic()
        results = transcriber.transcribe_all(b'pcm', 'pl')
        assert time.monotonic() - started < 1  # did not wait for the hung local call
        chosen = preferred_result(results)
        assert chosen.role == 'cloud' and chosen.text == 'poprawna wersja'
        local_result = results[0]
        assert local_result.role == 'local' and local_result.status == 'pending'
        meta = transcripts_meta(results)
        assert meta['local'] == {'backend': 'http', 'text': None, 'status': 'pending'}
        assert meta['cloud']['text'] == 'poprawna wersja' and 'late' not in meta['cloud']

        # The slower backend keeps running; once done it reaches the archive metadata.
        release.set()
        local_result.future.result(timeout=5)
        meta = transcripts_meta(results)
        assert meta['local']['text'] == 'lokalna wersja'
        assert meta['local']['late'] is True and 'status' not in meta['local']
    finally:
        release.set()
        transcriber.close()


def test_dual_waits_for_cloud_within_grace_after_local():
    local = FakeTranscriber('http', 'lokalna wersja')
    cloud = FakeTranscriber('openai', 'poprawna wersja', delay=0.2)
    transcriber = DualTranscriber(local, cloud, grace=2)
    try:
        started = time.monotonic()
        results = transcriber.transcribe_all(b'pcm', 'pl')
        assert time.monotonic() - started < 1.5
        assert [r.status for r in results] == ['ok', 'ok']
        assert preferred_result(results).role == 'cloud'
    finally:
        transcriber.close()


def test_dual_uses_local_when_cloud_hangs_past_grace():
    release = threading.Event()
    local = FakeTranscriber('http', 'lokalna wersja')
    cloud = FakeTranscriber('openai', 'poprawna wersja', release=release)
    transcriber = DualTranscriber(local, cloud, grace=0.2)
    try:
        started = time.monotonic()
        results = transcriber.transcribe_all(b'pcm', 'pl')
        elapsed = time.monotonic() - started
        assert 0.15 <= elapsed < 1.5
        assert preferred_result(results).role == 'local'
        assert results[1].status == 'pending'
    finally:
        release.set()
        transcriber.close()


def test_dual_waits_for_local_when_cloud_fails_first():
    local = FakeTranscriber('http', 'lokalna wersja', delay=0.2)
    cloud = FakeTranscriber('openai', error=RuntimeError('Connection error.'))
    transcriber = DualTranscriber(local, cloud, grace=0.01)
    try:
        results = transcriber.transcribe_all(b'pcm', 'pl')
        assert [r.status for r in results] == ['ok', 'failed']
        assert preferred_result(results).text == 'lokalna wersja'
    finally:
        transcriber.close()


def test_dual_waits_for_local_when_cloud_is_empty():
    local = FakeTranscriber('http', 'lokalna wersja', delay=0.2)
    cloud = FakeTranscriber('openai', '')
    transcriber = DualTranscriber(local, cloud, grace=0.01)
    try:
        assert transcriber.transcribe(b'pcm', 'pl') == 'lokalna wersja'
    finally:
        transcriber.close()


def test_dual_waits_for_cloud_beyond_grace_when_local_fails():
    local = FakeTranscriber('http', error=RuntimeError('whisper down'))
    cloud = FakeTranscriber('openai', 'poprawna wersja', delay=0.3)
    transcriber = DualTranscriber(local, cloud, grace=0.01)
    try:
        results = transcriber.transcribe_all(b'pcm', 'pl')
        assert [r.status for r in results] == ['failed', 'ok']
        assert preferred_result(results).role == 'cloud'
    finally:
        transcriber.close()


def test_dual_reports_both_failures():
    local = FakeTranscriber('http', error=RuntimeError('whisper down'), delay=0.05)
    cloud = FakeTranscriber('openai', error=RuntimeError('Connection error.'))
    transcriber = DualTranscriber(local, cloud, grace=0.01)
    try:
        results = transcriber.transcribe_all(b'pcm', 'pl')
        assert [r.status for r in results] == ['failed', 'failed']
        assert preferred_result(results) is None
        with pytest.raises(RuntimeError, match='whisper down.*Connection error'):
            transcriber.transcribe(b'pcm', 'pl')
    finally:
        transcriber.close()


def test_cloud_client_uses_short_realtime_limits(monkeypatch):
    for name in ('OPENAI_STT_TIMEOUT_SECONDS', 'OPENAI_STT_MAX_RETRIES', 'STT_DUAL_GRACE_SECONDS'):
        monkeypatch.delenv(name, raising=False)
    transcriber = create_transcriber('dual', env={
        'STT_HTTP_URL': 'http://whisper:8080/v1', 'OPENAI_API_KEY': 'sk-x'})
    try:
        assert transcriber.cloud.timeout <= 8 and transcriber.cloud.max_retries <= 1
        assert transcriber.cloud._client.timeout == transcriber.cloud.timeout
        assert transcriber.cloud._client.max_retries == transcriber.cloud.max_retries
        assert transcriber.local.timeout == 45.0  # in-cluster Whisper unchanged
        assert transcriber.grace == 1.5
    finally:
        transcriber.close()


def test_stt_limits_are_configurable_from_the_environment(monkeypatch):
    # Settings-file mode passes only endpoint keys, so knobs also come from os.environ.
    monkeypatch.setenv('OPENAI_STT_TIMEOUT_SECONDS', '4.5')
    monkeypatch.setenv('STT_DUAL_GRACE_SECONDS', 'bogus')
    transcriber = create_transcriber('dual', env={
        'STT_HTTP_URL': 'http://whisper:8080/v1', 'OPENAI_API_KEY': 'sk-x',
        'OPENAI_STT_MAX_RETRIES': '0'})
    try:
        assert transcriber.cloud.timeout == 4.5
        assert transcriber.cloud.max_retries == 0
        assert transcriber.grace == 1.5  # invalid value ignored
    finally:
        transcriber.close()
    single = create_transcriber('openai', env={'OPENAI_API_KEY': 'sk-x'})
    assert single.timeout == 4.5
