"""Confirmation clips: synthesis, caching and HTTP serving for the speaker.

The speaker-owning handler (Sonos, see ``handlers/sonos/confirm.py``) decides
what to say and when; this module only turns a phrase into a clip. Phrases are
synthesised once with an OpenAI-compatible TTS endpoint, cached in memory and
on the archive under ``_clips/`` and served over HTTP, because Sonos only plays
URLs it fetches itself.

Tool phrases come with each tool (``MCPTool.confirmation``); the two that
belong to no tool are here: ``not_understood`` (no tool chosen) and ``failed``
(the request or the tool failed; may contain ``{error}``).
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Mapping

from .store import missing

LOG = logging.getLogger('open_lexa.announce')

NOT_UNDERSTOOD = 'not_understood'
FAILED = 'failed'
ERROR_PLACEHOLDER = '{error}'
MAX_ERROR_CHARS = 160
# Error phrases differ per error: keep only the most recent ones in memory.
MAX_EPHEMERAL_CLIPS = 16
CLIPS_DIR = '_clips'
DEFAULT_MODEL = 'gpt-4o-mini-tts'
DEFAULT_VOICE = 'nova'
DEFAULT_INSTRUCTIONS = 'Mów po polsku, naturalnie i krótko, przyjaznym głosem asystentki.'
MAX_CLIP_SECONDS = 10.0
# TTS runs inline on a cache miss, right before the action: keep it short, and
# do not retry a failing phrase on every command.
TTS_TIMEOUT = 5.0
FAILURE_BACKOFF = 300.0

# (key, admin label, default phrase) for the confirmations that belong to no tool.
GENERIC_PHRASES: tuple[tuple[str, str, str], ...] = (
    (NOT_UNDERSTOOD, 'Nie zrozumiano polecenia', 'Sorry, nie zrozumiałam.'),
    (FAILED, 'Błąd (może zawierać {error})', 'Przepraszam, coś poszło nie tak, spróbuj ponownie.'),
)

CLIP_NAME = re.compile(r'[0-9a-f]{24}\.mp3')


def error_phrase(template: str, error: str | None) -> str:
    """Fill ``{error}`` with a shortened, single-line error message."""
    if ERROR_PLACEHOLDER not in template:
        return template
    detail = ' '.join(str(error or '').split())
    if len(detail) > MAX_ERROR_CHARS:
        detail = detail[:MAX_ERROR_CHARS].rsplit(' ', 1)[0] + '…'
    return ' '.join(template.replace(ERROR_PLACEHOLDER, detail).split())


def confirmation_phrases(handlers) -> list[tuple[str, str, str]]:
    """(key, admin label, default phrase): every tool confirmation of ``handlers``
    plus the generic ones, in a stable order for the admin form."""
    rows = [(tool.name, tool.label or tool.name, tool.confirmation)
            for handler in handlers for tool in handler.list_tools() if tool.confirmation]
    return rows + list(GENERIC_PHRASES)


def phrases_from(raw, defaults: Mapping[str, str]) -> dict[str, str]:
    """``defaults`` overlaid with stored phrases; an explicit empty string disables one."""
    phrases = dict(defaults)
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            if isinstance(key, str):
                phrases[key] = ' '.join(str(value if value is not None else '').split())
    return phrases


class OpenAITTS:
    """``audio/speech`` on an OpenAI-compatible endpoint; returns MP3 bytes."""

    def __init__(self, api_key: str, base_url: str | None = None, timeout: float = TTS_TIMEOUT,
                 client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=timeout,
                            max_retries=0)
        self.client = client

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> 'OpenAITTS | None':
        env = os.environ if env is None else env
        key = (env.get('TTS_API_KEY') or env.get('OPENAI_API_KEY') or '').strip()
        if not key:
            return None
        url = (env.get('TTS_URL') or env.get('OPENAI_BASE_URL') or '').strip() or None
        return cls(key, url)

    def __call__(self, text: str, model: str, voice: str) -> bytes:
        params = {'model': model, 'voice': voice, 'input': text, 'response_format': 'mp3'}
        if not model.startswith('tts-'):  # tts-1/tts-1-hd reject instructions
            params['instructions'] = DEFAULT_INSTRUCTIONS
        response = self.client.audio.speech.create(**params)
        data = response.content if hasattr(response, 'content') else response.read()
        if not data:
            raise RuntimeError('TTS returned an empty clip')
        return bytes(data)


class ClipCache:
    """Synthesised phrases by content hash: memory first, then archive, then TTS."""

    def __init__(self, store=None, tts: Callable[[str, str, str], bytes] | None = None):
        self.store = store
        self.tts = tts
        self.memory: dict[str, bytes] = {}
        self.failed: dict[str, float] = {}  # clip name -> monotonic time of the last TTS error
        self.ephemeral: list[str] = []  # names of persist=False clips, oldest first
        self.lock = threading.Lock()

    @staticmethod
    def name(text: str, model: str, voice: str) -> str:
        digest = hashlib.sha256(f'{model}\0{voice}\0{text}'.encode('utf-8')).hexdigest()
        return f'{digest[:24]}.mp3'

    def data(self, name: str) -> bytes | None:
        with self.lock:
            return self.memory.get(name)

    def get(self, text: str, model: str, voice: str, *, persist: bool = True) -> str:
        """Clip name for ``text``, synthesising and persisting it when needed.

        ``persist=False`` (one-off texts such as error messages) skips the
        archive and keeps only the latest few such clips in memory.
        """
        name = self.name(text, model, voice)
        with self.lock:
            if name in self.memory:
                return name
            failed = self.failed.get(name)
        if failed is not None and time.monotonic() - failed < FAILURE_BACKOFF:
            raise RuntimeError('TTS failed recently for this phrase; skipping')
        data = self._read(name) if persist else None
        if data is None:
            if self.tts is None:
                raise RuntimeError('no TTS configured (set OPENAI_API_KEY or TTS_API_KEY)')
            try:
                data = self.tts(text, model, voice)
            except Exception:
                with self.lock:
                    self.failed[name] = time.monotonic()
                raise
            LOG.info('announce_tts clip=%s bytes=%d text=%r', name, len(data), text)
            if persist:
                self._write(name, data)
        with self.lock:
            self.memory[name] = data
            self.failed.pop(name, None)
            if not persist:
                if name in self.ephemeral:
                    self.ephemeral.remove(name)
                self.ephemeral.append(name)
                while len(self.ephemeral) > MAX_EPHEMERAL_CLIPS:
                    self.memory.pop(self.ephemeral.pop(0), None)
        return name

    def _read(self, name: str) -> bytes | None:
        if self.store is None:
            return None
        try:
            return self.store.read(f'{CLIPS_DIR}/{name}')
        except OSError as exc:
            if not missing(exc):
                LOG.warning('Reading clip %s from the archive failed: %s', name, exc)
        except Exception as exc:
            LOG.warning('Reading clip %s from the archive failed: %s', name, exc)
        return None

    def _write(self, name: str, data: bytes) -> None:
        if self.store is None:
            return
        try:
            self.store.write_atomic(f'{CLIPS_DIR}/{name}', data)
        except Exception as exc:
            LOG.warning('Saving clip %s to the archive failed: %s', name, exc)

    def prefetch(self, texts, model: str, voice: str) -> threading.Thread:
        """Warm the cache on a background thread so the first command is not delayed."""
        def run():
            for text in dict.fromkeys(texts):
                try:
                    self.get(text, model, voice)
                except Exception as exc:
                    LOG.warning('Preparing announcement %r failed: %s', text, exc)
        thread = threading.Thread(target=run, name='announce-prefetch', daemon=True)
        thread.start()
        return thread


def start_clip_server(cache: ClipCache, port: int, host: str = '0.0.0.0') -> ThreadingHTTPServer:
    """Serve ``/clips/<hash>.mp3`` from memory to the Sonos speaker (GET, HEAD, Range)."""

    class Handler(BaseHTTPRequestHandler):
        def _clip(self) -> bytes | None:
            path = self.path.split('?', 1)[0]
            prefix = '/clips/'
            if not path.startswith(prefix) or not CLIP_NAME.fullmatch(path[len(prefix):]):
                return None
            return cache.data(path[len(prefix):])

        def _respond(self, body: bool) -> None:
            data = self._clip()
            if data is None:
                self.send_error(404)
                return
            start, end, status = 0, len(data) - 1, 200
            match = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers.get('Range') or '')
            if match and (match.group(1) or match.group(2)):
                if match.group(1):
                    start = int(match.group(1))
                    end = min(int(match.group(2)), end) if match.group(2) else end
                else:  # suffix range: last N bytes
                    start = max(0, len(data) - int(match.group(2)))
                if start > end:
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{len(data)}')
                    self.end_headers()
                    return
                status = 206
            self.send_response(status)
            self.send_header('Content-Type', 'audio/mpeg')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(end - start + 1))
            if status == 206:
                self.send_header('Content-Range', f'bytes {start}-{end}/{len(data)}')
            self.end_headers()
            if body:
                self.wfile.write(data[start:end + 1])

        def do_GET(self):
            self._respond(True)

        def do_HEAD(self):
            self._respond(False)

        def log_message(self, format, *args):  # noqa: A002 - stdlib signature
            LOG.debug('clip_http %s ' + format, self.client_address[0], *args)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name='clips', daemon=True).start()
    return server
