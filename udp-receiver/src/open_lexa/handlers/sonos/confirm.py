"""Confirmations on the Sonos speaker: what to say, when, and what to restore.

Configured from the ``announce`` part of the ``sonos`` section of
``_config/handlers.json``::

    {"sonos": {"enabled": true, "speaker_ip": "192.168.1.42",
               "announce": {"enabled": true,
                            "base_url": "http://192.168.1.10:8081",
                            "model": "gpt-4o-mini-tts", "voice": "nova",
                            "phrases": {"play_spotify": "Okej, uruchamiam Spotify"}}}}

An empty phrase disables the confirmation for that key. Confirmations never
raise: a missing clip or an unreachable speaker only logs a warning and the
tool still runs.
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Callable, Mapping

from ...announce import (DEFAULT_MODEL, DEFAULT_VOICE, ERROR_PLACEHOLDER, MAX_CLIP_SECONDS,
                         error_phrase, phrases_from)

LOG = logging.getLogger('open_lexa.announce')

# Upper bound for a tool waiting on an overlapping clip. The clip is bounded on
# its own (TTS 5 s, clip start 20 s, clip 10 s); this only guards against a
# hung speaker call, so it must not be shorter than that.
CLIP_WAIT_MAX = 60.0


class Confirmations:
    """Plays phrases on one speaker; ``restore`` maps a key to what happens to
    the previous playback after its clip (``SonosSpeaker.play_clip(after=...)``,
    default ``'full'``)."""

    def __init__(self, speaker: Callable[[], object], restore: Mapping[str, str]):
        self._speaker = speaker
        self._restore = dict(restore)
        self.clips = None
        self.enabled = False
        self.base_url = ''
        self.model = DEFAULT_MODEL
        self.voice = DEFAULT_VOICE
        self.phrases: dict[str, str] = {}
        self._pending: threading.Thread | None = None  # overlapping clip still playing
        self._done: threading.Event | None = None  # set when that clip has ended
        self._waited = 0.0

    def configure(self, sonos: Mapping, clips, defaults: Mapping[str, str]) -> None:
        """Apply the ``sonos`` section; ``defaults`` are the phrases per key."""
        self.wait_pending()
        section = sonos.get('announce') if isinstance(sonos.get('announce'), Mapping) else {}
        self.clips = clips
        self.base_url = str(section.get('base_url') or '').strip().rstrip('/')
        self.model = str(section.get('model') or '').strip() or DEFAULT_MODEL
        self.voice = str(section.get('voice') or '').strip() or DEFAULT_VOICE
        self.phrases = phrases_from(section.get('phrases'), defaults)
        self.enabled = bool(sonos.get('enabled') and section.get('enabled')
                            and str(sonos.get('speaker_ip') or '').strip())
        if self.enabled and clips is None:
            # The admin's portal controls and a receiver without archive/clip port.
            LOG.info('Announcements off: no clip cache (needs the archive and a clip port)')
            self.enabled = False
        if self.enabled and not self.base_url.startswith(('http://', 'https://')):
            LOG.error('Announcements disabled: sonos.announce.base_url must be the '
                      'http:// address the speaker can reach')
            self.enabled = False
        if not self.enabled:
            LOG.info('Announcements disabled')
            return
        LOG.info('Announcements enabled: speaker=%s base_url=%s model=%s voice=%s',
                 sonos.get('speaker_ip'), self.base_url, self.model, self.voice)
        clips.prefetch([text for text in self.phrases.values()
                        if text and ERROR_PLACEHOLDER not in text], self.model, self.voice)

    def say(self, key: str, *, error: str | None = None, session: str | None = None) -> bool:
        """Play the phrase for ``key`` after any overlapping clip; True when one played."""
        self.wait_pending()
        return self._play(key, error, session)

    def _play(self, key: str, error: str | None, session: str | None) -> bool:
        if not self.enabled:
            return False
        template = self.phrases.get(key) or ''
        text = error_phrase(template, error)
        if not text:
            return False
        try:
            name = self.clips.get(text, self.model, self.voice,
                                  persist=ERROR_PLACEHOLDER not in template)
            played = self._speaker().play_clip(f'{self.base_url}/clips/{name}', text,
                                               after=self._restore.get(key, 'full'),
                                               max_seconds=MAX_CLIP_SECONDS)
        except Exception as exc:
            LOG.warning('announce_failed session=%s key=%s error=%s', session or '-', key, exc)
            return False
        LOG.info('announce session=%s key=%s played=%s', session or '-', key, played)
        return bool(played)

    @contextmanager
    def overlapping(self, key: str, session: str | None):
        """Play ``key``'s clip on a thread while the body does its lookups.

        The body calls :meth:`wait_clip` right before it changes playback. The
        clip is left to finish on its own; the next :meth:`say` or command
        waits for it, so it never overlaps another clip.
        """
        self.wait_pending()
        self._waited = 0.0
        if self.enabled and self.phrases.get(key):
            done = threading.Event()

            def play():
                try:
                    self._play(key, None, session)
                finally:
                    done.set()
            self._done = done
            self._pending = threading.Thread(target=play, name='announce', daemon=True)
            self._pending.start()
        try:
            yield
        finally:
            self._done = None
            LOG.info('announce_wait session=%s tool=%s order=overlap duration_ms=%d',
                     session or '-', key, round(self._waited * 1000))

    def wait_clip(self) -> None:
        """Block until the overlapping clip has ended; no-op without one."""
        done = self._done
        if done is None:
            return
        started = time.monotonic()
        if not done.wait(CLIP_WAIT_MAX):
            LOG.warning('announcement_wait_timeout seconds=%.1f', CLIP_WAIT_MAX)
        self._waited += time.monotonic() - started

    def wait_pending(self) -> None:
        thread, self._pending = self._pending, None
        if thread is not None:
            thread.join()
