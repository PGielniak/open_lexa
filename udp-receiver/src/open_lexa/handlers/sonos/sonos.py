"""Minimal SoCo wrapper for one Sonos speaker (or group).

All SoCo imports are lazy so the receiver (and its tests) run without the
dependency until the handler is actually enabled. Transport commands target
the group coordinator when the speaker is grouped, which is what Sonos
requires for play/queue operations.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from xml.sax.saxutils import escape
from ...metrics import SONOS_STEP_SECONDS
from opentelemetry import trace

TRACER = trace.get_tracer('open_lexa.sonos')
LOG = logging.getLogger('open_lexa.handlers.sonos')

# Session id of the command being handled, for ``sonos_step`` timing lines.
# Set by the handler; background threads receive it explicitly.
LOG_SESSION: ContextVar[str | None] = ContextVar('sonos_log_session', default=None)


# Sonos favorites with these URIs are radio stations (TuneIn, plain streams).
RADIO_URI_PREFIXES = ('x-sonosapi-stream:', 'x-rincon-mp3radio:', 'x-sonosapi-radio:',
                      'aac:', 'hls-radio:')
TUNEIN_SID = 254
# Favorites that are playlists/albums rather than playable items.
CONTAINER_URI_PREFIXES = ('x-rincon-cpcontainer:', 'x-rincon-playlist:', 'file:///jffs/settings/savedqueues')
# Spotify Connect / AirPlay (x-sonos-vli), TV (htastream) and line-in cannot be
# restarted from a snapshot; interrupting them for an announcement would end them.
UNRESTORABLE_URI_PREFIXES = ('x-sonos-vli:', 'x-sonos-htastream:', 'x-rincon-stream:')
CLIP_POLL_SECONDS = 0.25
# Announcement clips served by the receiver (announce.start_clip_server).
CLIP_URI = re.compile(r'/clips/[0-9a-f]{24}\.mp3$')
# Starting playback is slow: SetAVTransportURI resolves service streams (TuneIn)
# through the Sonos cloud and Play blocks until the stream has buffered. Both
# often take longer than the 5 s request timeout used for other commands.
STREAM_START_TIMEOUT = 20.0
# Sonos answers a radio Play only once the stream has buffered (7-13 s
# measured). The request runs on a thread with the full stream-start timeout,
# so the connection is never dropped mid-request, and the command waits only
# this long for a quick fault (UPnP error, unreachable speaker). An unanswered
# Play means "still starting"; the first_playing watcher confirms it.
PLAY_FAULT_WAIT = 0.5
# Background watcher for the time until the transport first reports PLAYING
# (logging only, never delays the tool).
STREAM_WATCH_SECONDS = 45.0
STREAM_WATCH_POLL = 0.5
# Sonos favorites rarely change; repeated radio commands skip the listing.
FAVORITES_TTL = 300.0
TUNEIN_DESC = 'SA_RINCON65031_'
TUNEIN_DIDL = (
    '<DIDL-Lite xmlns:dc="http://purl.org/dc/elements/1.1/" '
    'xmlns:upnp="urn:schemas-upnp-org:metadata-1-0/upnp/" '
    'xmlns:r="urn:schemas-rinconnetworks-com:metadata-1-0/" '
    'xmlns="urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/">'
    '<item id="F00092020{id}" parentID="L" restricted="true">'
    '<dc:title>{title}</dc:title>'
    '<upnp:class>object.item.audioItem.audioBroadcast</upnp:class>'
    '<desc id="cdudn" nameSpace="urn:schemas-rinconnetworks-com:metadata-1-0/">{desc}</desc>'
    '</item></DIDL-Lite>')

# What soco's play_uri sends for a bare URI with a title (announcement clips).
TITLE_DIDL = (
    '<DIDL-Lite xmlns:dc="http://purl.org/dc/elements/1.1/" '
    'xmlns:upnp="urn:schemas-upnp-org:metadata-1-0/upnp/" '
    'xmlns:r="urn:schemas-rinconnetworks-com:metadata-1-0/" '
    'xmlns="urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/">'
    '<item id="R:0/0/0" parentID="R:0/0" restricted="true">'
    '<dc:title>{title}</dc:title>'
    '<upnp:class>object.item.audioItem.audioBroadcast</upnp:class>'
    '<desc id="cdudn" nameSpace="urn:schemas-rinconnetworks-com:metadata-1-0/">{desc}</desc>'
    '</item></DIDL-Lite>')


class SonosError(RuntimeError):
    """Speaker unreachable, or Sonos refused the operation."""


# Stop/pause confirmations play after the action (``play_clip(after='park')``).
# When they replaced a stream (radio), the clip stays on the transport and the
# stream is remembered here, reinstated only by a later resume
# (:meth:`SonosSpeaker.play`). Keyed by speaker IP: the announcer and the
# handler use separate SonosSpeaker objects. Lost on a receiver restart, in
# which case resume has nothing to resume.
_PARKED: dict[str, dict] = {}
_PARKED_LOCK = threading.Lock()


def _ms(seconds: float) -> int:
    return round(max(0.0, seconds) * 1000)


def _uri_scheme(uri: str) -> str:
    return (uri or '').split(':', 1)[0] if ':' in (uri or '') else '-'


def _is_read_timeout(exc: BaseException) -> bool:
    """The request reached the speaker but the answer did not arrive in time."""
    try:
        from requests.exceptions import ReadTimeout
    except ImportError:  # pragma: no cover - requests ships with soco
        return False
    return isinstance(exc, ReadTimeout)


@contextmanager
def timed_step(step: str, clock=time.monotonic, **fields):
    """Log one ``sonos_step`` line: ``status=ok|error`` and the block's duration."""
    started = clock()
    status = 'error'
    with TRACER.start_as_current_span(f'sonos.{step}'):
        try:
            yield
            status = 'ok'
        finally:
            elapsed = clock() - started
            SONOS_STEP_SECONDS.labels(step=step, status=status).observe(elapsed)   # elapsed is in seconds
            extra = ''.join(f' {key}={value}' for key, value in fields.items())
            LOG.info('sonos_step session=%s step=%s%s status=%s duration_ms=%d',
                    LOG_SESSION.get() or '-', step, extra, status, _ms(clock() - started))
            


def _spotify_kind(uri: str) -> str:
    parts = (uri or '').split(':')
    return parts[1] if len(parts) > 2 and parts[0] == 'spotify' else '-'


def _daemon(target, *args) -> None:
    threading.Thread(target=target, args=args, daemon=True, name='sonos-stream').start()


def _is_illegal_mime_type(exc: Exception) -> bool:
    """UPnP 714: Sonos will not set this URI as the transport source."""
    return (str(getattr(exc, 'error_code', '') or '') == '714'
            or 'UPnP Error 714' in str(exc))


class SonosSpeaker:
    # Overridable in tests: the watcher thread, its clock and its sleep.
    watch_stream_start = True
    _spawn = staticmethod(_daemon)
    _clock = staticmethod(time.monotonic)
    _sleep = staticmethod(time.sleep)

    def __init__(self, ip: str, timeout: float = 5.0):
        if not ip:
            raise SonosError('no speaker IP configured')
        self.ip = ip
        self.timeout = timeout
        self._device = None
        self._favorites_cache: tuple[float, object] | None = None  # (fetched_at, raw result)
        self._stream_generation = 0

    def _soco(self):
        if self._device is None:
            try:
                from soco import SoCo
                import soco.config
            except ImportError as exc:
                raise SonosError('soco is not installed') from exc
            soco.config.REQUEST_TIMEOUT = self.timeout
            device = SoCo(self.ip)
            # Fail fast on an unreachable speaker instead of inside an action.
            try:
                _ = device.player_name
            except Exception as exc:
                raise SonosError(f'speaker {self.ip} is not reachable: {exc}') from exc
            self._device = device
        return self._device

    @property
    def coordinator(self):
        device = self._soco()
        try:
            return device.group.coordinator or device
        except Exception:
            return device

    def _call(self, label, operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except SonosError:
            raise
        except Exception as exc:
            self._device = None  # force a reconnect on the next command
            raise SonosError(f'{label} failed: {exc}') from exc

    # --- status -------------------------------------------------------------------

    def info(self) -> dict:
        device = self._soco()
        track = {}
        try:
            current = device.get_current_track_info() or {}
            track = {'title': current.get('title') or None, 'artist': current.get('artist') or None}
        except Exception:
            pass
        return {'name': self._call('reading the speaker name', lambda: device.player_name),
                'ip': self.ip,
                'state': self._call('reading the transport state',
                                    lambda: device.get_current_transport_info().get('current_transport_state')),
                'volume': self._call('reading the volume', lambda: device.volume),
                'track': track}

    # --- transport ----------------------------------------------------------------

    def play(self) -> bool:
        """Resume playback; False when only a parked announcement clip is left to play."""
        def run() -> bool:
            coordinator = self.coordinator
            with _PARKED_LOCK:
                parked = _PARKED.pop(self.ip, None)
            uri = str((coordinator.avTransport.GetMediaInfo([('InstanceID', 0)]) or {})
                      .get('CurrentURI') or '')
            if not CLIP_URI.search(uri):
                coordinator.play()  # anything played since the stop: resume it as is
                return True
            if not parked or not parked['uri']:
                LOG.info('sonos_resume_skipped reason=only_announcement_clip')
                return False
            LOG.info('sonos_resume_unpark uri=%s', parked['uri'].split('?', 1)[0][:60])
            self._play_uri(coordinator, parked['uri'], meta=parked['meta'])
            return True
        return self._call('play', run)

    def _transport_state(self, device) -> str:
        return str((device.get_current_transport_info() or {}).get('current_transport_state') or '')

    def pause(self) -> None:
        # Sonos rejects pause/stop on a stopped transport (UPnP 701), e.g. after
        # an announcement restored the previous source without resuming it.
        def run():
            coordinator = self.coordinator
            if self._transport_state(coordinator) in ('PLAYING', 'TRANSITIONING'):
                coordinator.pause()
        self._call('pause', run)

    def stop(self) -> None:
        def run():
            coordinator = self.coordinator
            if self._transport_state(coordinator) != 'STOPPED':
                coordinator.stop()
        self._call('stop', run)

    def next(self) -> None:
        self._call('next', lambda: self.coordinator.next())

    def previous(self) -> None:
        self._call('previous', lambda: self.coordinator.previous())

    # --- volume -------------------------------------------------------------------

    def get_volume(self) -> int:
        return int(self._call('reading the volume', lambda: self._soco().volume))

    def set_volume(self, volume: int) -> int:
        volume = max(0, min(100, int(volume)))
        self._call('setting the volume', self._set_volume, volume)
        return volume

    def _set_volume(self, volume: int) -> None:
        self._soco().volume = volume

    # --- sources ------------------------------------------------------------------

    def favorites(self, *, refresh: bool = False) -> list[dict]:
        """Sonos favorites, cached for ``FAVORITES_TTL`` seconds."""
        started = self._clock()
        cache = self._favorites_cache
        cached = (not refresh and cache is not None
                  and started - cache[0] < FAVORITES_TTL)
        status = 'error'
        try:
            if cached:
                result = cache[1]
            else:
                result = self._call('listing Sonos favorites',
                                    lambda: self._soco().get_sonos_favorites())
                self._favorites_cache = (self._clock(), result)
            status = 'ok'
        finally:
            LOG.info('sonos_step session=%s step=favorites cached=%d status=%s duration_ms=%d',
                     LOG_SESSION.get() or '-', cached, status, _ms(self._clock() - started))
        # Untitled favorites are unusable by name and would fuzzy-match anything.
        return [{'title': str(item.get('title')).strip(), 'uri': item.get('uri') or '',
                 'meta': item.get('meta') or ''}
                for item in (result or {}).get('favorites', [])
                if item.get('uri') and str(item.get('title') or '').strip()]

    @staticmethod
    def is_radio(favorite: dict) -> bool:
        uri = favorite.get('uri') or ''
        return (uri.startswith(RADIO_URI_PREFIXES)
                or 'audioItem.audioBroadcast' in (favorite.get('meta') or ''))

    def radio_favorites(self) -> list[dict]:
        return [favorite for favorite in self.favorites() if self.is_radio(favorite)]

    def find_favorite(self, name: str, *, radio_only_fuzzy: bool = False,
                      refresh_on_miss: bool = False) -> dict | None:
        """Exact title match first, then a substring match (optionally radio only).

        ``refresh_on_miss`` re-reads a cached listing once before giving up, for
        callers that fail on a miss (a favorite added in the last few minutes).
        """
        cache = self._favorites_cache
        found = self._match_favorite(self.favorites(), name, radio_only_fuzzy)
        # Only a listing served from the cache can be stale.
        if found is None and refresh_on_miss and cache is not None and cache is self._favorites_cache:
            found = self._match_favorite(self.favorites(refresh=True), name, radio_only_fuzzy)
        return found

    def _match_favorite(self, favorites: list[dict], name: str,
                        radio_only_fuzzy: bool) -> dict | None:
        needle = (name or '').casefold().strip()
        if not needle:
            return None
        # An untitled favorite would fuzzy-match every name ('' in needle).
        favorites = [favorite for favorite in favorites if favorite['title'].strip()]
        for favorite in favorites:
            if favorite['title'].casefold().strip() == needle:
                return favorite
        for favorite in favorites:
            if radio_only_fuzzy and not self.is_radio(favorite):
                continue
            title = favorite['title'].casefold().strip()
            if needle in title or title in needle:
                return favorite
        return None

    def play_favorite(self, name: str | None = None) -> str:
        """Play a Sonos favorite by (fuzzy) title; None plays the first one."""
        if name:
            chosen = self.find_favorite(name, refresh_on_miss=True)
            if chosen is None:
                favorites = self.favorites()
                if not favorites:
                    raise SonosError('the Sonos household has no favorites')
                raise SonosError(f'favorite {name!r} not found; available: '
                                 + ', '.join(f['title'] for f in favorites[:20]))
        else:
            favorites = self.favorites()
            if not favorites:
                raise SonosError('the Sonos household has no favorites')
            chosen = favorites[0]
        self.play_favorite_item(chosen)
        return chosen['title']

    @staticmethod
    def is_container(favorite: dict) -> bool:
        """Playlists/albums: Sonos only plays these from the queue. Never radio."""
        uri = favorite.get('uri') or ''
        if SonosSpeaker.is_radio(favorite):
            return False
        return (uri.startswith(CONTAINER_URI_PREFIXES)
                or 'object.container' in (favorite.get('meta') or ''))

    def play_favorite_item(self, favorite: dict) -> None:
        if self.is_radio(favorite):
            self._call('playing the favorite',
                       lambda: self._start_stream(self.coordinator, favorite['uri'],
                                                  favorite['meta'], source='favorite'))
            return
        if self.is_container(favorite):
            # SetAVTransportURI on a container fails with UPnP 714 "Illegal
            # MIME-Type": replace the queue with it and play from the start.
            self._call('queueing the favorite', self._play_container,
                       self.coordinator, favorite)
            return
        self._call('playing the favorite', self._play_item, self.coordinator, favorite)

    def _play_item(self, coordinator, favorite: dict) -> None:
        """Single track/episode as the transport URI; queue it if Sonos refuses.

        A playlist/album favorite whose URI prefix and metadata do not reveal a
        container is rejected by SetAVTransportURI with UPnP 714 "Illegal
        MIME-Type" before anything plays; the queue accepts both containers and
        single items, so retry there.
        """
        try:
            self._play_uri(coordinator, favorite['uri'], meta=favorite.get('meta') or '')
        except Exception as exc:
            if not _is_illegal_mime_type(exc):
                raise
            LOG.info('sonos_favorite_queue_fallback uri=%s',
                     str(favorite.get('uri') or '').split('?', 1)[0][:60])
            self._play_container(coordinator, favorite)

    def _play_container(self, coordinator, favorite: dict) -> None:
        with timed_step('clear_queue', self._clock, source='favorite'):
            coordinator.clear_queue()
        with timed_step('add_to_queue', self._clock, source='favorite'):
            coordinator.avTransport.AddURIToQueue([
                ('InstanceID', 0), ('EnqueuedURI', favorite['uri']),
                ('EnqueuedURIMetaData', favorite.get('meta') or ''),
                ('DesiredFirstTrackNumberEnqueued', 0), ('EnqueueAsNext', 0)])
        with timed_step('play_from_queue', self._clock, source='favorite'):
            coordinator.play_from_queue(0)

    def _start_timeout(self) -> float:
        return max(float(self.timeout), STREAM_START_TIMEOUT)

    def _play_uri(self, coordinator, uri: str, meta: str = '', title: str = '') -> None:
        """``coordinator.play_uri`` with the stream-start timeout on both requests.

        soco's ``play_uri`` forwards ``timeout`` only to Play, so SetAVTransportURI
        kept the 5 s default and timed out while Sonos was still resolving the
        TuneIn station.
        """
        if not meta and title:
            meta = TITLE_DIDL.format(title=escape(title), desc=TUNEIN_DESC)
        timeout = self._start_timeout()
        coordinator.avTransport.SetAVTransportURI(
            [('InstanceID', 0), ('CurrentURI', uri), ('CurrentURIMetaData', meta)],
            timeout=timeout)
        coordinator.play(timeout=timeout)

    def _start_stream(self, coordinator, uri: str, meta: str, *, source: str) -> None:
        """Start a radio stream without waiting for it to buffer.

        SetAVTransportURI keeps the long stream-start timeout and every error
        from it fails the command. Play is sent on a thread, also with the
        stream-start timeout, so the HTTP connection stays open until Sonos
        answers (``step=play_ack``). The command waits ``PLAY_FAULT_WAIT`` for
        it: a UPnP fault or connection error in that window still fails the
        command, no answer yet means the speaker is buffering. A background
        watcher logs when the transport reaches PLAYING.
        """
        session = LOG_SESSION.get() or '-'
        scheme = _uri_scheme(uri)
        started = self._clock()
        status = 'error'
        try:
            coordinator.avTransport.SetAVTransportURI(
                [('InstanceID', 0), ('CurrentURI', uri), ('CurrentURIMetaData', meta)],
                timeout=self._start_timeout())
            status = 'ok'
        finally:
            LOG.info('sonos_step session=%s step=set_uri source=%s scheme=%s status=%s '
                     'duration_ms=%d', session, source, scheme, status,
                     _ms(self._clock() - started))
        self._stream_generation += 1
        generation = self._stream_generation
        play_started = self._clock()
        answer: dict = {}
        answered = threading.Event()

        def send_play() -> None:
            ack = 'error'
            try:
                coordinator.play(timeout=self._start_timeout())
                ack = 'ok'
            except Exception as exc:
                answer['error'] = exc
                ack = 'timeout' if _is_read_timeout(exc) else 'error'
            finally:
                answered.set()
                (LOG.info if ack == 'ok' else LOG.warning)(
                    'sonos_step session=%s step=play_ack source=%s scheme=%s status=%s '
                    'duration_ms=%d', session, source, scheme, ack,
                    _ms(self._clock() - play_started))

        status = 'error'
        try:
            self._spawn(send_play)
            if answered.wait(PLAY_FAULT_WAIT):
                error = answer.get('error')
                if error is not None and not _is_read_timeout(error):
                    raise error
                status = 'ok' if error is None else 'pending'
            else:
                status = 'pending'
        finally:
            LOG.info('sonos_step session=%s step=play source=%s scheme=%s status=%s '
                     'duration_ms=%d', session, source, scheme, status,
                     _ms(self._clock() - play_started))
        if self.watch_stream_start:
            try:
                self._spawn(self._watch_stream, coordinator, generation, started,
                            session, source, scheme)
            except Exception:
                LOG.warning('sonos_stream_watch_unavailable', exc_info=True)

    def _watch_stream(self, coordinator, generation: int, started: float,
                      session: str, source: str, scheme: str) -> None:
        """Log the time from SetAVTransportURI until PLAYING. Never raises."""
        status, state, seen_transitioning, answered = 'timeout', '', False, False
        try:
            while self._clock() - started < STREAM_WATCH_SECONDS:
                if generation != self._stream_generation:
                    status = 'superseded'
                    break
                try:
                    state = self._transport_state(coordinator)
                    answered = True
                except Exception as exc:
                    # A busy speaker can time out one poll; keep measuring.
                    state = type(exc).__name__
                else:
                    if state == 'PLAYING':
                        status = 'playing'
                        break
                    if state == 'TRANSITIONING':
                        seen_transitioning = True
                    elif seen_transitioning and state in ('STOPPED', 'PAUSED_PLAYBACK'):
                        status = 'stopped'
                        break
                self._sleep(STREAM_WATCH_POLL)
        except Exception as exc:
            status, state = 'error', type(exc).__name__
        if status == 'timeout' and not answered:
            status = 'error'
        log = LOG.info if status in ('playing', 'superseded') else LOG.warning
        log('sonos_step session=%s step=first_playing source=%s scheme=%s status=%s '
            'state=%s duration_ms=%d', session, source, scheme, status, state or '-',
            _ms(self._clock() - started))

    def play_tunein(self, station_id: str, title: str) -> None:
        """Play a TuneIn station by guide id (``s15990``).

        The classic TuneIn service id is accepted by current Sonos firmware
        and is redirected onto the household's linked TuneIn account.
        """
        if not re.fullmatch(r's\d+', station_id or ''):
            raise SonosError(f'invalid TuneIn station id {station_id!r}')
        uri = f'x-sonosapi-stream:{station_id}?sid={TUNEIN_SID}&flags=8224&sn=0'
        meta = TUNEIN_DIDL.format(id=station_id, title=escape(title or station_id),
                                  desc=TUNEIN_DESC)
        self._call(f'playing TuneIn station {station_id}',
                   lambda: self._start_stream(self.coordinator, uri, meta, source='tunein'))

    def current_channel(self) -> str:
        """Name of the playing radio station, '' for queue playback or on error."""
        try:
            info = self.coordinator.get_current_media_info() or {}
        except Exception:
            return ''
        return str(info.get('channel') or '')

    def play_spotify(self, uri: str, title: str = '') -> None:
        """Queue and play a spotify:track/album/playlist URI through ShareLink."""
        coordinator = self.coordinator
        kind = _spotify_kind(uri)
        with timed_step('add_to_queue', self._clock, source='spotify', kind=kind):
            index = self._call(f'adding {uri} to the queue', self._add_share_link,
                               coordinator, uri, title, timeout=self._start_timeout())
        with timed_step('play_from_queue', self._clock, source='spotify', kind=kind):
            self._call(f'playing {uri} from queue position {index}',
                       coordinator.play_from_queue, index - 1)

    @staticmethod
    def _add_share_link(coordinator, uri: str, title: str, *, timeout: float) -> int:
        from soco.plugins.sharelink import ShareLinkPlugin
        # SoCo pastes dc_title into DIDL-Lite unescaped: a bare '&' gets UPnP 800.
        # AddURIToQueue resolves the item through the Sonos cloud (a playlist
        # lists every track), so it gets the stream-start timeout, not the 5 s
        # one. No retry: a read timeout may still have queued the item.
        return ShareLinkPlugin(coordinator).add_share_link_to_queue(
            uri, dc_title=escape(title), timeout=timeout)

    # --- announcements -------------------------------------------------------------

    @staticmethod
    def restorable(snapshot) -> bool:
        """False for sources a SoCo snapshot cannot resume (Connect, AirPlay, TV, line-in)."""
        uri = str(getattr(snapshot, 'media_uri', '') or '')
        return not (getattr(snapshot, 'is_playing_cloud_queue', False)
                    or uri.startswith(UNRESTORABLE_URI_PREFIXES))

    def play_clip(self, url: str, title: str, *, after: str = 'full',
                  max_seconds: float = 10.0) -> bool:
        """Play a short clip, wait for it to end, then handle the previous playback.

        ``after`` is ``'none'`` (the next command replaces playback), ``'paused'``
        (restore the source and position without resuming), ``'full'`` (restore
        and resume if it was playing) or ``'park'`` (playback was just stopped:
        put a local queue back without a full snapshot, leave a stream for a
        later :meth:`play`, see :meth:`_park`). Returns False when the clip was skipped
        because the current source could not be restored afterwards.
        """
        def run() -> bool:
            from soco.snapshot import Snapshot
            coordinator = self.coordinator
            snapshot = queue = None
            if after == 'park':
                parked = self._park(coordinator)
                if parked is None:
                    return False
                queue = parked if 'position' in parked else None
            elif after != 'none':
                snapshot = Snapshot(coordinator)
                snapshot.snapshot()
                if (snapshot.transport_state in ('PLAYING', 'TRANSITIONING')
                        and not self.restorable(snapshot)):
                    LOG.info('sonos_clip_skipped reason=unrestorable_source uri=%s',
                             str(snapshot.media_uri or '').split('?', 1)[0][:60])
                    return False
            try:
                self._play_uri(coordinator, url, title=title)
                self._wait_clip(coordinator, max_seconds)
            finally:
                # _play_uri replaces the transport URI before it starts playing, so a
                # clip Sonos cannot fetch must still give the previous music back.
                if snapshot is not None:
                    if after == 'paused' and snapshot.transport_state != 'STOPPED':
                        snapshot.transport_state = 'PAUSED_PLAYBACK'
                    try:
                        snapshot.restore()
                    except Exception:
                        LOG.warning('sonos_clip_restore_failed', exc_info=True)
                if queue is not None:
                    try:
                        self._restore_queue(coordinator, queue)
                    except Exception:
                        LOG.warning('sonos_clip_restore_failed', exc_info=True)
            return True
        return self._call('playing the announcement', run)

    def _park(self, coordinator) -> dict | None:
        """What the clip replaces after a stop/pause; None when the clip would end it.

        Two cheap reads instead of a full Snapshot. A local queue is returned
        and put back right after the clip (a few fast local calls), so the
        Sonos app, the play button and next/previous keep working. A stream is
        not restored: putting a TuneIn station back takes seconds, so it is
        remembered in ``_PARKED`` and restarted only by a voice resume (the app
        or the play button would replay the clip instead).
        """
        media = coordinator.avTransport.GetMediaInfo([('InstanceID', 0)]) or {}
        uri = str(media.get('CurrentURI') or '')
        cloud_queue = uri.startswith('x-rincon-queue:') and not uri.endswith('#0')
        if uri.startswith(UNRESTORABLE_URI_PREFIXES) or cloud_queue:
            # Even paused, Connect/AirPlay/TV sessions end once the clip replaces them.
            LOG.info('sonos_clip_skipped reason=unrestorable_source uri=%s',
                     uri.split('?', 1)[0][:60])
            return None
        if uri.startswith('x-rincon-queue:'):
            track = coordinator.get_current_track_info() or {}
            position = str(track.get('playlist_position') or '')
            return {'uri': uri, 'position': int(position) if position.isdigit() else 1,
                    'seek': str(track.get('position') or '')}
        with _PARKED_LOCK:
            if CLIP_URI.search(uri):
                # A second stop/pause: keep the stream remembered by the first one.
                record = _PARKED.get(self.ip) or {'uri': '', 'meta': ''}
            else:
                record = {'uri': uri, 'meta': str(media.get('CurrentURIMetaData') or '')}
            _PARKED[self.ip] = record
        return record

    @staticmethod
    def _restore_queue(coordinator, queue: dict) -> None:
        """Select the queue track and position again without starting playback."""
        coordinator.play_from_queue(max(queue['position'], 1) - 1, start=False)
        if re.fullmatch(r'\d+:\d\d:\d\d', queue.get('seek') or ''):
            try:
                coordinator.seek(queue['seek'])
            except Exception:
                LOG.warning('sonos_clip_seek_failed', exc_info=True)

    def _wait_clip(self, coordinator, max_seconds: float) -> None:
        """Block until the clip stops (it must have started first), capped by ``max_seconds``."""
        started = time.monotonic()
        seen_playing = False
        while time.monotonic() - started < max_seconds:
            state = self._transport_state(coordinator)
            if state == 'PLAYING':
                seen_playing = True
            elif state != 'TRANSITIONING' and (seen_playing or time.monotonic() - started > 3):
                return
            time.sleep(CLIP_POLL_SECONDS)
        LOG.warning('sonos_clip_timeout seconds=%.1f', max_seconds)

    def enqueue_spotify(self, uri: str, title: str = '') -> int:
        """Append a Spotify item without changing the current transport state."""
        with timed_step('add_to_queue', self._clock, source='spotify', kind=_spotify_kind(uri)):
            return self._call(f'adding {uri} to the queue', self._add_share_link,
                              self.coordinator, uri, title, timeout=self._start_timeout())
