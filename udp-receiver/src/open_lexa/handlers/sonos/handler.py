"""Sonos playback handler: Spotify search, TuneIn radio, favorites, transport, volume.

Configuration section in ``_config/handlers.json`` (edited in the admin
portal under Ustawienia → Sonos / Spotify)::

    {"sonos": {
        "enabled": true,
        "speaker_ip": "192.168.1.42",
        "default_favorite": "Chill",        # Sonos favorite for bare "włącz muzykę"
        "default_radio": "Radio Zet",       # station for bare "włącz radio"
        "radio_stations": "Radio Zet, RMF FM, Radio 357",  # "włącz losowe radio" pool
        "volume_step": 5,
        "volume_max": 60,
        "timeout": 5,
        "spotify": {"client_id": "...", "client_secret": "...", "market": "PL"}
    }}
"""
from __future__ import annotations

import logging
import random
import re
import threading
import time
from dataclasses import replace

from ...announce import confirmation_phrases
from ..base import HandlerConfigError, HandlerResult, MCPServer, MCPTool
from .confirm import Confirmations
from .sonos import LOG_SESSION, SonosError, SonosSpeaker, timed_step
from .spotify import SpotifyClient, SpotifyError
from .tunein import TuneInClient, TuneInError, compact, is_generic_radio

LOG = logging.getLogger('open_lexa.handlers.sonos')

# Only a genre name (not an artist/title) should start a playlist, not the
# first unrelated track returned by Spotify's multi-type search.
GENRES = {
    'drum and bass': 'drum and bass', 'dram and bass': 'drum and bass',
    'drum & bass': 'drum and bass', 'drum bass': 'drum and bass',
    'dnb': 'drum and bass',
    'ambient': 'ambient', 'blues': 'blues', 'country': 'country',
    'disco': 'disco', 'dubstep': 'dubstep', 'funk': 'funk',
    'hip hop': 'hip hop', 'hip-hop': 'hip hop', 'hip hopu': 'hip hop',
    'house': 'house', 'jazz': 'jazz', 'jazzu': 'jazz',
    'klasyczna': 'classical', 'classical': 'classical',
    'metal': 'metal', 'metalu': 'metal', 'pop': 'pop', 'popu': 'pop',
    'punk': 'punk', 'rap': 'rap', 'rapu': 'rap',
    'reggae': 'reggae', 'rock': 'rock', 'rocka': 'rock', 'soul': 'soul',
    'techno': 'techno', 'trance': 'trance',
}


DEFAULT_RADIO = 'Radio Zet'
# Stations verified on TuneIn; extended by radio favorites at runtime.
DEFAULT_RADIO_STATIONS = ('Radio Zet', 'RMF FM', 'Radio 357', 'Radio Nowy Świat',
                          'Antyradio', 'TOK FM', 'Chillizet', 'ESKA')
RANDOM_RADIO_ATTEMPTS = 3
# Resolved TuneIn stations per spoken name; guide ids are stable for months.
STATION_CACHE_TTL = 24 * 3600.0


def _warm_thread(target) -> None:
    threading.Thread(target=target, daemon=True, name='sonos-warm').start()


def _station_list(value) -> list[str]:
    """Accept a list or a comma/newline separated string from the admin form."""
    items = value if isinstance(value, (list, tuple)) else re.split(r'[,\n;]', str(value or ''))
    stations, seen = [], set()
    for item in items:
        name = str(item).strip()
        if name and compact(name) not in seen:
            seen.add(compact(name))
            stations.append(name)
    return stations


def _clamp(value, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


# name, description, argument properties, required, then the confirmation:
# admin label, default phrase, announcement order (see MCPTool.order) and what
# the clip does to the previous playback (SonosSpeaker.play_clip ``after``):
# 'none' when the tool starts new playback anyway, 'park' after stop/pause.
TOOLS = (
    ('play_music', 'Włącz domyślną playlistę Sonos, np. „włącz muzykę”.', {}, [],
     'Domyślna playlista', 'Okej, włączam muzykę.', 'overlap', 'none'),
    ('play_spotify', 'Włącz Spotify lub wyszukaj wskazaną muzykę. '
     'Nie używaj dla stacji radiowych.',
     {'search_query': {'type': 'string', 'description': 'Tytuł, artysta lub gatunek; pomiń dla domyślnej playlisty.'}}, [],
     'Spotify', 'Okej, uruchamiam Spotify.', 'overlap', 'none'),
    ('queue_spotify', 'Dodaj muzykę ze Spotify do kolejki.',
     {'search_query': {'type': 'string', 'minLength': 1}}, ['search_query'],
     'Dodanie do kolejki', 'Okej, dodaję do kolejki.', 'before', 'full'),
    ('play_radio', 'Włącz wskazaną stację radiową (TuneIn lub ulubione Sonos), '
     'np. „włącz RMF FM”, „puść Radio 357”.',
     {'station': {'type': 'string', 'minLength': 1,
                  'description': 'Nazwa stacji w mianowniku, np. „RMF FM”, „Radio Zet”.'}},
     ['station'], 'Wybrane radio', 'Okej, włączam radio.', 'overlap', 'none'),
    ('play_default_radio', 'Włącz domyślne radio, gdy nie podano stacji, '
     'np. „włącz radio”.', {}, [],
     'Domyślne radio', 'Okej, włączam radio.', 'overlap', 'none'),
    ('play_random_radio', 'Włącz losową stację radiową, np. „włącz losowe radio”.', {}, [],
     'Losowe radio', 'Okej, losuję stację.', 'overlap', 'none'),
    ('stop', 'Zatrzymaj muzykę.', {}, [], 'Stop', 'Zatrzymuję.', 'after', 'park'),
    ('pause', 'Wstrzymaj muzykę.', {}, [], 'Pauza', 'Pauza.', 'after', 'park'),
    ('resume', 'Wznów odtwarzanie.', {}, [], 'Wznowienie', 'Wznawiam.', 'before', 'full'),
    ('next_track', 'Odtwórz następny utwór.', {}, [],
     'Następny utwór', 'Następny utwór.', 'after', 'full'),
    ('previous_track', 'Odtwórz poprzedni utwór.', {}, [],
     'Poprzedni utwór', 'Poprzedni utwór.', 'after', 'full'),
    ('volume_up', 'Zwiększ głośność o opcjonalny krok.',
     {'level': {'type': 'integer', 'minimum': 1, 'maximum': 100}}, [],
     'Głośniej', 'Głośniej.', 'after', 'full'),
    ('volume_down', 'Zmniejsz głośność o opcjonalny krok.',
     {'level': {'type': 'integer', 'minimum': 1, 'maximum': 100}}, [],
     'Ciszej', 'Ciszej.', 'after', 'full'),
    ('volume_set', 'Ustaw głośność na podany poziom.',
     {'level': {'type': 'integer', 'minimum': 0, 'maximum': 100}}, ['level'],
     'Ustaw głośność', 'Ustawiam głośność.', 'after', 'full'),
)
RESTORE = {name: restore for name, *_, restore in TOOLS}
ORDER = {name: order for name, *_, order, _ in TOOLS}


class SonosHandler(MCPServer):
    """Plays Spotify and Sonos favorites through SoCo on one speaker."""

    id = 'sonos'
    version = '1'
    priority = 50
    speaks = True  # owns the speaker: plays every confirmation
    tools = tuple(
        MCPTool(name, description, {
            'type': 'object', 'properties': properties,
            'required': required, 'additionalProperties': False,
        }, label=label, confirmation=phrase, order=order)
        for name, description, properties, required, label, phrase, order, _ in TOOLS
    )

    # Overridable in tests; production builds the real clients lazily.
    speaker_factory = SonosSpeaker
    spotify_factory = SpotifyClient
    tunein_factory = TuneInClient
    _speaker = None
    _speaker_key = None
    _spotify = None
    _tunein = None
    # Pre-fetch favorites and the default station after configure (off in tests).
    warm_cache = True
    _spawn = staticmethod(_warm_thread)
    _clock = staticmethod(time.monotonic)

    def __init__(self) -> None:
        super().__init__()
        self.confirmations = Confirmations(lambda: self.speaker, RESTORE)
        self.configure({})

    def configure(self, config, *, clips=None) -> None:
        super().configure(config)
        self.speaker_ip = str(self.config.get('speaker_ip') or '').strip()
        if self.enabled and not self.speaker_ip:
            raise HandlerConfigError('speaker_ip is required when the handler is enabled')
        self.default_favorite = str(self.config.get('default_favorite') or '').strip()
        self.default_radio = str(self.config.get('default_radio') or '').strip() or DEFAULT_RADIO
        self.radio_stations = (_station_list(self.config.get('radio_stations'))
                               or list(DEFAULT_RADIO_STATIONS))
        self.volume_step = _clamp(self.config.get('volume_step'), 5, 1, 25)
        self.volume_max = _clamp(self.config.get('volume_max'), 60, 0, 100)
        self.timeout = _clamp(self.config.get('timeout'), 5, 1, 60)
        spotify = self.config.get('spotify') if isinstance(self.config.get('spotify'), dict) else {}
        self.spotify_id = str(spotify.get('client_id') or '').strip()
        self.spotify_secret = str(spotify.get('client_secret') or '').strip()
        self.spotify_market = str(spotify.get('market') or 'PL').strip()
        # Rebuild lazily-created clients so new settings take effect. The
        # speaker stays when it is the same one: it remembers parked radio.
        if self._speaker_key != (self.speaker_ip, self.timeout):
            self._speaker = None
        self._spotify = None
        self._tunein = None
        self._stations: dict[str, tuple[float, dict]] = {}
        self.confirmations.configure(self.config, clips, {
            key: phrase for key, _, phrase in confirmation_phrases([self])})
        if self.enabled and self.warm_cache:
            speaker, tunein = self.speaker, self.tunein  # built here, used by the thread
            self._spawn(lambda: self._warm(speaker, tunein))

    def _warm(self, speaker, tunein) -> None:
        """Fill the favorites and default-station caches before the first command."""
        started = self._clock()
        try:
            if speaker.find_favorite(self.default_radio, radio_only_fuzzy=True) is None:
                self._find_station(self.default_radio, tunein)
        except Exception as exc:
            LOG.warning('sonos_warm status=failed error=%s', exc)
            return
        LOG.info('sonos_warm status=ok duration_ms=%d',
                 round((self._clock() - started) * 1000))

    @property
    def speaker(self) -> SonosSpeaker:
        if self._speaker is None:
            self._speaker = self.speaker_factory(self.speaker_ip, timeout=self.timeout)
            self._speaker_key = (self.speaker_ip, self.timeout)
        return self._speaker

    @property
    def spotify(self) -> SpotifyClient:
        if self._spotify is None:
            self._spotify = self.spotify_factory(self.spotify_id, self.spotify_secret,
                                                 market=self.spotify_market,
                                                 timeout=float(self.timeout) * 2)
        return self._spotify

    @property
    def tunein(self) -> TuneInClient:
        if self._tunein is None:
            self._tunein = self.tunein_factory(timeout=float(self.timeout) * 2)
        return self._tunein

    def list_tools(self) -> list[MCPTool]:
        """Static tools, with the configured stations as ``examples`` for ``station``.

        The model gets them as hints for the station name.
        """
        stations = _station_list([self.default_radio, *self.radio_stations])
        tools = []
        for tool in super().list_tools():
            if tool.name == 'play_radio':
                schema = dict(tool.input_schema)
                properties = dict(schema['properties'])
                properties['station'] = {**properties['station'], 'examples': stations}
                tool = replace(tool, input_schema={**schema, 'properties': properties})
            tools.append(tool)
        return tools

    # --- introspection ----------------------------------------------------------------

    def status(self) -> dict:
        return {'enabled': self.enabled, 'speaker_ip': self.speaker_ip or None,
                'default_favorite': self.default_favorite or None,
                'default_radio': self.default_radio,
                'radio_stations': self.radio_stations,
                'spotify_configured': bool(self.spotify_id and self.spotify_secret)}

    def test(self) -> dict:
        """Reach the speaker and report what it plays (admin "Test" button)."""
        return self.speaker.info()

    # --- execution --------------------------------------------------------------------

    def say(self, key: str, *, error: str | None = None, session: str | None = None) -> bool:
        return self.confirmations.say(key, error=error, session=session)

    def handle(self, request) -> HandlerResult:
        if not self.enabled:
            return HandlerResult.skipped('sonos handler is disabled')
        token = LOG_SESSION.set(request.session)
        try:
            if ORDER.get(request.tool) == 'overlap':
                # Lookups run while the clip plays; playback waits for its end.
                with self.confirmations.overlapping(request.tool, request.session):
                    return self._handle(request)
            self.confirmations.wait_pending()
            return self._handle(request)
        except (SonosError, SpotifyError, TuneInError) as exc:
            LOG.exception('sonos_tool_error session=%s tool=%s',
                          request.session or '-', request.tool)
            return HandlerResult.failed(str(exc))
        finally:
            LOG_SESSION.reset(token)

    def _handle(self, request) -> HandlerResult:
        tool = request.tool
        if tool == 'play_spotify':
            return self._play_spotify(request)
        if tool == 'queue_spotify':
            return self._queue_spotify(request)
        if tool == 'play_music':
            return self._play_default()
        if tool == 'play_radio':
            station = str(request.arguments.get('station') or '').strip()
            if is_generic_radio(station):  # "włącz radio" sent as station="radio"
                return self._play_station(self.default_radio)
            return self._play_station(station)
        if tool == 'play_default_radio':
            return self._play_station(self.default_radio)
        if tool == 'play_random_radio':
            return self._play_random_radio()
        if tool == 'stop':
            self.speaker.stop()
            return HandlerResult.handled('Zatrzymane')
        if tool == 'pause':
            self.speaker.pause()
            return HandlerResult.handled('Pauza')
        if tool == 'resume':
            if self.speaker.play() is False:
                return HandlerResult.skipped('nothing to resume')
            return HandlerResult.handled('Wznawiam')
        if tool == 'next_track':
            self.speaker.next()
            return HandlerResult.handled('Następny utwór')
        if tool == 'previous_track':
            self.speaker.previous()
            return HandlerResult.handled('Poprzedni utwór')
        if tool in ('volume_up', 'volume_down', 'volume_set'):
            return self._volume(tool, request)
        return HandlerResult.skipped(f'tool {tool!r} is not executed by this handler')

    def _play_spotify(self, request) -> HandlerResult:
        query = (request.arguments.get('search_query') or '').strip()
        if not query:
            return self._play_default(source_label='Spotify')
        with timed_step('spotify_search', self._clock):
            result = self._resolve_spotify(query, request.text)
        self.confirmations.wait_clip()
        self.speaker.play_spotify(result['uri'], result['title'])
        return HandlerResult.handled(f"Gram {result['title']} ze Spotify", **result)

    def _queue_spotify(self, request) -> HandlerResult:
        query = (request.arguments.get('search_query') or '').strip()
        if not query:
            return HandlerResult.skipped('no search query to add to the queue')
        with timed_step('spotify_search', self._clock):
            result = self._resolve_spotify(query, request.text)
        position = self.speaker.enqueue_spotify(result['uri'], result['title'])
        return HandlerResult.handled(f"Dodano {result['title']} do kolejki", position=position,
                                     **result)

    def _resolve_spotify(self, query: str, text: str | None) -> dict:
        """Route an utterance to a track, genre playlist or artist playlist."""
        utterance = (text or '').casefold()
        preferred = ('playlist' if 'playlist' in utterance else
                      'album' if 'album' in utterance else
                      'artist' if any(word in utterance for word in ('artyst', 'wykonawc', 'zespoł', 'zespol'))
                      else None)
        if preferred == 'artist':
            return self.spotify.search_artist_playlist(query)
        if any(word in utterance for word in ('utwór', 'utwor', 'piosenk')):
            return self.spotify.search_track(query)
        genre = (GENRES.get(' '.join(query.casefold().split()))
                 if preferred in (None, 'playlist') else None)
        if 'gatunk' in utterance:
            genre = genre or query
        if genre and preferred in (None, 'playlist'):
            return self.spotify.search_genre_playlist(genre)
        return self.spotify.search_best(query, preferred=preferred)

    def _play_station(self, name: str) -> HandlerResult:
        """Sonos favorite (exact, then radio substring) first, then TuneIn search."""
        favorite = self.speaker.find_favorite(name, radio_only_fuzzy=True)
        if favorite is not None:
            self.confirmations.wait_clip()
            self.speaker.play_favorite_item(favorite)
            return HandlerResult.handled(f"Włączam {favorite['title']}",
                                         station=favorite['title'], source='favorite')
        station = self._find_station(name)
        self.confirmations.wait_clip()
        self.speaker.play_tunein(station['id'], station['title'])
        return HandlerResult.handled(f"Włączam {station['title']}", station=station['title'],
                                     station_id=station['id'], source='tunein')

    def _find_station(self, name: str, tunein: TuneInClient | None = None) -> dict:
        """TuneIn search, cached per compacted name for ``STATION_CACHE_TTL``. Misses are not cached."""
        key = compact(name)
        started = self._clock()
        entry = self._stations.get(key)
        cached = entry is not None and started - entry[0] < STATION_CACHE_TTL
        station = None
        try:
            if cached:
                station = entry[1]
            else:
                station = (tunein or self.tunein).find_station(name)
                self._stations[key] = (self._clock(), dict(station))
        finally:
            LOG.info('sonos_step session=%s step=tunein_search cached=%d status=%s '
                     'station_id=%s duration_ms=%d', LOG_SESSION.get() or '-', cached,
                     'ok' if station else 'error', station['id'] if station else '-',
                     round(max(0.0, self._clock() - started) * 1000))
        return dict(station)

    def _play_random_radio(self) -> HandlerResult:
        """Random pick from configured stations plus radio favorites, not the current one."""
        pool = list(self.radio_stations)
        try:
            pool += [favorite['title'] for favorite in self.speaker.radio_favorites()]
        except SonosError:
            LOG.warning('sonos_radio_favorites_unavailable', exc_info=True)
        pool = _station_list(pool)
        playing = compact(self.speaker.current_channel())
        if playing and len(pool) > 1:
            pool = [name for name in pool if compact(name) != playing] or pool
        random.shuffle(pool)
        errors = []
        for name in pool[:RANDOM_RADIO_ATTEMPTS]:
            try:
                return self._play_station(name)
            except TuneInError as exc:
                LOG.warning('sonos_random_radio_skip station=%r error=%s', name, exc)
                errors.append(str(exc))
        return HandlerResult.failed('no random station could be played: ' + '; '.join(errors))

    def _play_default(self, source_label: str = '') -> HandlerResult:
        """Bare music command: play the configured personal Sonos favorite."""
        if self.default_favorite:
            self.confirmations.wait_clip()
            title = self.speaker.play_favorite(self.default_favorite)
            label = f' ({source_label})' if source_label else ''
            return HandlerResult.handled(f'Włączam {title}{label}', favorite=title)
        return HandlerResult.skipped('set default_favorite in Sonos settings to your playlist')

    def _volume(self, tool: str, request) -> HandlerResult:
        current = self.speaker.get_volume()
        if tool == 'volume_set':
            level = str(request.arguments.get('level') if request.arguments.get('level') is not None else '').strip()
            try:
                target = max(0, min(self.volume_max, int(level)))
            except ValueError:
                return HandlerResult.skipped(f'no usable volume level in {level!r}')
        elif tool == 'volume_up':
            step = self._volume_step(request)
            if step is None:
                return HandlerResult.skipped('invalid volume step')
            if current >= self.volume_max:
                return HandlerResult.skipped('volume is already at or above the configured maximum')
            target = min(self.volume_max, current + step)
        else:
            step = self._volume_step(request)
            if step is None:
                return HandlerResult.skipped('invalid volume step')
            target = max(0, current - step)
        self.speaker.set_volume(target)
        return HandlerResult.handled(f'Głośność {target}', volume_from=current, volume_to=target)

    def _volume_step(self, request) -> int | None:
        raw = request.arguments.get('level')
        if raw is None or str(raw).strip() == '':
            return self.volume_step
        try:
            step = int(raw)
        except (TypeError, ValueError):
            return None
        return step if step > 0 else None


def create() -> SonosHandler:
    return SonosHandler()
