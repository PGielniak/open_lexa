"""Radio start path: per-step timing logs, Play handling, favorites/TuneIn caches."""
from __future__ import annotations

import logging

import pytest
import requests

from open_lexa.handlers.base import CommandRequest
from open_lexa.handlers.sonos import handler as handler_module
from open_lexa.handlers.sonos import sonos as sonos_module
from open_lexa.handlers.sonos.handler import SonosHandler
from open_lexa.handlers.sonos.sonos import SonosError, SonosSpeaker
from open_lexa.handlers.sonos.tunein import TuneInClient, TuneInError

ZET = {'id': 's15990', 'title': 'Radio Zet'}
FAVORITES = {'favorites': [
    {'title': 'Chill', 'uri': 'x-rincon-cpcontainer:abc', 'meta': ''},
    {'title': 'Trójka', 'uri': 'x-rincon-mp3radio:http://stream/trojka', 'meta': '<DIDL/>'},
]}


class Clock:
    """Monotonic clock advanced only by the code under test (sleep) or the test."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Coordinator:
    def __init__(self, clock, *, states=(), play_error=None, set_error=None,
                 set_seconds=0.0, play_seconds=0.0):
        self.clock = clock
        self.states = list(states)
        self.play_error = play_error
        self.set_error = set_error
        self.set_seconds = set_seconds
        self.play_seconds = play_seconds
        self.sent = []
        coordinator = self

        class AVTransport:
            def SetAVTransportURI(self, args, timeout=None):
                coordinator.clock.now += coordinator.set_seconds
                coordinator.sent.append(('SetAVTransportURI', dict(args)['CurrentURI'], timeout))
                if coordinator.set_error:
                    raise coordinator.set_error

        self.avTransport = AVTransport()

    def play(self, timeout=None):
        self.clock.now += self.play_seconds
        self.sent.append(('Play', timeout))
        if self.play_error:
            raise self.play_error

    def get_current_transport_info(self):
        state = self.states.pop(0) if len(self.states) > 1 else (self.states or ['PLAYING'])[0]
        if isinstance(state, Exception):
            raise state
        return {'current_transport_state': state}


class Device:
    def __init__(self, result=FAVORITES):
        self.result = result
        self.listings = 0

    def get_sonos_favorites(self):
        self.listings += 1
        return self.result


def make_speaker(monkeypatch, coordinator=None, device=None, clock=None, watch=True):
    clock = clock or Clock()
    speaker = SonosSpeaker('192.0.2.10')
    speaker._clock = clock
    speaker._sleep = clock.sleep
    speaker.watch_stream_start = watch
    speaker._spawn = lambda target, *args: target(*args)  # run the watcher inline
    device = device or Device()
    monkeypatch.setattr(speaker, '_soco', lambda: device)
    if coordinator is not None:
        monkeypatch.setattr(SonosSpeaker, 'coordinator', property(lambda self: coordinator))
    return speaker, device, clock


def steps(caplog, step):
    return [r.getMessage() for r in caplog.records
            if r.getMessage().startswith('sonos_step') and f' step={step} ' in r.getMessage()]


# --- Play handling ---------------------------------------------------------------------

def _deferred(monkeypatch, speaker):
    """Collect spawned threads (Play, watcher) instead of running them."""
    spawned = []
    speaker._spawn = lambda target, *args: spawned.append((target, args))
    monkeypatch.setattr(sonos_module, 'PLAY_FAULT_WAIT', 0.01)
    return spawned


def test_unanswered_play_is_still_starting_and_watcher_logs_first_playing(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    clock = Clock()
    coordinator = Coordinator(clock, set_seconds=0.8, play_seconds=12.0,
                              states=['TRANSITIONING'] * 10 + ['PLAYING'])
    speaker, _, _ = make_speaker(monkeypatch, coordinator, clock=clock)
    spawned = _deferred(monkeypatch, speaker)
    token = sonos_module.LOG_SESSION.set('abc123')
    try:
        speaker.play_tunein('s15990', 'Radio Zet')
    finally:
        sonos_module.LOG_SESSION.reset(token)

    # The command returned while Play was still buffering on its thread.
    assert coordinator.sent == [
        ('SetAVTransportURI', 'x-sonosapi-stream:s15990?sid=254&flags=8224&sn=0', 20.0)]
    assert steps(caplog, 'set_uri') == [
        'sonos_step session=abc123 step=set_uri source=tunein scheme=x-sonosapi-stream '
        'status=ok duration_ms=800']
    assert steps(caplog, 'play') == [
        'sonos_step session=abc123 step=play source=tunein scheme=x-sonosapi-stream '
        'status=pending duration_ms=0']
    for target, args in spawned:  # Play (keeps the full timeout), then the watcher
        target(*args)
    assert coordinator.sent[-1] == ('Play', 20.0)
    assert steps(caplog, 'play_ack') == [
        'sonos_step session=abc123 step=play_ack source=tunein scheme=x-sonosapi-stream '
        'status=ok duration_ms=12000']
    # 0.8 s SetAVTransportURI + 12 s Play + 10 polls x 0.5 s.
    assert steps(caplog, 'first_playing') == [
        'sonos_step session=abc123 step=first_playing source=tunein scheme=x-sonosapi-stream '
        'status=playing state=PLAYING duration_ms=17800']


@pytest.mark.parametrize('error, status', [
    (requests.exceptions.ReadTimeout('Read timed out'), 'timeout'),
    (requests.exceptions.ConnectionError('reset'), 'error'),
])
def test_late_play_failure_is_logged_after_the_command_returned(monkeypatch, caplog, error, status):
    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    coordinator = Coordinator(Clock(), play_error=error, states=['STOPPED'])
    speaker, _, _ = make_speaker(monkeypatch, coordinator, watch=False)
    spawned = _deferred(monkeypatch, speaker)
    speaker.play_tunein('s15990', 'Radio Zet')  # no exception: nothing answered in time
    [(target, args)] = spawned
    target(*args)
    [record] = [r for r in caplog.records if 'step=play_ack' in r.getMessage()]
    assert f'status={status} ' in record.getMessage() and record.levelno == logging.WARNING


def test_quick_read_timeout_counts_as_still_starting(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    coordinator = Coordinator(Clock(), play_error=requests.exceptions.ReadTimeout('timed out'))
    speaker, _, _ = make_speaker(monkeypatch, coordinator, watch=False)
    speaker.play_tunein('s15990', 'Radio Zet')
    assert 'status=pending' in steps(caplog, 'play')[0]


@pytest.mark.parametrize('error', [
    pytest.param(requests.exceptions.ConnectionError('No route to host'), id='connection'),
    pytest.param(requests.exceptions.ConnectTimeout('connect timeout'), id='connect-timeout'),
    pytest.param(None, id='upnp-fault'),
])
def test_play_faults_still_fail_the_command(monkeypatch, caplog, error):
    from soco.exceptions import SoCoUPnPException

    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    error = error or SoCoUPnPException('UPnP Error 701', '701', '<xml/>')
    coordinator = Coordinator(Clock(), play_error=error)
    speaker, _, _ = make_speaker(monkeypatch, coordinator)
    with pytest.raises(SonosError, match='playing TuneIn station s15990 failed'):
        speaker.play_tunein('s15990', 'Radio Zet')
    assert 'status=error' in steps(caplog, 'play')[0]
    assert steps(caplog, 'first_playing') == []  # no watcher for a failed start


def test_set_uri_failure_fails_without_sending_play(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    clock = Clock()
    coordinator = Coordinator(clock, set_seconds=20.0,
                              set_error=requests.exceptions.ReadTimeout('read timeout=20'))
    speaker, _, _ = make_speaker(monkeypatch, coordinator, clock=clock)
    with pytest.raises(SonosError, match='playing the favorite failed'):
        speaker.play_favorite_item({'title': 'Trójka', 'uri': 'x-rincon-mp3radio:http://x',
                                    'meta': ''})
    assert coordinator.sent == [('SetAVTransportURI', 'x-rincon-mp3radio:http://x', 20.0)]
    assert steps(caplog, 'set_uri') == [
        'sonos_step session=- step=set_uri source=favorite scheme=x-rincon-mp3radio '
        'status=error duration_ms=20000']


def test_non_radio_favorites_keep_the_full_play_wait(monkeypatch):
    coordinator = Coordinator(Clock())
    speaker, _, _ = make_speaker(monkeypatch, coordinator)
    speaker.play_favorite_item({'title': 'Song', 'uri': 'x-sonos-spotify:track', 'meta': '<DIDL/>'})
    assert coordinator.sent[-1] == ('Play', 20.0)


@pytest.mark.parametrize('states, status, level', [
    (['TRANSITIONING', 'TRANSITIONING', 'STOPPED'], 'stopped', logging.WARNING),
    (['TRANSITIONING'], 'timeout', logging.WARNING),
    ([OSError('gone')], 'error', logging.WARNING),  # no poll ever answered
    ([OSError('busy'), 'TRANSITIONING', 'PLAYING'], 'playing', logging.INFO),
])
def test_watcher_reports_streams_that_never_play(monkeypatch, caplog, states, status, level):
    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    coordinator = Coordinator(Clock(), states=states)
    speaker, _, _ = make_speaker(monkeypatch, coordinator)
    speaker.play_tunein('s15990', 'Radio Zet')  # the command itself succeeded
    [record] = [r for r in caplog.records if 'step=first_playing' in r.getMessage()]
    assert f'status={status} ' in record.getMessage() and record.levelno == level
    if status == 'timeout':
        assert 'duration_ms=45000' in record.getMessage()


def test_watcher_stops_when_a_newer_stream_was_started(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    coordinator = Coordinator(Clock(), states=['TRANSITIONING'])
    speaker, _, _ = make_speaker(monkeypatch, coordinator)
    spawned = _deferred(monkeypatch, speaker)
    speaker.play_tunein('s15990', 'Radio Zet')
    speaker.play_tunein('s1217', 'RMF FM')
    watchers = [(t, a) for t, a in spawned if getattr(t, '__name__', '') == '_watch_stream']
    target, args = watchers[0]
    target(*args)
    assert 'status=superseded' in steps(caplog, 'first_playing')[0]


# --- favorites cache -------------------------------------------------------------------

def test_favorites_are_cached_until_the_ttl_expires(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    speaker, device, clock = make_speaker(monkeypatch)
    assert speaker.find_favorite('Trójka', radio_only_fuzzy=True)['uri'].startswith('x-rincon-mp3radio')
    assert speaker.find_favorite('Radio Zet', radio_only_fuzzy=True) is None
    assert device.listings == 1  # a radio miss falls back to TuneIn, no refetch
    clock.now += sonos_module.FAVORITES_TTL - 1
    speaker.radio_favorites()
    assert device.listings == 1
    clock.now += 2
    speaker.favorites()
    assert device.listings == 2
    assert [m.split(' step=favorites ')[1].split(' duration')[0]
            for m in steps(caplog, 'favorites')] == ['cached=0 status=ok', 'cached=1 status=ok', 'cached=1 status=ok',
                         'cached=0 status=ok']


def test_play_favorite_rereads_a_cached_listing_on_a_miss(monkeypatch):
    coordinator = Coordinator(Clock())
    speaker, device, _ = make_speaker(monkeypatch, coordinator)
    speaker.favorites()
    device.result = {'favorites': FAVORITES['favorites'] + [
        {'title': 'New Station', 'uri': 'x-rincon-mp3radio:http://new', 'meta': ''}]}
    assert speaker.play_favorite('New Station') == 'New Station'
    assert device.listings == 2
    # A miss on a listing that was just fetched does not fetch again.
    with pytest.raises(SonosError, match='not found'):
        speaker.play_favorite('Missing')
    assert device.listings == 3


# --- handler: TuneIn cache, session, warm-up ---------------------------------------------

def radio_handler(monkeypatch, *, search=None, device=None):
    clock = Clock()
    searches = []
    coordinator = Coordinator(clock)
    device = device or Device()

    class Speaker(SonosSpeaker):
        watch_stream_start = True
        _spawn = staticmethod(lambda target, *args: target(*args))

    class TuneIn(TuneInClient):
        def search(self, query):
            searches.append(query)
            return (search or {}).get(query, [])

    monkeypatch.setattr(SonosSpeaker, '_soco', lambda self: device)
    monkeypatch.setattr(SonosSpeaker, 'coordinator', property(lambda self: coordinator))
    handler = SonosHandler()
    handler.speaker_factory = Speaker
    handler.tunein_factory = TuneIn
    handler._clock = clock
    handler.configure({'enabled': True, 'speaker_ip': '192.0.2.10'})
    handler.speaker._clock = clock
    return handler, searches, coordinator, clock


def test_tunein_results_are_cached_per_station_name(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    handler, searches, coordinator, clock = radio_handler(
        monkeypatch, search={'Radio Zet': [ZET], 'radio zet': [ZET]})
    request = CommandRequest('play_radio', {'station': 'Radio Zet'}, session='s1')
    assert handler.handle(request).status == 'handled'
    assert handler.handle(CommandRequest('play_radio', {'station': 'radio zet'})).status == 'handled'
    assert searches == ['Radio Zet']
    assert [call for call in coordinator.sent if call[0] == 'SetAVTransportURI'][-1][1] == (
        'x-sonosapi-stream:s15990?sid=254&flags=8224&sn=0')
    tunein_steps = steps(caplog, 'tunein_search')
    assert tunein_steps[0].startswith(
        'sonos_step session=s1 step=tunein_search cached=0 status=ok station_id=s15990 duration_ms=')
    assert 'session=- step=tunein_search cached=1' in tunein_steps[1]
    # Session flows into the speaker's steps and is reset after the command.
    assert steps(caplog, 'set_uri')[0].startswith('sonos_step session=s1 step=set_uri source=tunein')
    assert steps(caplog, 'first_playing')[0].startswith('sonos_step session=s1 ')
    assert sonos_module.LOG_SESSION.get() is None

    clock.now += handler_module.STATION_CACHE_TTL + 1
    handler.handle(CommandRequest('play_default_radio'))
    assert searches == ['Radio Zet', 'Radio Zet']


def test_tunein_misses_are_not_cached(monkeypatch):
    handler, searches, _, _ = radio_handler(monkeypatch)
    for _ in range(2):
        result = handler.handle(CommandRequest('play_radio', {'station': 'Nowhere FM'}))
        assert result.status == 'failed' and 'no TuneIn station matches' in result.error
    assert searches == ['Nowhere FM', 'Nowhere FM']


def test_configure_warms_favorites_and_default_station(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    monkeypatch.setattr(SonosHandler, 'warm_cache', True)
    monkeypatch.setattr(SonosHandler, '_spawn', staticmethod(lambda target: target()))
    handler, searches, coordinator, _ = radio_handler(monkeypatch, search={'Radio Zet': [ZET]})
    device = handler.speaker._soco()
    assert device.listings == 1 and searches == ['Radio Zet']
    assert coordinator.sent == []  # warming never touches playback
    assert any(r.getMessage().startswith('sonos_warm status=ok') for r in caplog.records)
    assert handler.handle(CommandRequest('play_default_radio')).status == 'handled'
    assert device.listings == 1 and searches == ['Radio Zet']


def test_warm_up_failure_is_logged_not_raised(monkeypatch, caplog):
    monkeypatch.setattr(SonosHandler, 'warm_cache', True)
    monkeypatch.setattr(SonosHandler, '_spawn', staticmethod(lambda target: target()))

    class Broken(Device):
        def get_sonos_favorites(self):
            raise OSError('No route to host')

    radio_handler(monkeypatch, device=Broken())
    assert any('sonos_warm status=failed' in r.getMessage() for r in caplog.records)


def test_disabled_handler_does_not_warm(monkeypatch):
    monkeypatch.setattr(SonosHandler, 'warm_cache', True)
    spawned = []
    monkeypatch.setattr(SonosHandler, '_spawn', staticmethod(spawned.append))
    SonosHandler().configure({'enabled': False})
    assert spawned == []


def test_untitled_favorites_never_match(monkeypatch):
    untitled = {'favorites': [
        {'title': '', 'uri': 'x-rincon-mp3radio:http://untitled', 'meta': ''},
        {'title': '   ', 'uri': 'x-sonosapi-stream:s1?sid=254', 'meta': ''},
    ] + FAVORITES['favorites']}
    speaker, _, _ = make_speaker(monkeypatch, device=Device(untitled))
    assert speaker.find_favorite('Radio Zet', radio_only_fuzzy=True) is None
    assert speaker.find_favorite('Radio Zet') is None
    assert speaker.find_favorite('trójka', radio_only_fuzzy=True)['title'] == 'Trójka'
    assert [favorite['title'] for favorite in speaker.favorites()] == ['Chill', 'Trójka']


def test_failed_tunein_search_is_timed(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    handler, _, _, _ = radio_handler(monkeypatch)
    handler.handle(CommandRequest('play_radio', {'station': 'Nowhere FM'}, session='s9'))
    assert steps(caplog, 'tunein_search')[0].startswith(
        'sonos_step session=s9 step=tunein_search cached=0 status=error station_id=- ')


def test_tunein_misses_raise_tunein_error(monkeypatch):
    handler, _, _, _ = radio_handler(monkeypatch)
    with pytest.raises(TuneInError):
        handler._find_station('Nowhere FM')
