"""ShareLink metadata sent to Sonos, built by the real SoCo plugin; no network."""
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import pytest

from open_lexa.handlers.sonos.sonos import SonosSpeaker

pytest.importorskip('soco')


@pytest.mark.parametrize('title', [
    # The playlist that Sonos refused with UPnP 800.
    'chase & status, Prodigy,  Pendulum, Subfocus, Rudimental, DnB & Dub',
    'Radio <Edit>',
    'Already &amp; literal',
    'Zażółć "gęślą" \'jaźń\'',
    '',
])
@pytest.mark.parametrize('method', ['play_spotify', 'enqueue_spotify'])
def test_share_link_metadata_is_valid_xml(method, title):
    sent = []

    def add(arguments, **_):
        sent.append(dict(arguments))
        return {'FirstTrackNumberEnqueued': '3'}

    coordinator = SimpleNamespace(avTransport=SimpleNamespace(AddURIToQueue=add),
                                  play_from_queue=lambda index: None)
    speaker = SonosSpeaker('192.168.0.2')
    speaker._device = SimpleNamespace(group=SimpleNamespace(coordinator=coordinator))

    getattr(speaker, method)('spotify:playlist:15opG0vRZvsJk0OXQXm1Jr', title)

    didl = ET.fromstring(sent[0]['EnqueuedURIMetaData'])
    assert (didl.findtext('.//{http://purl.org/dc/elements/1.1/}title') or '') == title


@pytest.mark.parametrize('method', ['play_spotify', 'enqueue_spotify'])
def test_share_link_uses_stream_start_timeout(method):
    """A playlist is resolved through the Sonos cloud: 5 s timed out in production."""
    from open_lexa.handlers.sonos.sonos import STREAM_START_TIMEOUT

    timeouts = []

    def add(arguments, **kwargs):
        timeouts.append(kwargs.get('timeout'))
        return {'FirstTrackNumberEnqueued': '1'}

    coordinator = SimpleNamespace(avTransport=SimpleNamespace(AddURIToQueue=add),
                                  play_from_queue=lambda index: None)
    speaker = SonosSpeaker('192.168.0.2')
    speaker._device = SimpleNamespace(group=SimpleNamespace(coordinator=coordinator))

    getattr(speaker, method)('spotify:playlist:15opG0vRZvsJk0OXQXm1Jr', 'Subfocus')

    assert timeouts == [STREAM_START_TIMEOUT]


def test_play_spotify_logs_queue_and_play_steps(caplog):
    import logging

    from open_lexa.handlers.sonos import sonos as sonos_module

    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')
    played = []
    coordinator = SimpleNamespace(
        avTransport=SimpleNamespace(AddURIToQueue=lambda a, **_: {'FirstTrackNumberEnqueued': '3'}),
        play_from_queue=played.append)
    speaker = SonosSpeaker('192.168.0.2')
    speaker._device = SimpleNamespace(group=SimpleNamespace(coordinator=coordinator))
    token = sonos_module.LOG_SESSION.set('abc')
    try:
        speaker.play_spotify('spotify:playlist:15opG0vRZvsJk0OXQXm1Jr', 'Subfocus')
    finally:
        sonos_module.LOG_SESSION.reset(token)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith('sonos_step')]
    assert played == [2]
    assert [line.rsplit(' duration_ms=', 1)[0] for line in lines] == [
        'sonos_step session=abc step=add_to_queue source=spotify kind=playlist status=ok',
        'sonos_step session=abc step=play_from_queue source=spotify kind=playlist status=ok']


def test_failed_queue_step_is_logged_as_error(caplog):
    import logging

    from open_lexa.handlers.sonos.sonos import SonosError

    caplog.set_level(logging.INFO, logger='open_lexa.handlers.sonos')

    def refuse(arguments, **_):
        raise RuntimeError('UPnP Error 800')

    coordinator = SimpleNamespace(avTransport=SimpleNamespace(AddURIToQueue=refuse),
                                  play_from_queue=lambda index: None)
    speaker = SonosSpeaker('192.168.0.2')
    speaker._device = SimpleNamespace(group=SimpleNamespace(coordinator=coordinator))
    with pytest.raises(SonosError):
        speaker.play_spotify('spotify:track:abc', 'Song')
    [line] = [r.getMessage() for r in caplog.records if 'step=add_to_queue' in r.getMessage()]
    assert 'kind=track status=error' in line
