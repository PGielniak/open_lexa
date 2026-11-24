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
