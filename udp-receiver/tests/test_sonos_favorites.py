"""Default playlist ("włącz muzykę" / "włącz Spotify") through a fake SoCo speaker."""
from types import SimpleNamespace

import pytest
from soco.exceptions import SoCoUPnPException

from open_lexa.handlers.base import CommandRequest
from open_lexa.handlers.sonos.handler import SonosHandler
from open_lexa.handlers.sonos.sonos import SonosSpeaker

PLAYLIST_META = ('<DIDL-Lite xmlns="urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/">'
                 '<item id="1006206cspotify%3aplaylist%3a37i9" restricted="true">'
                 '<dc:title>Chill</dc:title>'
                 '<upnp:class>object.container.playlistContainer</upnp:class></item></DIDL-Lite>')
TRACK_META = ('<DIDL-Lite><item><upnp:class>object.item.audioItem.musicTrack</upnp:class>'
              '</item></DIDL-Lite>')


class FakeDevice:
    """Behaves like a Sonos coordinator: SetAVTransportURI refuses playlists (UPnP 714)."""

    def __init__(self, favorites, playlists):
        self.favorites = favorites
        self.playlists = set(playlists)  # URIs the speaker knows are containers
        self.calls = []
        self.player_name = 'Salon'
        self.group = SimpleNamespace(coordinator=self)
        self.avTransport = SimpleNamespace(AddURIToQueue=self._add_uri_to_queue,
                                           SetAVTransportURI=self._set_av_transport_uri)

    def get_sonos_favorites(self):
        return {'favorites': self.favorites}

    def _set_av_transport_uri(self, args, timeout=None):
        # SonosSpeaker._play_uri sends SetAVTransportURI then play(); route it
        # through play_uri so tests can override one hook for both paths.
        args = dict(args)
        self.play_uri(args['CurrentURI'], meta=args['CurrentURIMetaData'])

    def play(self, timeout=None):
        pass

    def play_uri(self, uri='', meta='', **kwargs):
        self.calls.append(('play_uri', uri))
        if uri in self.playlists:
            raise SoCoUPnPException(
                'UPnP Error 714 received: Illegal MIME-Type from 192.168.88.101', '714', '')

    def clear_queue(self):
        self.calls.append(('clear_queue',))

    def _add_uri_to_queue(self, args):
        args = dict(args)
        self.calls.append(('enqueue', args['EnqueuedURI'], args['EnqueuedURIMetaData']))

    def play_from_queue(self, index):
        self.calls.append(('play_from_queue', index))


def _handler(monkeypatch, favorites, playlists=()):
    device = FakeDevice(favorites, playlists)
    monkeypatch.setattr(SonosSpeaker, '_soco', lambda self: device)
    handler = SonosHandler()
    handler.configure({'enabled': True, 'speaker_ip': '192.168.88.101',
                       'default_favorite': 'Chill'})
    return handler, device


# Detected by prefix/metadata, and a playlist favorite the heuristics miss
# (URI scheme not in CONTAINER_URI_PREFIXES, no container class in resMD):
# the second one reproduced the production 714 for play_spotify/play_music.
@pytest.mark.parametrize('uri, meta', [
    ('x-rincon-cpcontainer:1006206cspotify%3aplaylist%3a37i9?sid=12&flags=8300&sn=3',
     PLAYLIST_META),
    ('x-sonos-spotify:spotify%3aplaylist%3a37i9?sid=12&flags=8300&sn=3', ''),
])
@pytest.mark.parametrize('request_', [
    CommandRequest('play_spotify', {}, text='Włącz Spotify.'),
    CommandRequest('play_music', {}, text='Włącz muzykę.'),
], ids=['play_spotify', 'play_music'])
def test_default_playlist_without_query_is_queued(monkeypatch, uri, meta, request_):
    favorites = [{'title': 'Radio Zet', 'uri': 'x-sonosapi-stream:s15990?sid=254', 'meta': ''},
                 {'title': 'Chill', 'uri': uri, 'meta': meta}]
    handler, device = _handler(monkeypatch, favorites, playlists=[uri])

    result = handler.handle(request_)

    assert result.status == 'handled', result.error
    assert result.detail['favorite'] == 'Chill'
    queued = [call for call in device.calls if call[0] != 'play_uri']
    assert queued == [('clear_queue',), ('enqueue', uri, meta), ('play_from_queue', 0)]


def test_single_track_favorite_still_plays_directly(monkeypatch):
    uri = 'x-sonos-spotify:spotify%3atrack%3aabc?sid=12&flags=8224&sn=3'
    handler, device = _handler(monkeypatch, [{'title': 'Chill', 'uri': uri, 'meta': TRACK_META}])

    assert handler.handle(CommandRequest('play_music')).status == 'handled'
    assert device.calls == [('play_uri', uri)]


def test_other_upnp_errors_are_not_retried_on_the_queue(monkeypatch):
    uri = 'x-sonos-spotify:spotify%3atrack%3aabc?sid=12&flags=8224&sn=3'
    handler, device = _handler(monkeypatch, [{'title': 'Chill', 'uri': uri, 'meta': TRACK_META}])

    def refuse(uri='', meta='', **kwargs):
        device.calls.append(('play_uri', uri))
        raise SoCoUPnPException('UPnP Error 800 received', '800', '')
    device.play_uri = refuse

    result = handler.handle(CommandRequest('play_spotify', {}))
    assert result.status == 'failed' and 'playing the favorite failed' in result.error
    assert device.calls == [('play_uri', uri)]
