import re
import urllib.error
import urllib.request
from types import SimpleNamespace as NS

import pytest

from open_lexa import announce as announce_module
from open_lexa.announce import (FAILED, NOT_UNDERSTOOD, ClipCache, confirmation_phrases,
                                error_phrase, phrases_from, start_clip_server)
from open_lexa.handlers import Dispatcher
from open_lexa.handlers.sonos import sonos as sonos_module
from open_lexa.handlers.sonos.handler import SonosHandler
from open_lexa.handlers.sonos.sonos import SonosSpeaker
from open_lexa.store import DirStore


def test_error_phrase_placeholder():
    assert error_phrase('Przepraszam.', 'boom') == 'Przepraszam.'
    assert error_phrase('Błąd: {error}', ' a\n b ') == 'Błąd: a b'
    assert error_phrase('Błąd: {error}', None) == 'Błąd:'
    long = error_phrase('{error}', 'słowo ' * 100)
    assert len(long) <= 161 and long.endswith('…')


def test_phrase_table_comes_from_the_tools():
    rows = confirmation_phrases([SonosHandler()])
    keys = [key for key, _, _ in rows]
    assert keys[-2:] == [NOT_UNDERSTOOD, FAILED]
    assert ('play_spotify', 'Spotify', 'Okej, uruchamiam Spotify.') in rows
    assert len(keys) == len(set(keys)) == 16
    phrases = phrases_from({'stop': '  Stop,   już.  ', 'resume': None},
                           {key: default for key, _, default in rows})
    assert phrases['stop'] == 'Stop, już.'
    assert phrases['resume'] == ''
    assert phrases['play_spotify'] == 'Okej, uruchamiam Spotify.'


# --- the Sonos handler speaks ------------------------------------------------------

class FakeSpeaker:
    def __init__(self, ip, timeout=5.0):
        self.ip, self.timeout, self.clips = ip, timeout, []

    def play_clip(self, url, title, *, after, max_seconds):
        self.clips.append((url, title, after))
        return True


def _sonos(tmp_path, tts=None, **announce):
    synthesised = []

    def record(text, model, voice):
        synthesised.append((text, model, voice))
        return b'ID3' + text.encode()
    clips = ClipCache(DirStore(tmp_path), tts or record)
    clips.prefetch = lambda *args, **kwargs: None
    handler = SonosHandler()
    handler.speaker_factory = FakeSpeaker
    handler.configure({'enabled': True, 'speaker_ip': '10.0.0.5',
                       'announce': {'enabled': True, 'base_url': 'http://10.0.0.2:8081/',
                                    **announce}}, clips=clips)
    return handler, clips, synthesised


def test_sonos_plays_cached_clip_with_restore_policy(tmp_path):
    handler, clips, synthesised = _sonos(tmp_path, phrases={'pause': ''})
    assert handler.say('play_spotify') is True
    assert handler.say('play_spotify') is True
    assert handler.say(NOT_UNDERSTOOD) is True
    assert handler.say('pause') is False  # explicitly emptied phrase
    assert handler.say('unknown_tool') is False
    name = ClipCache.name('Okej, uruchamiam Spotify.', 'gpt-4o-mini-tts', 'nova')
    speaker = handler.speaker
    assert speaker.clips[0] == (f'http://10.0.0.2:8081/clips/{name}',
                                'Okej, uruchamiam Spotify.', 'none')
    assert speaker.clips[2][1:] == ('Sorry, nie zrozumiałam.', 'full')
    assert [text for text, _, _ in synthesised] == ['Okej, uruchamiam Spotify.',
                                                    'Sorry, nie zrozumiałam.']
    # Persisted on the archive: a fresh cache (after a restart) skips TTS.
    assert (tmp_path / '_clips' / name).read_bytes().startswith(b'ID3')
    fresh = ClipCache(DirStore(tmp_path), tts=None)
    assert fresh.get('Okej, uruchamiam Spotify.', 'gpt-4o-mini-tts', 'nova') == name
    assert clips.data(name) == fresh.data(name)


def test_sonos_speaks_error_details_without_persisting(tmp_path, monkeypatch):
    handler, clips, _ = _sonos(tmp_path, phrases={'failed': 'Błąd: {error}'})
    monkeypatch.setattr(announce_module, 'MAX_EPHEMERAL_CLIPS', 2)
    for number in range(3):
        assert handler.say(FAILED, error=f'błąd {number}') is True
    assert handler.speaker.clips[-1][1:] == ('Błąd: błąd 2', 'full')
    names = [ClipCache.name(f'Błąd: błąd {n}', 'gpt-4o-mini-tts', 'nova') for n in range(3)]
    assert clips.data(names[0]) is None and clips.data(names[2]) is not None
    assert not any((tmp_path / '_clips' / name).exists() for name in names)


@pytest.mark.parametrize('sonos, clips', [
    ({}, ClipCache()),
    ({'enabled': False, 'speaker_ip': '10.0.0.5',
      'announce': {'enabled': True, 'base_url': 'http://x:8081'}}, ClipCache()),
    ({'enabled': True, 'speaker_ip': '10.0.0.5', 'announce': {'enabled': False}}, ClipCache()),
    ({'enabled': True, 'speaker_ip': '10.0.0.5',
      'announce': {'enabled': True, 'base_url': ''}}, ClipCache()),
    ({'enabled': True, 'speaker_ip': '10.0.0.5',  # no archive or clip port: no clips
      'announce': {'enabled': True, 'base_url': 'http://x:8081'}}, None),
])
def test_confirmations_disabled(sonos, clips):
    handler = SonosHandler()
    handler.speaker_factory = FakeSpeaker
    handler.configure(sonos, clips=clips)
    assert handler.confirmations.enabled is False
    assert handler.say('play_spotify') is False


def test_tts_failure_is_swallowed_and_backs_off(tmp_path, monkeypatch):
    attempts = []

    def tts(text, model, voice):
        attempts.append(text)
        raise RuntimeError('quota')
    handler, _, _ = _sonos(tmp_path, tts=tts)
    assert handler.say('stop') is False
    assert handler.say('stop') is False  # within the backoff: no second TTS request
    assert handler.speaker.clips == []
    assert attempts == ['Zatrzymuję.']
    clock = announce_module.time.monotonic() + announce_module.FAILURE_BACKOFF + 1
    monkeypatch.setattr(announce_module.time, 'monotonic', lambda: clock)
    assert handler.say('stop') is False
    assert attempts == ['Zatrzymuję.', 'Zatrzymuję.']


def test_reconfiguring_keeps_the_same_speaker(tmp_path):
    """Parked radio lives on the speaker: a phrase edit must not forget it."""
    handler, clips, _ = _sonos(tmp_path)
    speaker = handler.speaker
    handler.configure({'enabled': True, 'speaker_ip': '10.0.0.5',
                       'announce': {'enabled': True, 'base_url': 'http://h:8081',
                                    'phrases': {'stop': 'Stop.'}}}, clips=clips)
    assert handler.speaker is speaker
    handler.configure({'enabled': True, 'speaker_ip': '10.0.0.6'}, clips=clips)
    assert handler.speaker is not speaker


def test_dispatcher_says_through_the_enabled_speaker_only(tmp_path):
    handler, clips, _ = _sonos(tmp_path)
    dispatcher = Dispatcher([handler], clips=clips)
    assert dispatcher.say(NOT_UNDERSTOOD) is False  # nothing enabled yet
    dispatcher.apply_config({'sonos': {'enabled': True, 'speaker_ip': '10.0.0.5',
                                       'announce': {'enabled': True,
                                                    'base_url': 'http://h:8081'}}})
    assert dispatcher.say(NOT_UNDERSTOOD) is True

    def broken(*args, **kwargs):
        raise RuntimeError('speaker gone')
    handler.say = broken
    assert dispatcher.say(FAILED, error='x') is False  # never raises


# --- clip HTTP server --------------------------------------------------------------

def test_clip_server_serves_cached_clips_only():
    clips = ClipCache()
    name = ClipCache.name('a', 'm', 'v')
    clips.memory[name] = b'0123456789'
    server = start_clip_server(clips, 0, host='127.0.0.1')
    base = f'http://127.0.0.1:{server.server_address[1]}'
    try:
        with urllib.request.urlopen(f'{base}/clips/{name}') as response:
            assert response.headers['Content-Type'] == 'audio/mpeg'
            assert response.read() == b'0123456789'
        request = urllib.request.Request(f'{base}/clips/{name}', headers={'Range': 'bytes=2-4'})
        with urllib.request.urlopen(request) as response:
            assert response.status == 206
            assert response.headers['Content-Range'] == 'bytes 2-4/10'
            assert response.read() == b'234'
        request = urllib.request.Request(f'{base}/clips/{name}', method='HEAD')
        with urllib.request.urlopen(request) as response:
            assert response.headers['Content-Length'] == '10'
        for path in (f'/clips/{"0" * 24}.mp3', '/clips/../etc/passwd', '/healthz'):
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(base + path)
            assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


# --- Sonos playback ----------------------------------------------------------------

class Coordinator:
    def __init__(self, states, uri='', meta='', track=None):
        self.states = list(states)
        self.calls = []
        self.uri, self.meta, self.track = uri, meta, track or {}
        self.timeouts = []
        self.avTransport = NS(SetAVTransportURI=self.set_uri, GetMediaInfo=lambda args: {
            'CurrentURI': self.uri, 'CurrentURIMetaData': self.meta})

    def get_current_track_info(self):
        return dict(self.track)

    def play_from_queue(self, index, start=True):
        self.uri = 'x-rincon-queue:RINCON_1#0'
        self.calls.append(('play_from_queue', index, start))

    def seek(self, position):
        self.calls.append(('seek', position))

    def get_current_transport_info(self):
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return {'current_transport_state': state}

    def set_uri(self, args, timeout=None):
        args = dict(args)
        title = re.search(r'<dc:title>(.*?)</dc:title>', args['CurrentURIMetaData']).group(1)
        self.calls.append(('play_uri', args['CurrentURI'], title))
        self.uri = args['CurrentURI']
        self.timeouts = [timeout]

    def play(self, timeout=None):
        if timeout is None:  # resume; _play_uri passes the stream-start timeout
            self.calls.append(('play',))
        self.timeouts.append(timeout)

    def pause(self):
        self.calls.append(('pause',))

    def stop(self):
        self.calls.append(('stop',))


def _speaker(monkeypatch, coordinator, *, transport='PLAYING', uri='x-rincon-queue:RINCON#0',
             cloud=False):
    snapshots = []

    class Snapshot:
        def __init__(self, device):
            self.device = device
            self.transport_state = None
            self.media_uri = None
            self.is_playing_cloud_queue = False
            snapshots.append(self)

        def snapshot(self):
            self.transport_state = transport
            self.media_uri = uri
            self.is_playing_cloud_queue = cloud

        def restore(self):
            coordinator.calls.append(('restore', self.transport_state))

    import soco.snapshot
    monkeypatch.setattr(soco.snapshot, 'Snapshot', Snapshot)
    monkeypatch.setattr(sonos_module, 'CLIP_POLL_SECONDS', 0)
    monkeypatch.setattr(SonosSpeaker, 'coordinator', property(lambda self: coordinator))
    return SonosSpeaker('10.0.0.5'), snapshots


@pytest.mark.parametrize('after, restored', [
    ('full', [('restore', 'PLAYING')]),
    ('paused', [('restore', 'PAUSED_PLAYBACK')]),
    ('none', []),
])
def test_play_clip_waits_then_applies_restore_policy(monkeypatch, after, restored):
    coordinator = Coordinator(['TRANSITIONING', 'PLAYING', 'PLAYING', 'STOPPED'])
    speaker, snapshots = _speaker(monkeypatch, coordinator)
    assert speaker.play_clip('http://h/clips/a.mp3', 'Hej', after=after) is True
    assert coordinator.calls[0] == ('play_uri', 'http://h/clips/a.mp3', 'Hej')
    assert coordinator.timeouts == [20.0, 20.0]  # both requests, not soco's 5 s default
    assert coordinator.calls[1:] == restored
    assert coordinator.states == ['STOPPED']  # polled until the clip ended
    assert len(snapshots) == (0 if after == 'none' else 1)


def test_play_clip_skips_sources_it_cannot_restore(monkeypatch):
    for kwargs in ({'uri': 'x-sonos-vli:RINCON_1:2,spotify:abc'}, {'cloud': True}):
        coordinator = Coordinator(['PLAYING'])
        speaker, _ = _speaker(monkeypatch, coordinator, **kwargs)
        assert speaker.play_clip('http://h/c.mp3', 'x', after='full') is False
        assert coordinator.calls == []
    # Paused Spotify Connect: nothing to lose, the clip plays.
    coordinator = Coordinator(['PLAYING', 'STOPPED'])
    speaker, _ = _speaker(monkeypatch, coordinator, transport='PAUSED_PLAYBACK',
                          uri='x-sonos-vli:RINCON_1:2,spotify:abc')
    assert speaker.play_clip('http://h/c.mp3', 'x', after='full') is True
    # Replacing playback does not need a restore, so even Connect is interrupted.
    coordinator = Coordinator(['PLAYING', 'STOPPED'])
    speaker, snapshots = _speaker(monkeypatch, coordinator, uri='x-sonos-vli:x')
    assert speaker.play_clip('http://h/c.mp3', 'x', after='none') is True
    assert snapshots == []


def test_play_clip_restores_music_when_the_clip_fails(monkeypatch):
    coordinator = Coordinator(['PLAYING'])
    speaker, _ = _speaker(monkeypatch, coordinator)

    def fail(args, timeout=None):
        coordinator.calls.append(('play_uri', dict(args)['CurrentURI']))
        raise RuntimeError('UPnP Error 714: illegal MIME type')
    coordinator.avTransport.SetAVTransportURI = fail
    with pytest.raises(sonos_module.SonosError):
        speaker.play_clip('http://h/c.mp3', 'x', after='full')
    assert coordinator.calls == [('play_uri', 'http://h/c.mp3'), ('restore', 'PLAYING')]


def test_play_clip_gives_up_after_max_seconds(monkeypatch):
    coordinator = Coordinator(['PLAYING'])
    speaker, _ = _speaker(monkeypatch, coordinator)
    assert speaker.play_clip('http://h/c.mp3', 'x', after='full', max_seconds=0.05) is True
    assert coordinator.calls[-1] == ('restore', 'PLAYING')


CLIP = 'http://h:8081/clips/' + 'a' * 24 + '.mp3'
CLIP2 = 'http://h:8081/clips/' + 'b' * 24 + '.mp3'
RADIO = 'x-sonosapi-stream:s1217?sid=254&flags=8224&sn=0'
RADIO_META = '<DIDL-Lite><dc:title>RMF FM</dc:title></DIDL-Lite>'


def test_stop_clip_is_parked_and_resume_restarts_the_radio(monkeypatch):
    coordinator = Coordinator(['STOPPED', 'PLAYING', 'STOPPED', 'PLAYING', 'STOPPED'],
                              uri=RADIO, meta=RADIO_META)
    speaker, snapshots = _speaker(monkeypatch, coordinator)
    assert speaker.play_clip(CLIP, 'Zatrzymuję.', after='park') is True
    assert snapshots == []  # no full snapshot and no slow restore of the stream
    assert coordinator.calls == [('play_uri', CLIP, 'Zatrzymuję.')]
    # A second stop keeps the radio remembered, not the first clip.
    assert speaker.play_clip(CLIP2, 'Zatrzymuję.', after='park') is True
    assert speaker.play() is True
    assert coordinator.calls[-1] == ('play_uri', RADIO, 'RMF FM')
    assert coordinator.timeouts == [20.0, 20.0]
    assert speaker._parked is None


def test_pause_clip_puts_the_queue_back_without_a_snapshot(monkeypatch):
    coordinator = Coordinator(['PLAYING', 'STOPPED'], uri='x-rincon-queue:RINCON_1#0',
                              track={'playlist_position': '3', 'position': '0:01:02'})
    speaker, snapshots = _speaker(monkeypatch, coordinator)
    assert speaker.play_clip(CLIP, 'Pauza.', after='park') is True
    assert snapshots == [] and speaker._parked is None
    # Right after the clip, not on resume: the app button and next/previous work.
    assert coordinator.calls == [('play_uri', CLIP, 'Pauza.'), ('play_from_queue', 2, False),
                                 ('seek', '0:01:02')]
    assert coordinator.uri == 'x-rincon-queue:RINCON_1#0'  # not left on the clip
    coordinator.next = lambda: coordinator.calls.append(('next',))
    speaker.next()
    assert coordinator.calls[-1] == ('next',)
    assert speaker.play() is True
    assert coordinator.calls[-1] == ('play',)


def test_resume_without_a_remembered_source_does_not_replay_the_clip(monkeypatch):
    coordinator = Coordinator(['STOPPED'], uri=CLIP)  # e.g. after a receiver restart
    speaker, _ = _speaker(monkeypatch, coordinator)
    assert speaker.play() is False
    assert coordinator.calls == []
    # Something else played since the stop: resume it as before.
    speaker._parked = {'uri': RADIO, 'meta': RADIO_META}
    coordinator.uri = 'x-rincon-queue:RINCON_1#0'
    assert speaker.play() is True
    assert coordinator.calls == [('play',)] and speaker._parked is None


@pytest.mark.parametrize('uri', ['x-sonos-vli:RINCON_1:2,spotify:abc',
                                 'x-sonos-htastream:RINCON_1:spdif',
                                 'x-rincon-queue:RINCON_1#7'])
def test_parked_clip_is_skipped_for_sources_it_would_end(monkeypatch, uri):
    coordinator = Coordinator(['PAUSED_PLAYBACK'], uri=uri)  # stopped already, still lost
    speaker, _ = _speaker(monkeypatch, coordinator)
    assert speaker.play_clip(CLIP, 'Pauza.', after='park') is False
    assert coordinator.calls == [] and speaker._parked is None


def test_pause_and_stop_ignore_an_already_stopped_speaker(monkeypatch):
    coordinator = Coordinator(['STOPPED'])
    speaker, _ = _speaker(monkeypatch, coordinator)
    speaker.pause()
    speaker.stop()
    assert coordinator.calls == []
    coordinator = Coordinator(['PLAYING'])
    speaker, _ = _speaker(monkeypatch, coordinator)
    speaker.pause()
    speaker.stop()
    assert coordinator.calls == [('pause',), ('stop',)]


def test_tts_from_env_requires_a_key():
    assert announce_module.OpenAITTS.from_env({}) is None
    created = []
    speech = NS(create=lambda **kwargs: created.append(kwargs) or NS(content=b'mp3'))
    tts = announce_module.OpenAITTS('k', client=NS(audio=NS(speech=speech)))
    assert tts('Hej', 'gpt-4o-mini-tts', 'nova') == b'mp3'
    assert created[0]['response_format'] == 'mp3' and 'instructions' in created[0]
    tts('Hej', 'tts-1', 'nova')
    assert 'instructions' not in created[1]


def test_radio_favorite_with_container_meta_is_not_queued():
    radio = {'uri': 'x-sonosapi-radio:artist?sid=303', 'meta': 'object.container.radio'}
    assert SonosSpeaker.is_container(radio) is False
    assert SonosSpeaker.is_container({'uri': 'x-rincon-cpcontainer:1006286c', 'meta': ''})
    assert SonosSpeaker.is_container(
        {'uri': 'file:///jffs/settings/savedqueues.rsq#3', 'meta': 'object.container.playlistContainer'})
