"""Confirmation clips around tool calls, end to end through the tool agent.

Real Dispatcher and SonosHandler; only the speaker, TuneIn, TTS and the LLM are
fakes. The speaker records clips and playback calls in one ordered list, so
each test pins *when* a confirmation plays relative to the action it confirms.
Only :func:`_world` knows how the pieces are wired together.
"""
import logging
import re
import threading
import time
from types import SimpleNamespace as NS

import pytest

from open_lexa.announce import ClipCache
from open_lexa.handlers import Dispatcher
from open_lexa.handlers.base import HandlerResult, MCPServer, MCPTool
from open_lexa.handlers.sonos.handler import SonosHandler
from open_lexa.handlers.sonos.sonos import SonosError
from open_lexa.handlers.sonos.tunein import TuneInError
from open_lexa.tool_agent import process

CLIP_SECONDS = 0.3
RADIO = 'Okej, włączam radio.'
FAILED = 'Przepraszam, coś poszło nie tak, spróbuj ponownie.'


class Speaker:
    """Records clips and playback; a clip takes CLIP_SECONDS like a real one."""

    def __init__(self):
        self.events = []
        self.lock = threading.Lock()
        self.fail = set()

    def _log(self, *event):
        with self.lock:
            self.events.append(event)

    def _act(self, name, *args):
        if name in self.fail:
            raise SonosError(f'{name} failed')
        self._log(name, *args)

    def play_clip(self, url, title, *, after='full', max_seconds=10.0):
        if 'clip' in self.fail:
            raise SonosError('speaker gone')
        self._log('clip', title, after)
        time.sleep(CLIP_SECONDS)
        self._log('clip_end', title)
        return True

    def stop(self):
        self._act('stop')

    def pause(self):
        self._act('pause')

    def play(self):
        self._act('play')
        return True

    def next(self):
        self._act('next')

    def previous(self):
        self._act('previous')

    def get_volume(self):
        return 30

    def set_volume(self, volume):
        self._act('set_volume', volume)
        return volume

    def find_favorite(self, name, radio_only_fuzzy=False):
        return None

    def play_tunein(self, station_id, title):
        self._act('play_tunein', title)

    def play_favorite(self, name=None):
        self._act('play_favorite', name)
        return name

    def radio_favorites(self):
        return []

    def current_channel(self):
        return ''


class TuneIn:
    def __init__(self, timeout=None):
        pass

    def find_station(self, name):
        if name == 'Nieznane':
            raise TuneInError('no station')
        return {'id': 's1', 'title': name}


class Lights(MCPServer):
    """Stands in for a remote MCP server: no speaker of its own."""

    id = 'lights'
    tools = (MCPTool('lights_on', 'Włącz światło'),)

    def __init__(self, speaker, result=None):
        super().__init__()
        self.speaker = speaker
        self.result = result or HandlerResult.handled('OK')

    def handle(self, request):
        self.speaker._log('lights_on')
        return self.result


def _llm(tool=None, arguments='{}'):
    calls = [NS(function=NS(name=tool, arguments=arguments))] if tool else []
    message = NS(tool_calls=calls, content=None)
    client = NS(chat=NS(completions=NS(create=lambda **kwargs: NS(
        choices=[NS(message=message, finish_reason='stop')]))))
    return NS(model='test', client=client, stats={'calls': 0, 'failures': 0})


def _world(*, announce=True, lights=None, phrases=None):
    """Wire speaker, handler, clips and dispatcher; returns (speaker, run)."""
    speaker = Speaker()
    handler = SonosHandler()
    handler.speaker_factory = lambda ip, timeout=5: speaker
    handler.tunein_factory = TuneIn
    servers = [handler, Lights(speaker, lights)]
    config = {'enabled': True, 'speaker_ip': '10.0.0.5', 'default_favorite': 'Moja',
              'announce': {'enabled': announce, 'base_url': 'http://10.0.0.2:8081',
                           'phrases': {'lights_on': 'Włączam światło.', **(phrases or {})}}}
    clips = ClipCache(None, lambda text, model, voice: b'ID3' + text.encode())
    clips.prefetch = lambda *args, **kwargs: None
    dispatcher = Dispatcher(servers, clips=clips)
    dispatcher.apply_config({'sonos': config, 'lights': {'enabled': True}})

    def run(llm, text='polecenie'):
        return process(text, llm, dispatcher, session='s1',
                       receive_started=time.monotonic())
    run.dispatcher = dispatcher
    return speaker, run


def _durations(caplog, line):
    return [int(m.group(1)) for r in caplog.records
            if (m := re.search(rf'^{line} .*duration_ms=(\d+)', r.getMessage()))]


def _orders(caplog):
    return [m.group(1) for r in caplog.records
            if (m := re.search(r'^announce_wait .*order=(\w+)', r.getMessage()))]


# --- before / overlap / after ---------------------------------------------------------

def test_new_playback_waits_for_the_clip_it_overlaps(caplog):
    caplog.set_level(logging.INFO)
    speaker, run = _world()
    assert run(_llm('play_radio', '{"station": "RMF FM"}'))['status'] == 'handled'
    assert speaker.events == [('clip', RADIO, 'none'), ('clip_end', RADIO),
                              ('play_tunein', 'RMF FM')]
    assert _orders(caplog) == ['overlap']


@pytest.mark.parametrize('tool, arguments, action, phrase, after', [
    ('stop', '{}', ('stop',), 'Zatrzymuję.', 'park'),
    ('pause', '{}', ('pause',), 'Pauza.', 'park'),
    ('volume_set', '{"level": 20}', ('set_volume', 20), 'Ustawiam głośność.', 'full'),
    ('next_track', '{}', ('next',), 'Następny utwór.', 'full'),
])
def test_action_first_then_its_confirmation(caplog, tool, arguments, action, phrase, after):
    caplog.set_level(logging.INFO)
    speaker, run = _world()
    assert run(_llm(tool, arguments))['status'] == 'handled'
    assert speaker.events == [action, ('clip', phrase, after), ('clip_end', phrase)]
    assert _orders(caplog) == ['after']
    # The clip after the action is not part of the tool's or the request's time.
    assert _durations(caplog, 'mcp_result')[0] < CLIP_SECONDS * 1000 * 0.8
    assert _durations(caplog, 'request_tool_total')[0] < CLIP_SECONDS * 1000 * 0.8


def test_clip_then_resume(caplog):
    caplog.set_level(logging.INFO)
    speaker, run = _world()
    assert run(_llm('resume'))['status'] == 'handled'
    assert speaker.events == [('clip', 'Wznawiam.', 'full'), ('clip_end', 'Wznawiam.'),
                              ('play',)]
    assert _orders(caplog) == ['before']
    # The clip before the tool counts for the request, not for the tool itself.
    assert _durations(caplog, 'mcp_result')[0] < CLIP_SECONDS * 1000 * 0.8
    assert _durations(caplog, 'request_tool_total')[0] >= CLIP_SECONDS * 1000


def test_remote_tool_gets_its_phrase_before_the_call(caplog):
    caplog.set_level(logging.INFO)
    speaker, run = _world()
    assert run(_llm('lights_on'))['status'] == 'handled'
    assert speaker.events == [('clip', 'Włączam światło.', 'full'),
                              ('clip_end', 'Włączam światło.'), ('lights_on',)]
    assert _orders(caplog) == ['before']


# --- failures: exactly one clip says so ------------------------------------------------

def test_failed_action_says_only_failed():
    speaker, run = _world()
    speaker.fail.add('stop')
    assert run(_llm('stop'))['status'] == 'failed'
    assert speaker.events == [('clip', FAILED, 'full'), ('clip_end', FAILED)]


def test_failed_lookup_after_overlapping_clip_says_failed_after_it():
    speaker, run = _world()
    assert run(_llm('play_radio', '{"station": "Nieznane"}'))['status'] == 'failed'
    assert speaker.events == [('clip', RADIO, 'none'), ('clip_end', RADIO),
                              ('clip', FAILED, 'full'), ('clip_end', FAILED)]


def test_failed_remote_tool_says_its_phrase_then_failed():
    speaker, run = _world(lights=HandlerResult.failed('offline'))
    assert run(_llm('lights_on'))['status'] == 'failed'
    assert speaker.events == [('clip', 'Włączam światło.', 'full'),
                              ('clip_end', 'Włączam światło.'), ('lights_on',),
                              ('clip', FAILED, 'full'), ('clip_end', FAILED)]


def test_no_tool_says_not_understood():
    speaker, run = _world()
    assert run(_llm())['status'] == 'no_tool'
    phrase = 'Sorry, nie zrozumiałam.'
    assert speaker.events == [('clip', phrase, 'full'), ('clip_end', phrase)]


def test_invalid_arguments_say_failed_and_run_nothing():
    speaker, run = _world()
    assert run(_llm('volume_set', '{"level": "loud"}'))['status'] == 'failed'
    assert speaker.events == [('clip', FAILED, 'full'), ('clip_end', FAILED)]


def test_error_details_fill_the_failed_phrase():
    speaker, run = _world(phrases={'failed': 'Błąd: {error}'})
    speaker.fail.add('stop')
    run(_llm('stop'))
    assert speaker.events == [('clip', 'Błąd: stop failed', 'full'),
                              ('clip_end', 'Błąd: stop failed')]


# --- switched off -----------------------------------------------------------------------

def test_disabled_confirmations_still_run_tools(caplog):
    caplog.set_level(logging.INFO)
    speaker, run = _world(announce=False)
    assert run(_llm('play_radio', '{"station": "RMF FM"}'))['status'] == 'handled'
    assert run(_llm('stop'))['status'] == 'handled'
    assert speaker.events == [('play_tunein', 'RMF FM'), ('stop',)]


def test_empty_phrase_silences_one_tool():
    speaker, run = _world(phrases={'stop': ''})
    run(_llm('stop'))
    assert speaker.events == [('stop',)]


def test_skipped_remote_tool_says_failed_with_its_reason():
    speaker, run = _world(lights=HandlerResult.skipped('no lamp configured'),
                          phrases={'lights_on': '', 'failed': 'Błąd: {error}'})
    assert run(_llm('lights_on'))['status'] == 'skipped'
    assert speaker.events == [('lights_on',), ('clip', 'Błąd: no lamp configured', 'full'),
                              ('clip_end', 'Błąd: no lamp configured')]


def test_empty_transcript_is_silent():
    speaker, run = _world()
    assert run(_llm('stop'), text='  ')['status'] == 'empty'
    assert speaker.events == []


def test_unconfigured_llm_says_failed():
    speaker, run = _world()
    assert run(None)['status'] == 'unavailable'
    assert speaker.events == [('clip', FAILED, 'full'), ('clip_end', FAILED)]


@pytest.mark.parametrize('tool, arguments, action', [
    ('play_radio', '{"station": "RMF FM"}', ('play_tunein', 'RMF FM')),
    ('stop', '{}', ('stop',)),
    ('resume', '{}', ('play',)),
])
def test_a_broken_speaker_does_not_block_the_tool(tool, arguments, action):
    speaker, run = _world()
    speaker.fail.add('clip')
    assert run(_llm(tool, arguments))['status'] == 'handled'
    assert speaker.events == [action]


def test_stt_failure_in_the_worker_says_failed():
    from test_commands_archive import run_worker
    from test_server import FakeTranscriber

    speaker, run = _world(phrases={'failed': 'Błąd: {error}'})
    state = run_worker(FakeTranscriber([RuntimeError('whisper down')]),
                       dispatcher=run.dispatcher)
    assert state.failures == 1
    assert [e[1] for e in speaker.events if e[0] == 'clip'] == ['Błąd: whisper down']
