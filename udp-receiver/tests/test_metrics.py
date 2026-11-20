import errno
import json
from types import SimpleNamespace as NS

import pytest
from prometheus_client import REGISTRY

from open_lexa import metrics
from open_lexa.handlers import Dispatcher
from open_lexa.metrics import USAGE_PATH, UsageLedger, endpoint_host, is_local, record_usage
from open_lexa.stt import OpenAITranscriber
from open_lexa.tool_agent import process


def tokens(**labels):
    return REGISTRY.get_sample_value('open_lexa_llm_tokens_total', labels) or 0


@pytest.fixture
def ledger(monkeypatch):
    fresh = UsageLedger()
    monkeypatch.setattr(metrics, 'LEDGER', fresh)
    return fresh


class MemoryStore:
    def __init__(self, files=None, fail=False):
        self.files, self.fail, self.writes = dict(files or {}), fail, 0

    def read(self, rel):
        if self.fail:
            raise OSError('share unavailable')
        if rel not in self.files:
            raise FileNotFoundError(errno.ENOENT, 'missing', rel)
        return self.files[rel]

    def write_atomic(self, rel, data):
        self.writes += 1
        self.files[rel] = data


def chat_llm(result):
    client = NS(chat=NS(completions=NS(create=lambda **kwargs: result)))
    return NS(model='gpt-test', client=client, stats={'calls': 0, 'failures': 0},
              settings={'url': 'https://api.openai.com/v1'})


def test_tool_agent_counts_chat_tokens(ledger):
    labels = dict(api='chat', model='gpt-test', endpoint='api.openai.com', location='cloud')
    before = tokens(type='input', **labels), tokens(type='output', **labels)
    result = NS(choices=[NS(message=NS(tool_calls=None, content='hm'))],
                usage=NS(prompt_tokens=120, completion_tokens=7))
    assert process('cześć', chat_llm(result), Dispatcher())['status'] == 'no_tool'
    assert tokens(type='input', **labels) - before[0] == 120
    assert tokens(type='output', **labels) - before[1] == 7
    assert ledger.totals()['day'] == {'input': 120, 'output': 7}


def test_truncated_response_is_still_counted(ledger):
    result = NS(choices=[NS(finish_reason='length', message=NS(tool_calls=None))],
                usage=NS(prompt_tokens=50, completion_tokens=64))
    assert process('cześć', chat_llm(result), Dispatcher())['status'] == 'failed'
    assert ledger.totals()['month'] == {'input': 50, 'output': 64}


def test_missing_usage_is_ignored(ledger):
    result = NS(choices=[NS(message=NS(tool_calls=None, content=None))], usage=None)
    assert process('cześć', chat_llm(result), Dispatcher())['status'] == 'no_tool'
    no_usage = NS(choices=[NS(message=NS(tool_calls=None, content=None))])
    assert process('cześć', chat_llm(no_usage), Dispatcher())['status'] == 'no_tool'
    assert ledger.totals()['day'] == {'input': 0, 'output': 0}


def test_transcription_tokens_and_duration_usage(ledger):
    responses = [NS(text=' a ', usage=NS(type='tokens', input_tokens=30, output_tokens=4)),
                 NS(text=' b ', usage=NS(type='duration', seconds=3))]
    client = NS(audio=NS(transcriptions=NS(create=lambda **kwargs: responses.pop(0))))
    stt = OpenAITranscriber('gpt-transcribe', client=client)
    assert stt.transcribe(b'\0' * 320, 'pl') == 'a'
    assert stt.transcribe(b'\0' * 320, 'pl') == 'b'
    assert ledger.totals()['day'] == {'input': 30, 'output': 4}


def test_local_endpoints_are_labelled_and_kept_out_of_the_ledger(ledger):
    record_usage('chat', 'gemma', 'hailo-llm.open-lexa.svc.cluster.local',
                 {'prompt_tokens': 5, 'completion_tokens': 1})
    assert tokens(api='chat', model='gemma', endpoint='hailo-llm.open-lexa.svc.cluster.local',
                  location='local', type='input') >= 5
    assert ledger.totals()['day'] == {'input': 0, 'output': 0}
    assert is_local('192.168.1.10') and is_local('open-lexa-whisper') and is_local('localhost')
    assert is_local('hailo-llm.tail1234.ts.net') and is_local('100.101.102.103')
    assert not is_local('api.openai.com') and not is_local('8.8.8.8')
    assert endpoint_host(None) == 'api.openai.com'
    assert endpoint_host('http://open-lexa-whisper:8080/v1') == 'open-lexa-whisper'


def test_ledger_day_and_month_boundaries_follow_timezone():
    now = [1795214400.0]  # 2026-11-20T22:40Z = 2026-11-20 23:40 in Warsaw
    ledger = UsageLedger('Europe/Warsaw', clock=lambda: now[0])
    ledger.add({'input': 10, 'output': 1})
    now[0] += 3600  # past local midnight, still 20 Nov in UTC
    ledger.add({'input': 5, 'output': 2})
    assert ledger.totals() == {'day': {'input': 5, 'output': 2},
                               'month': {'input': 15, 'output': 3}}
    now[0] += 11 * 86400  # December: the month starts again
    assert ledger.totals()['month'] == {'input': 0, 'output': 0}


def test_ledger_persists_and_merges_with_tokens_counted_before_load():
    clock = lambda: 1795132800.0
    saved = {'days': {'2026-11-01': {'input': 100, 'output': 10},
                      '2026-11-20': {'input': 1, 'output': 1}}}
    store = MemoryStore({USAGE_PATH: json.dumps(saved).encode()})
    ledger = UsageLedger(clock=clock)
    ledger.add({'input': 4, 'output': 2})  # counted while the share was still loading
    ledger._store = store
    ledger.flush()
    assert ledger.totals() == {'day': {'input': 5, 'output': 3},
                               'month': {'input': 105, 'output': 13}}
    reloaded = UsageLedger(clock=clock)
    reloaded._store = store
    reloaded.load()
    assert reloaded.totals() == ledger.totals()


def test_ledger_never_overwrites_history_it_could_not_read():
    store = MemoryStore(fail=True)
    ledger = UsageLedger()
    ledger._store = store
    ledger.add({'input': 1, 'output': 1})
    ledger.flush()
    assert store.writes == 0
    store.fail = False
    ledger.flush()
    assert store.writes == 1 and json.loads(store.files[USAGE_PATH])['days']


def test_metrics_exposition_includes_period_gauges(ledger):
    ledger.add({'input': 3, 'output': 2})
    body, content_type = metrics.exposition()
    assert content_type.startswith('text/plain')
    text = body.decode()
    assert 'open_lexa_llm_tokens_period{period="month",type="input"} 3.0' in text
    assert 'open_lexa_llm_tokens_total' in text or 'open_lexa_llm_tokens_created' in text


def test_stop_saves_on_the_ledger_thread():
    store = MemoryStore()
    ledger = UsageLedger()
    ledger.start(store, interval=3600)
    ledger.add({'input': 2, 'output': 1})
    ledger.stop()
    assert json.loads(store.files[USAGE_PATH])['days']


def test_decisions_and_extract_requests_are_counted(ledger):
    calls = []

    class LLM:
        model, decider = 'gpt-small', 'decisions'
        decision_model, decision_threshold = 'gpt-6-luna', 0.6
        settings = {'url': 'https://api.openai.com/v1'}
        stats = {'calls': 0, 'failures': 0}

        def decide(self, body):
            calls.append('decide')
            return {'answers': [{'type': 'choice', 'name': 'tool', 'choice': 'none',
                                 'confidence': 0.9}],
                    'usage': {'input_tokens': 40, 'output_tokens': 3}}

    from open_lexa.handlers.base import MCPServer, MCPTool, HandlerResult

    class Server(MCPServer):
        id = 'test'
        tools = (MCPTool('play', 'Włącz', {'type': 'object', 'properties': {}}),)

        def handle(self, request):
            return HandlerResult.handled('OK')

    dispatcher = Dispatcher([Server()])
    dispatcher.apply_config({'test': {'enabled': True}})
    labels = dict(api='decisions', model='gpt-6-luna', endpoint='api.openai.com', location='cloud')
    before = tokens(type='input', **labels)
    assert process('hm', LLM(), dispatcher)['status'] == 'no_tool'
    assert calls == ['decide']
    assert tokens(type='input', **labels) - before == 40
    assert ledger.totals()['day'] == {'input': 40, 'output': 3}
