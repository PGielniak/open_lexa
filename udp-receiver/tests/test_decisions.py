import json
import logging
import time
from types import SimpleNamespace as NS

import pytest

from open_lexa.handlers import Dispatcher
from open_lexa.handlers.base import HandlerResult
from open_lexa.handlers.sonos.handler import SonosHandler
from open_lexa.llm import LLMConfigError, ToolLLM, validate_settings
from open_lexa.numbers import find_integers
from open_lexa.tool_agent import build_plan, process


class FakeSonos(SonosHandler):
    """Records tool calls instead of talking to a speaker."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def handle(self, request):
        self.calls.append((request.tool, dict(request.arguments)))
        return HandlerResult.handled('OK')


def dispatcher():
    server = FakeSonos()
    result = Dispatcher([server])
    result.apply_config({'sonos': {'enabled': True, 'speaker_ip': '10.0.0.2',
                                   'radio_stations': 'RMF FM, Radio 357'}})
    return result, server


class FakeLLM:
    """ToolLLM stand-in: scripted Decisions answers and Chat Completions calls."""

    def __init__(self, tool=None, confidence=0.95, args=None, chat=None, decider='decisions',
                 decide_error=None):
        self.model, self.decider = 'gpt-small', decider
        self.decision_model, self.decision_threshold = 'gpt-6-luna', 0.6
        self.stats = {'calls': 0, 'failures': 0}
        self.tool, self.confidence, self.args = tool, confidence, args or {}
        self.decide_error = decide_error
        self.bodies, self.chats = [], []
        self.chat = chat  # (name, arguments dict) returned by every chat request
        self.client = NS(chat=NS(completions=NS(create=self._chat)))

    def decide(self, body):
        self.bodies.append(body)
        if self.decide_error:
            raise self.decide_error
        by_instruction = {}
        answers = [{'type': 'choice', 'name': 'tool', 'choice': self.tool or 'none',
                    'confidence': self.confidence}]
        for question in body['questions'][1:]:
            for (tool, arg), value in self.args.items():
                if f'„{tool}”' in question['instructions'] and f'„{arg}”' in question['instructions']:
                    by_instruction[question['name']] = (question, value)
        for name, (question, value) in by_instruction.items():
            if question['type'] == 'predicate':
                answers.append({'type': 'predicate', 'name': name, 'probability': value})
            else:
                answers.append({'type': 'choice', 'name': name, 'choice': value,
                                'confidence': 0.9})
        return {'answers': answers}

    def _chat(self, **params):
        self.chats.append(params)
        if self.chat is None:
            return NS(choices=[NS(message=NS(tool_calls=[], content=''))])
        name, arguments = self.chat
        call = NS(function=NS(name=name, arguments=json.dumps(arguments)))
        return NS(choices=[NS(message=NS(tool_calls=[call], content=None))])


def test_polish_numbers():
    assert find_integers('ustaw głośność na dwadzieścia pięć procent') == [25]
    assert find_integers('ciszej o pięciu') == [5]
    assert find_integers('glosnosc na trzydziesci') == [30]
    assert find_integers('daj 40%') == [40]
    assert find_integers('głośniej') == []


def test_plan_maps_schemas_to_questions():
    tools = dispatcher()[0].list_tools()
    plan = build_plan(tools)
    assert plan is build_plan(tools)  # cached
    tool_question = plan.questions[0]
    assert tool_question['name'] == 'tool' and tool_question['type'] == 'choice'
    values = [choice['value'] for choice in tool_question['choices']]
    assert 'play_radio' in values and values[-1] == 'none'
    kinds = {name: [(a.name, a.kind) for a in args] for name, args in plan.arguments.items()}
    assert kinds['play_radio'] == [('station', 'choice')]
    assert kinds['volume_set'] == [('level', 'integer')]
    assert kinds['play_spotify'] == [('search_query', 'presence')]
    assert kinds['queue_spotify'] == [('search_query', 'extract')]
    station = next(q for q in plan.questions if '„station”' in q['instructions'])
    assert [c['value'] for c in station['choices']] == ['Radio Zet', 'RMF FM', 'Radio 357',
                                                        '__other__']


def test_plan_respects_question_limit():
    from open_lexa.handlers.base import MCPTool
    tools = [MCPTool(f't{i}', 'tool', {'type': 'object', 'properties': {
        'mode': {'type': 'string', 'enum': ['a', 'b']}}}) for i in range(450)]
    plan = build_plan(tools)
    assert len(plan.questions) == 400
    assert plan.arguments['t449'][0].kind == 'extract'
    assert plan.arguments['t0'][0].kind == 'choice'


def test_argument_free_tool_needs_one_decisions_request():
    disp, server = dispatcher()
    llm = FakeLLM('stop')
    result = process('zatrzymaj muzykę', llm, disp)
    assert result['status'] == 'handled' and server.calls == [('stop', {})]
    assert result['decision'] == {'source': 'decisions', 'tool': 'stop', 'confidence': 0.95,
                                  'duration_ms': result['decision']['duration_ms']}
    assert llm.bodies[0]['model'] == 'gpt-6-luna' and llm.chats == []


def test_station_choice_and_numbers_skip_chat():
    disp, server = dispatcher()
    llm = FakeLLM('play_radio', args={('play_radio', 'station'): 'RMF FM'})
    assert process('puść rmf-u', llm, disp)['status'] == 'handled'
    llm = FakeLLM('volume_set')
    assert process('głośność na trzydzieści', llm, disp)['status'] == 'handled'
    llm_up = FakeLLM('volume_up')
    assert process('trochę głośniej', llm_up, disp)['status'] == 'handled'
    assert server.calls == [('play_radio', {'station': 'RMF FM'}),
                            ('volume_set', {'level': 30}), ('volume_up', {})]
    assert llm.chats == [] and llm_up.chats == []


def test_free_text_and_unknown_values_use_forced_extraction():
    disp, server = dispatcher()
    llm = FakeLLM('play_spotify', args={('play_spotify', 'search_query'): 0.9},
                  chat=('play_spotify', {'search_query': 'Metallica'}))
    result = process('puść metallikę na spotify', llm, disp)
    assert result['decision']['source'] == 'decisions+extract'
    assert llm.chats[0]['tool_choice'] == {'type': 'function', 'function': {'name': 'play_spotify'}}
    assert [t['function']['name'] for t in llm.chats[0]['tools']] == ['play_spotify']
    # Query absent: no extraction request.
    bare = FakeLLM('play_spotify', args={('play_spotify', 'search_query'): 0.1})
    process('włącz spotify', bare, disp)
    assert bare.chats == []
    other = FakeLLM('play_radio', args={('play_radio', 'station'): '__other__'},
                    chat=('play_radio', {'station': 'Radio Nowy Świat'}))
    process('włącz nowy świat', other, disp)
    unparsed = FakeLLM('volume_set', chat=('volume_set', {'level': 100}))
    process('głośność na maksa', unparsed, disp)
    assert server.calls == [('play_spotify', {'search_query': 'Metallica'}),
                            ('play_spotify', {}),
                            ('play_radio', {'station': 'Radio Nowy Świat'}),
                            ('volume_set', {'level': 100})]


def test_none_and_low_confidence_do_not_run_tools():
    disp, server = dispatcher()
    said = []
    announce = lambda key, **_: said.append(key)
    assert process('jaka jutro pogoda', FakeLLM(None), disp, announce=announce)['status'] == 'no_tool'
    assert process('może muzyka', FakeLLM('play_music', confidence=0.4), disp,
                   announce=announce)['status'] == 'no_tool'
    assert server.calls == [] and said == ['not_understood', 'not_understood']


def test_decisions_error_falls_back_to_chat(caplog):
    caplog.set_level(logging.INFO)
    disp, server = dispatcher()
    llm = FakeLLM(decide_error=RuntimeError('404'), chat=('pause', {}))
    result = process('pauza', llm, disp, session='abc')
    assert result['status'] == 'handled' and result['decision']['source'] == 'llm_fallback'
    assert 'decision_fallback session=abc to=chat' in caplog.text
    assert 'agent_decision session=abc source=llm_fallback tool=pause duration_ms=' in caplog.text


def test_shadow_executes_chat_and_logs_comparison(caplog):
    caplog.set_level(logging.INFO)
    disp, server = dispatcher()
    llm = FakeLLM('next_track', decider='shadow', chat=('next_track', {}))
    result = process('następna', llm, disp, session='abc')
    assert result['status'] == 'handled' and result['decision']['source'] == 'llm'
    assert result['shadow']['agree_args'] is True and result['shadow']['tool'] == 'next_track'
    assert server.calls == [('next_track', {})]  # executed once, by the chat decision
    for _ in range(200):  # the comparison is logged from the shadow thread
        if 'decision_shadow' in caplog.text:
            break
        time.sleep(0.01)
    assert 'decision_shadow session=abc chat_tool=next_track decisions_tool=next_track ' \
           'agree_tool=True agree_args=True' in caplog.text
    assert llm.stats['shadow_agree'] == 1


def test_decider_settings():
    base = {'mode': 'always', 'model': 'gpt-small', 'api_key': 'k'}
    assert validate_settings(base)['decider'] == 'chat'
    settings = validate_settings({**base, 'decider': 'decisions', 'decision_threshold': '0.7'})
    assert settings['decision_model'] == 'gpt-6-luna' and settings['decision_threshold'] == '0.7'
    for bad in ({'decider': 'magic'}, {'decider': 'shadow', 'url': 'http://open-lexa-llm:8000/v1'},
                {'decider': 'decisions', 'decision_threshold': '2'}):
        with pytest.raises(LLMConfigError):
            validate_settings({**base, **bad})


def test_tool_llm_posts_to_decisions_without_sdk_resource():
    posted = []
    client = NS(post=lambda path, **kwargs: posted.append((path, kwargs)) or {'answers': []})
    llm = ToolLLM({'mode': 'always', 'model': 'm', 'api_key': 'k', 'decider': 'decisions'},
                  client=client)
    assert llm.decide({'model': 'gpt-6-luna'}) == {'answers': []}
    assert posted == [('/decisions', {'body': {'model': 'gpt-6-luna'}, 'cast_to': object})]
