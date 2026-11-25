"""Fixed transport/volume phrases decided without a model call."""
import logging

import pytest

from open_lexa.fast_path import match
from open_lexa.llm import LLMConfigError, ToolLLM, validate_settings
from open_lexa.numbers import only_integer
from open_lexa.tool_agent import process

from test_decisions import FakeLLM, dispatcher


@pytest.fixture
def tools():
    return {tool.name: tool for tool in dispatcher()[0].list_tools()}


@pytest.mark.parametrize('text, expected', [
    ('Stop.', ('stop', {})),
    ('Zatrzymaj muzykę.', ('stop', {})),
    ('zatrzymaj', ('stop', {})),
    ('Wyłącz muzykę', ('stop', {})),
    ('Proszę zatrzymaj muzykę', ('stop', {})),
    ('Pauza', ('pause', {})),
    ('Wstrzymaj odtwarzanie.', ('pause', {})),
    ('Wznów muzykę', ('resume', {})),
    ('Graj dalej', ('resume', {})),
    ('Następny utwór', ('next_track', {})),
    ('Następna piosenka.', ('next_track', {})),
    ('Puść następny', ('next_track', {})),
    ('Przewiń dalej', ('next_track', {})),
    ('Pomiń tę piosenkę', ('next_track', {})),
    ('Dalej.', ('next_track', {})),
    ('Wyłącz to.', ('stop', {})),
    ('Zatrzymaj radia!', ('stop', {})),
    ('Daj głośniej.', ('volume_up', {})),
    ('Ustaw głos na dwadzieścia procent.', ('volume_set', {'level': 20})),
    ('Poprzedni utwór', ('previous_track', {})),
    ('Ustaw głośność na dziesięć.', ('volume_set', {'level': 10})),
    ('Ustaw głośność na dwadzieścia.', ('volume_set', {'level': 20})),
    ('Głośność 35%', ('volume_set', {'level': 35})),
    ('głośność na dwadzieścia pięć procent', ('volume_set', {'level': 25})),
    ('Głośniej', ('volume_up', {})),
    ('Trochę ciszej.', ('volume_down', {})),
    ('Ciszej o pięć', ('volume_down', {'level': 5})),
    ('Podgłoś muzykę', ('volume_up', {})),
    ('Ścisz', ('volume_down', {})),
])
def test_fixed_phrases(tools, text, expected):
    assert match(text, tools) == expected


@pytest.mark.parametrize('text', [
    '', 'nie zatrzymuj muzyki', 'stop i włącz radio', 'zatrzymaj muzykę w kuchni',
    'wyłącz', 'włącz muzykę', 'włącz RMF FM', 'głośność na maksa',
    'ustaw głośność na sto pięćdziesiąt', 'głośność na dwadzieścia w salonie',
    'ciszej o trochę', 'następny tydzień będzie ciepły', 'Włącz subfocus na Spotify.',
])
def test_everything_else_goes_to_the_model(tools, text):
    assert match(text, tools) is None


def test_phrase_needs_its_tool_offered(tools):
    del tools['stop']
    assert match('stop', tools) is None


def test_only_integer():
    assert only_integer('trzydzieści') == 30
    assert only_integer('25 procent') == 25
    assert only_integer('trzydzieści na kuchni') is None
    assert only_integer('pięć sześć') is None
    assert only_integer('') is None


def test_process_skips_the_model_and_shadow(caplog):
    caplog.set_level(logging.INFO, logger='open_lexa.tool_agent')
    disp, server = dispatcher()
    llm = FakeLLM('play_music', decider='shadow')
    llm.fast_path = True
    result = process('Ustaw głośność na dwadzieścia.', llm, disp, session='abc')
    assert result['status'] == 'handled'
    assert server.calls == [('volume_set', {'level': 20})]
    assert result['decision'] == {'source': 'fast', 'tool': 'volume_set', 'duration_ms': 0}
    assert 'shadow' not in result
    assert llm.chats == [] and llm.bodies == []
    assert llm.stats == {'calls': 0, 'failures': 0, 'fast_path_hits': 1}
    assert any('agent_decision session=abc source=fast tool=volume_set' in r.getMessage()
               for r in caplog.records)


def test_process_uses_the_model_when_fast_path_is_off():
    disp, server = dispatcher()
    llm = FakeLLM('stop')  # no fast_path attribute: off
    result = process('zatrzymaj muzykę', llm, disp)
    assert result['decision']['source'] == 'decisions' and len(llm.bodies) == 1


def test_unmatched_text_still_goes_to_the_model():
    disp, server = dispatcher()
    llm = FakeLLM('play_music')
    llm.fast_path = True
    result = process('włącz muzykę', llm, disp)
    assert result['decision']['source'] == 'decisions' and server.calls == [('play_music', {})]


def test_setting_defaults_on_and_can_be_turned_off():
    base = {'mode': 'always', 'model': 'm', 'api_key': 'k'}
    assert validate_settings(base)['fast_path'] == 'on'
    assert ToolLLM(base, client=object()).fast_path is True
    assert ToolLLM({**base, 'fast_path': 'OFF'}, client=object()).fast_path is False
    with pytest.raises(LLMConfigError, match='LLM_FAST_PATH'):
        validate_settings({**base, 'fast_path': 'maybe'})
