"""Fixed phrases that pick their tool without a model call.

Transport and volume commands ("stop", "pauza", "następny", "głośność na 20",
"ciszej o pięć") are short and unambiguous, yet a Chat Completions round trip
costs ~1.2 s. :func:`match` recognises them only when the **whole** transcript
is one of the phrases below (after :func:`text.phonetic`, so diacritics,
punctuation and case do not matter); anything longer or different ("nie
zatrzymuj", "stop, włącz radio") goes to the model as before. A phrase is used
only when its tool is offered by the dispatcher and the arguments pass the
tool's minimum/maximum.
"""
from __future__ import annotations

import re
from typing import Mapping

from .numbers import only_integer
from .text import phonetic

# Patterns are written in phonetic form: no diacritics, rz→z, ch→h, ó→u.
_PLEASE = r'(?:prosze )?'
_PLEASE_END = r'(?: prosze)?'
_MUSIC = r'(?: (?:muzyke|muzyka|muzyki|muzyczke|odtwazanie|granie|radio|radia|spotify|to))?'
_TRACK = r'(?: (?:utwur|utwor|piosenka|piosenke|kawalek|numer))?'
_PLAY = r'(?:(?:pusc|wlacz|daj|zagraj) )?'
_BIT = r'(?:trohe |jeszcze |daj )?'
_NUMBER = r'(?P<level>.+?)'

_PHRASES: tuple[tuple[str, str], ...] = (
    ('stop', rf'(?:stop|zatzymaj){_MUSIC}|wylacz(?: (?:muzyke|muzyka|radio|radia|spotify|granie|to))'),
    ('pause', rf'(?:pauza|zapauzuj|wstzymaj){_MUSIC}'),
    ('resume', rf'(?:wznuw|kontynuuj){_MUSIC}|graj dalej'),
    ('next_track', rf'dalej|{_PLAY}(?:nastepny|nastepna|nastepne|nastepnego){_TRACK}'
                   rf'|(?:pzewin|pomin)(?: (?:dalej|to|ten utwur|te piosenke)|{_TRACK})'),
    ('previous_track', rf'{_PLAY}(?:popzedni|popzednia|popzednie|popzedniego){_TRACK}'
                       rf'|(?:wruc|cofnij)(?: do popzedniego{_TRACK})'),
    ('volume_set', rf'(?:(?:ustaw|zmien|daj) )?(?:glosnosc|glos) (?:na )?{_NUMBER}'),
    ('volume_up', rf'{_BIT}(?:glosniej|podglos(?: muzyke)?|zwieksz glosnosc)(?: o {_NUMBER})?'),
    ('volume_down', rf'{_BIT}(?:ciszej|scisz(?: muzyke)?|pzycisz(?: muzyke)?|zmniejsz glosnosc)'
                    rf'(?: o {_NUMBER})?'),
)
_COMPILED = tuple((tool, re.compile(rf'{_PLEASE}(?:{pattern}){_PLEASE_END}'))
                  for tool, pattern in _PHRASES)


def _in_range(value: int, schema: Mapping) -> bool:
    low, high = schema.get('minimum'), schema.get('maximum')
    return (low is None or value >= low) and (high is None or value <= high)


def match(text: str | None, tools: Mapping[str, object]) -> tuple[str, dict] | None:
    """``(tool, arguments)`` for a fixed phrase whose tool is offered, else ``None``."""
    spoken = phonetic(text)
    if not spoken:
        return None
    for name, pattern in _COMPILED:
        found = pattern.fullmatch(spoken)
        if found is None or name not in tools:
            continue
        arguments: dict = {}
        level = found.groupdict().get('level')
        if level is not None:
            value = only_integer(level)
            schema = getattr(tools[name], 'input_schema', None) or {}
            prop = ((schema.get('properties') or {}).get('level') or {}) \
                if isinstance(schema, Mapping) else {}
            if value is None or not prop or not _in_range(value, prop):
                return None  # "głośność na maksa", out of range: let the model decide
            arguments['level'] = value
        return name, arguments
    return None
