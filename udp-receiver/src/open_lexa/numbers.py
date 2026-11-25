"""Find integers in Polish transcripts: digits and number words (0-100).

Used to fill integer tool arguments ("głośność na trzydzieści", "ciszej o pięć")
without asking a generating model. Matching runs on :func:`text.phonetic`, so
missing diacritics and inflected forms ("o pięciu", "do dwudziestu") still match.
"""
from __future__ import annotations

import re

from .text import phonetic

# Whole words in phonetic form (no diacritics, rz→z, ch→h, ó→u), so "trzy" is
# "tzy" and "czterech" is "cztereh".
_UNITS = {
    'zero': 0, 'jeden': 1, 'jedna': 1, 'jedno': 1, 'jednego': 1, 'jednej': 1,
    'dwa': 2, 'dwie': 2, 'dwuh': 2, 'tzy': 3, 'tzeh': 3,
    'cztery': 4, 'cztereh': 4, 'piec': 5,
    'pieciu': 5, 'szesc': 6, 'szesciu': 6, 'siedem': 7, 'siedmiu': 7,
    'osiem': 8, 'osmiu': 8, 'dziewiec': 9, 'dziewieciu': 9,
}
_TEENS = {
    'dziesiec': 10, 'dziesieciu': 10, 'jedenascie': 11, 'jedenastu': 11,
    'dwanascie': 12, 'dwunastu': 12, 'tzynascie': 13, 'tzynastu': 13,
    'czternascie': 14, 'czternastu': 14, 'pietnascie': 15, 'pietnastu': 15,
    'szesnascie': 16, 'szesnastu': 16, 'siedemnascie': 17, 'siedemnastu': 17,
    'osiemnascie': 18, 'osiemnastu': 18, 'dziewietnascie': 19, 'dziewietnastu': 19,
}
_TENS = {
    'dwadziescia': 20, 'dwudziestu': 20, 'tzydziesci': 30, 'tzydziestu': 30,
    'czterdziesci': 40, 'czterdziestu': 40, 'piecdziesiat': 50, 'piecdziesieciu': 50,
    'szescdziesiat': 60, 'szescdziesieciu': 60, 'siedemdziesiat': 70,
    'siedemdziesieciu': 70, 'osiemdziesiat': 80, 'osiemdziesieciu': 80,
    'dziewiecdziesiat': 90, 'dziewiecdziesieciu': 90, 'sto': 100, 'stu': 100,
}
_WORDS = {**_UNITS, **_TEENS, **_TENS}


def _value(word: str) -> int | None:
    return _WORDS.get(word)


def find_integers(text: str | None) -> list[int]:
    """All integers mentioned in ``text``, in order (compound words combined).

    >>> find_integers('ustaw głośność na dwadzieścia pięć procent')
    [25]
    >>> find_integers('ciszej o 5')
    [5]
    """
    words = phonetic(text).split()
    found: list[int] = []
    index = 0
    while index < len(words):
        word = words[index]
        digits = re.fullmatch(r'(\d{1,3})(?:procent\w*)?', word)
        if digits:
            found.append(int(digits.group(1)))
            index += 1
            continue
        value = _value(word)
        if value is None:
            index += 1
            continue
        index += 1
        if value in _TENS.values() and value not in (100,) and index < len(words):
            unit = _value(words[index])
            if unit is not None and 1 <= unit <= 9:
                value += unit
                index += 1
        found.append(value)
    return found


def only_integer(text: str | None) -> int | None:
    """The integer when ``text`` is nothing but one number ("25", "dwadzieścia pięć procent").

    >>> only_integer('trzydzieści')
    30
    >>> only_integer('trzydzieści na kuchni') is None
    True
    """
    words = phonetic(text).split()
    if words and words[-1].startswith('procent'):
        words = words[:-1]
    if not words or any(not re.fullmatch(r'\d{1,3}(?:procent\w*)?', word) and word not in _WORDS
                        for word in words):
        return None
    found = find_integers(' '.join(words))
    return found[0] if len(found) == 1 else None
