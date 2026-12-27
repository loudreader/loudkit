"""Acronyms, spelled in the language being read.

See ``docs/design/text-funnel.md``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from typing import NamedTuple

from .textconfig import grammar_languages

__all__ = [
    "letter_name",
    "said_parts",
    "spell_acronym",
    "spell_acronyms",
    "spells_acronyms",
    "word_acronyms",
]

_MIN_LETTERS = 2
_MAX_LETTERS = 5
"""Above five letters an all-caps run is far more often a shout, a product name
or a heading than an initialism, and spelling one out is a worse error than
leaving it, the listener can read ``SIGGRAPH``; they cannot un-hear
*ess-eye-gee-gee-ar-ay-pee-aitch*."""


_ONLY_SPACE = re.compile(
    "[\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*"
)


class _LetterTable(NamedTuple):
    """One language's spelling tables, read from ``numbers.json``."""

    names: dict[str, str]
    """Letter to its spoken name."""
    word_acronyms: frozenset[str]
    """All-caps words this language says as words, not letter by letter."""
    spoken_acronyms: dict[str, str]
    """Acronyms said some other way than their letters: Polish ``IT`` is *aj-ti*."""


@lru_cache(maxsize=1)
def _tables() -> dict[str, _LetterTable]:
    out: dict[str, _LetterTable] = {}
    for lang, entry in grammar_languages().items():
        names = entry.get("letter_names")
        if not names:
            continue
        out[lang] = _LetterTable(
            dict(names),
            frozenset(entry.get("word_acronyms", ())),
            dict(entry.get("spoken_acronyms", {})),
        )
    return out


def spells_acronyms(language: str) -> bool:
    """Whether this language has a letter table at all."""
    return language in _tables()


def word_acronyms(language: str) -> frozenset[str]:
    """The acronyms this language reads as words rather than spelling."""
    entry = _tables().get(language)
    return entry.word_acronyms if entry else frozenset()


def letter_name(letter: str, language: str) -> str | None:
    """What ``language`` calls one letter, or ``None`` if it has no name for it.

    ``None`` rather than a guess: a letter with no entry means the acronym is
    left alone entirely, because half-spelling one (*ef-be-**q***) is worse than
    not spelling it.
    """
    entry = _tables().get(language)
    if entry is None:
        return None
    return entry.names.get(letter.lower())


def spell_acronym(word: str, language: str) -> str | None:
    """``word`` as spelled-out letters, or ``None`` if it should be left alone.

    Returns ``None``, meaning "not an acronym, or not one I can spell", for a
    word that is not all-caps, is too short or too long, is a word in this
    language, or contains a letter this language has no name for.
    """
    entry = _tables().get(language)
    if entry is None or len(word) < _MIN_LETTERS or not word.isupper() or not word.isalpha():
        return None
    lowered = word.lower()
    names_by_letter, words, spoken = entry
    if lowered in words:
        # A word, not an initialism: read as itself, lowercased so no later pass
        # mistakes it for an acronym again.
        return lowered
    if lowered in spoken:
        return spoken[lowered]
    if len(word) > _MAX_LETTERS:
        return None
    names = [names_by_letter.get(ch) for ch in lowered]
    if any(name is None for name in names):
        return None
    # Hyphens rather than spaces: they keep the letters one prosodic unit, so
    # the model reads a run of names instead of a list of tiny words.
    return "-".join(name for name in names if name is not None)


def said_parts(parts: Sequence[str], language: str) -> int:
    """How many leading ``parts`` are one acronym as :func:`spell_acronym` said it.

    ``parts`` are the pieces of a hyphenated word. An acronym is two or more
    letter names, or one of the spoken forms. Zero means neither.
    """
    entry = _tables().get(language)
    if entry is None:
        return 0
    names = set(entry.names.values())
    count = 0
    while count < len(parts) and parts[count] in names:
        count += 1
    longest = count if count >= _MIN_LETTERS else 0
    for said in entry.spoken_acronyms.values():
        pieces = said.split("-")
        if len(pieces) > longest and list(parts[: len(pieces)]) == pieces:
            longest = len(pieces)
    return longest


def spell_acronyms(text: str, language: str) -> str:
    """Every lone acronym in ``text``, spelled the way ``language`` spells it.

    See ``docs/design/text-funnel.md``.
    """
    if not spells_acronyms(language) or not any(ch.isupper() for ch in text):
        return text

    tokens = re.split(r"(\W+)", text)
    words = [t for t in tokens if t and t.isalpha() and len(t) > 1]
    spoken = _tables()[language].spoken_acronyms
    if (
        len(words) > 1
        and all(t.isupper() for t in words)
        and not all(t.lower() in spoken for t in words)
    ):
        # The whole text is capitals: someone pasted a shout, or a headline.
        # Nothing but known acronyms is a list instead: "IT, PR i AI".
        return text

    def is_caps(index: int) -> bool:
        token = tokens[index]
        return bool(token) and token.isalpha() and token.isupper() and len(token) > 1

    def is_mark(index: int) -> bool:
        return _ONLY_SPACE.fullmatch(tokens[index]) is None

    out = list(tokens)
    for i, token in enumerate(tokens):
        if not is_caps(i):
            continue
        # Neighbours, skipping the separator token between words. A mark between
        # a known acronym and its neighbour makes them a list: "IT, PR i AI".
        known = token.lower() in spoken
        before = i >= 2 and is_caps(i - 2) and not (known and is_mark(i - 1))
        after = i + 2 < len(tokens) and is_caps(i + 2) and not (known and is_mark(i + 1))
        if before or after:
            continue  # part of a run: emphasis, not an initialism
        said = spell_acronym(token, language)
        if said is not None:
            out[i] = said
    return "".join(out)
