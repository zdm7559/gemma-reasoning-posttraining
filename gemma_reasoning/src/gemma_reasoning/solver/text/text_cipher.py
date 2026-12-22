"""Monoalphabetic substitution-cipher solver and trace data.

The solver aligns example cipher/plain sentences to build a character bijection,
then completes an unknown query word only when the observed vocabulary and the
bijection leave exactly one candidate.  Ambiguous queries return no prediction
instead of guessing."""

from __future__ import annotations

import re
from dataclasses import dataclass

TEXT_CIPHER_QUERY_PATTERN = re.compile(r"Now,\s*decrypt the following text:\s*(.+)")


@dataclass(frozen=True, slots=True)
class TextCipherWordAlignment:
    cipher_word: str
    plain_word: str


@dataclass(frozen=True, slots=True)
class TextCipherSolveResult:
    examples: tuple[tuple[str, str], ...]
    query_text: str
    cipher_to_plain: dict[str, str]
    decoded_words: tuple[tuple[str, str], ...]
    prediction: str | None


def parse_text_cipher_prompt(prompt: str) -> tuple[list[tuple[str, str]], str] | None:
    """Extract aligned example sentences and the cipher query."""
    examples: list[tuple[str, str]] = []
    query_text: str | None = None
    for raw_line in prompt.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        query_match = TEXT_CIPHER_QUERY_PATTERN.search(line)
        if query_match is not None:
            query_text = query_match.group(1).strip()
            continue
        if "->" in line:
            lhs, rhs = [part.strip() for part in line.split("->", maxsplit=1)]
            if lhs and rhs:
                examples.append((lhs, rhs))
    if not examples or not query_text:
        return None
    return examples, query_text


def build_character_substitution_map(
    examples: list[tuple[str, str]],
) -> tuple[dict[str, str], dict[str, str]] | None:
    """Build a consistent cipher/plain bijection, or ``None`` on conflict."""
    cipher_to_plain: dict[str, str] = {}
    plain_to_cipher: dict[str, str] = {}
    for cipher_sentence, plain_sentence in examples:
        cipher_words = cipher_sentence.split()
        plain_words = plain_sentence.split()
        if len(cipher_words) != len(plain_words):
            continue
        for cword, pword in zip(cipher_words, plain_words, strict=True):
            if len(cword) != len(pword):
                continue
            for cch, pch in zip(cword, pword, strict=True):
                if cch in cipher_to_plain and cipher_to_plain[cch] != pch:
                    return None
                if pch in plain_to_cipher and plain_to_cipher[pch] != cch:
                    return None
                cipher_to_plain[cch] = pch
                plain_to_cipher[pch] = cch
    return cipher_to_plain, plain_to_cipher


def solve_text_cipher(
    prompt: str,
    *,
    vocabulary: set[str] | None = None,
) -> TextCipherSolveResult | None:
    """Infer a character bijection from examples and decode the query word-by-word with optional lexicon merging.

    Returns None on parse failure or mapping conflict. Ambiguous words keep '?'
    placeholders in decoded_words while leaving the full prediction empty.
    """
    parsed = parse_text_cipher_prompt(prompt)
    if parsed is None:
        return None

    examples, query_text = parsed
    maps = build_character_substitution_map(examples)
    if maps is None:
        return None
    cipher_to_plain, plain_to_cipher = maps

    vocab = set(vocabulary or ())
    for _, plain_sentence in examples:
        vocab.update(plain_sentence.split())

    decoded_pairs: list[tuple[str, str]] = []
    all_resolved = True
    for cword in query_text.split():
        partial = "".join(cipher_to_plain.get(ch, "?") for ch in cword)
        if "?" not in partial:
            decoded_pairs.append((cword, partial))
            continue

        # Attempt unique completion against known vocabulary under bijection constraints
        candidates: list[str] = []
        for candidate in vocab:
            if len(candidate) != len(cword):
                continue
            local_c2p = dict(cipher_to_plain)
            local_p2c = dict(plain_to_cipher)
            ok = True
            for cch, pch in zip(cword, candidate, strict=True):
                if cch in local_c2p and local_c2p[cch] != pch:
                    ok = False
                    break
                if pch in local_p2c and local_p2c[pch] != cch:
                    ok = False
                    break
                local_c2p[cch] = pch
                local_p2c[pch] = cch
            if ok:
                candidates.append(candidate)
        if len(candidates) == 1:
            resolved = candidates[0]
            for cch, pch in zip(cword, resolved, strict=True):
                cipher_to_plain[cch] = pch
                plain_to_cipher[pch] = cch
            decoded_pairs.append((cword, resolved))
        else:
            all_resolved = False
            decoded_pairs.append((cword, partial))

    prediction = " ".join(plain for _, plain in decoded_pairs) if all_resolved else None
    return TextCipherSolveResult(
        examples=tuple(examples),
        query_text=query_text,
        cipher_to_plain=dict(sorted(cipher_to_plain.items())),
        decoded_words=tuple(decoded_pairs),
        prediction=prediction,
    )

__all__ = [
    "TextCipherSolveResult",
    "TextCipherWordAlignment",
    "build_character_substitution_map",
    "parse_text_cipher_prompt",
    "solve_text_cipher",
]
