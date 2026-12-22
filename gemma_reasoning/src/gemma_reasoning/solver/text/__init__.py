"""Monoalphabetic substitution-cipher solver.

Character mappings are inferred from aligned example sentence pairs.  Unknown
query characters are completed only when the bijection and observed vocabulary
leave exactly one candidate; otherwise no answer is returned.
"""

from .text_cipher import (
    TextCipherSolveResult,
    TextCipherWordAlignment,
    build_character_substitution_map,
    parse_text_cipher_prompt,
    solve_text_cipher,
)

__all__ = [
    "TextCipherSolveResult",
    "TextCipherWordAlignment",
    "build_character_substitution_map",
    "parse_text_cipher_prompt",
    "solve_text_cipher",
]
