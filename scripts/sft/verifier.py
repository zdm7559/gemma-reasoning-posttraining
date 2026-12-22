"""Token-ID Thinking/Final protocol state machine for strict RLVR verification and CPU audits.

Consumes generated token IDs directly before text decoding so candidate boxes,
trailing numbers, or forged tags inside the Thinking channel can never be scored
as final answers. Final binary reward is computed by ``rlvr.compat.reward``.
"""

from collections.abc import Sequence
from typing import Any

__all__ = ["Gemma4Parser", "STOP_REASONS"]

OPEN = (100, 45518, 107)
CLOSE = 101
TURN = 106
STOP_REASONS = {1: "eos", TURN: "turn_end", 50: "tool_response"}


class Gemma4Parser:
    """Strict single-thought state machine; protocol violations are irreversible."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    @classmethod
    def from_snapshot(cls, tokenizer, snapshot):
        """Follow the sampler factory interface and validate control-token mapping."""
        parser = cls(tokenizer)
        if parser.decode([*OPEN, CLOSE, TURN]) != "<|channel>thought\n<channel|><turn|>":
            raise ValueError(f"Tokenizer protocol mismatch in {snapshot}")
        return parser

    def decode(self, ids: Sequence[int]) -> str:
        """Decode token IDs while preserving control tokens and raw whitespace."""
        return self.tokenizer.decode(list(ids), skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)

    def parse_ids(self, ids: Sequence[int], *, max_new_tokens: int,
                  finish_reason: str, sample_id=None) -> dict[str, Any]:
        """Return structural protocol status, Final text, and audit events; reject truncated or malformed turns."""
        events, errors = [], []
        start = None
        state = "START"

        def transition(pos, event, target):
            nonlocal state
            events.append(dict(position=pos, event=event, **{"from": state, "to": target}))
            state = target

        if tuple(ids[:len(OPEN)]) != OPEN:
            errors.append("invalid_opening")
        else:
            transition(0, "thought_open", "THINKING")
        for pos in range(len(OPEN), len(ids)):
            token = ids[pos]
            if token == CLOSE and state == "THINKING":
                transition(pos, "thought_close", "FINAL")
                start = pos + 1
            elif token in (OPEN[0], CLOSE):
                errors.append(f"unexpected_channel_control@{pos}")
            elif token in STOP_REASONS:
                if state != "FINAL" or pos != len(ids) - 1 or token != TURN:
                    errors.append(f"unexpected_stop@{pos}")
                transition(pos, STOP_REASONS[token], "END")

        if state != "END" or finish_reason != STOP_REASONS[TURN] or len(ids) > max_new_tokens:
            errors.append("incomplete_turn")
        # Never recover candidates from invalid trajectories, even if a matching box appears near the end.
        final = self.decode(ids[start:-1]) if start is not None and not errors else None
        text = (final or "").strip()
        boxes = [text[7:-1]] if text.startswith("\\boxed{") and text.endswith("}") and text.count("\\boxed{") == 1 else []
        return dict(sample_id=sample_id, state_transitions=events, protocol_errors=errors,
                    protocol_status="INVALID" if errors else "VALID", thinking_closed=start is not None,
                    final_text=final, strict_final_boxed_answers=boxes)
