"""Exercise protocol and reward together without a tokenizer download."""

import unittest
from scripts.sft.verifier import Gemma4Parser, OPEN, STOP_REASONS
from scripts.rlvr.compat import reward


class Tokenizer:
    def decode(self, ids, **kwargs):
        return "".join({7: r"\boxed{42}", 8: "42", 9: "?"}[i] for i in ids)


class ProtocolTest(unittest.TestCase):
    def score(self, ids, reason=STOP_REASONS[106]):
        result = Gemma4Parser(Tokenizer()).parse_ids(ids, max_new_tokens=32, finish_reason=reason)
        return reward(result["protocol_status"], result["final_text"], ids[-1] == 106, "42")

    def test_only_final_counts(self):
        self.assertEqual(self.score([*OPEN, 9, 101, 7, 106]), 1)
        for final in ([], [8], [7, 9], [7, 7]):
            self.assertEqual(self.score([*OPEN, 7, 101, *final, 106]), 0)

    def test_malformed_and_truncated(self):
        for ids in ([*OPEN, 7], [101, *OPEN, 7, 106], [*OPEN, 101, *OPEN, 101, 7, 106],
                    [*OPEN, 101, 7, 1], [*OPEN, 106, 101, 7, 106], [*OPEN, 101, 7, 50]):
            self.assertEqual(self.score(ids), 0)
        self.assertEqual(self.score([*OPEN, 101, 7, 106], "length_limit"), 0)
