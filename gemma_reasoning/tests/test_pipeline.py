import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gemma_reasoning.generate.pipeline import build_easy_reasoning_record
from gemma_reasoning.generate.problem_generator import generate_problem
from gemma_reasoning.solver.bit.bit_solver import solve_bit_manipulation
from gemma_reasoning.solver.numeric import rule_ranking
from gemma_reasoning.solver.symbol import pattern_index
from gemma_reasoning.solver.text.text_cipher import solve_text_cipher
from scripts.assemble_shards import SftJsonlSource, merge_sft_jsonl_sources

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "data"


class PipelineTests(unittest.TestCase):
    def test_source_ids_and_empty_split(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.jsonl"
            source.write_text('{"id":0}\n\n{"sample_id":"甲","metadata":{"n":2}}\n', encoding="utf-8")
            target = Path(tmp) / "merged"
            counts = merge_sft_jsonl_sources(
                output_root=target, train_sources=[SftJsonlSource("a", source)], val_sources=[]
            )
            rows = [
                json.loads(line)
                for line in (target / "train/a.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual((counts["train_count"], counts["val_count"]), (2, 0))
            self.assertEqual([row["sample_id"] for row in rows], ["a_0", "a_甲"])
            self.assertEqual(rows[1]["metadata"]["n"], 2)

    @unittest.skipUnless((DATA_ROOT / "mixed").is_dir(), "local frozen data is not distributed")
    def test_shard_order(self):
        for name, symbol_position in (("mixed", 3), ("continuation", 5)):
            for split in ("train", "val"):
                files = sorted((DATA_ROOT / name / split).glob("*.jsonl"))
                self.assertEqual([p.name[:2] for p in files], [f"{i:02}" for i in range(1, 8)])
                self.assertEqual(files[symbol_position - 1].name, f"{symbol_position:02}_pure_symbol.jsonl")

    def test_ordered_digit_mapping(self):
        self.assertEqual(pattern_index.canonical_digit_signature("332-10"), "AAB-CD")
        self.assertEqual(pattern_index.state_for_signature("AAB-CD", "332-10"), "3210")
        self.assertEqual(rule_ranking.evaluate_numeric_24_rule("02+09", rule_name="add"), "11")

    def test_unit_trace(self):
        row = build_easy_reasoning_record(
            problem_type="unit_conversion",
            question="2 m becomes 6\n4 m becomes 12\nNow, convert the following measurement: 5 m",
            raw_answer="15",
            source_id="check",
            schema_version="reasoning_sft_v1",
            template_name="unit",
            template_path=ROOT / "templates/conversion_steps.j2",
        )
        self.assertEqual([m["role"] for m in row["messages"]], ["user", "assistant"])
        self.assertIn("15", row["messages"][-1]["content"])

    def test_gravity_trace(self):
        row = build_easy_reasoning_record(
            problem_type="physics_gravity",
            question="For t = 2s, distance = 12 m\nFor t = 3s, distance = 27 m\nNow, determine the falling distance for t = 4s",
            raw_answer="48",
            source_id="check",
            schema_version="reasoning_sft_v1",
            template_name="gravity",
            template_path=ROOT / "templates/gravity_steps.j2",
        )
        self.assertEqual([m["role"] for m in row["messages"]], ["user", "assistant"])
        self.assertIn("48", row["messages"][-1]["content"])

    def test_numeral_trace(self):
        prob = generate_problem("numeral_system", seed=7)
        row = build_easy_reasoning_record(
            problem_type="numeral_system",
            question=prob.prompt,
            raw_answer=prob.answer,
            source_id="numeral_check",
            schema_version="reasoning_sft_v1",
            template_name="numeral",
            template_path=ROOT / "templates/numeral_steps.j2",
        )
        self.assertIn(prob.answer, row["messages"][-1]["content"])

    def test_bit_solver_and_trace_on_synthetic_and_val(self):
        prob = generate_problem("bit_manipulation", seed=42)
        solved = solve_bit_manipulation(prob.prompt)
        self.assertIsNotNone(solved)
        self.assertEqual(solved.prediction, prob.answer)
        row = build_easy_reasoning_record(
            problem_type="bit_manipulation",
            question=prob.prompt,
            raw_answer=prob.answer,
            source_id="bit_check",
            schema_version="reasoning_sft_v1",
            template_name="bit",
            template_path=ROOT / "templates/bit_steps.j2",
        )
        self.assertIn(prob.answer, row["messages"][-1]["content"])

        # The real validation sample needs the frozen local data archive.  It is
        # absent in a public clone, so keep this check optional instead of
        # fabricating a fixture.
        data_file = DATA_ROOT / "mixed/val/01_bit.jsonl"
        if data_file.is_file():
            with data_file.open(encoding="utf-8") as handle:
                first_val = json.loads(handle.readline())
            val_solved = solve_bit_manipulation(first_val["messages"][0]["content"])
            self.assertIsNotNone(val_solved)
            expected = first_val["messages"][1]["content"].removeprefix("\\boxed{").removesuffix("}")
            self.assertEqual(val_solved.prediction, expected)

    def test_text_cipher_solver_and_trace(self):
        prob = generate_problem("text_cipher", seed=11)
        solved = solve_text_cipher(prob.prompt)
        self.assertIsNotNone(solved)
        self.assertEqual(solved.prediction, prob.answer)
        row = build_easy_reasoning_record(
            problem_type="text_cipher",
            question=prob.prompt,
            raw_answer=prob.answer,
            source_id="text_check",
            schema_version="reasoning_sft_v1",
            template_name="text",
            template_path=ROOT / "templates/text_cipher_steps.j2",
        )
        self.assertIn(prob.answer, row["messages"][-1]["content"])

    def test_equation_problem_generators(self):
        num_prob = generate_problem("equation_transformation", seed=3)
        sym_prob = generate_problem("equation_pure_symbol", seed=5)
        self.assertIn("Now, determine the result for:", num_prob.prompt)
        self.assertIn("Now, determine the result for:", sym_prob.prompt)
