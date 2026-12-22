"""Infer and apply 8-bit manipulation rules.

Each output bit is treated as a column of the example matrix.  A finite
catalogue of unary and binary operations (identity, NOT, XOR, AND, OR, XNOR,
and their cyclic-offset variants) is checked against every input column; the
simplest consistent operation is then applied to the query.  Per-bit matches
are retained so the rendered trace can explain each output bit."""

from __future__ import annotations

import re
from dataclasses import dataclass

N_BITS = 8

BIT_EXAMPLE_PATTERN = re.compile(r"^\s*([01]{8})\s*->\s*([01]{8})\s*$")
BIT_QUERY_PATTERN = re.compile(r"Now,\s*determine the output for:\s*([01]{8})")


@dataclass(frozen=True, slots=True)
class BitRuleMatch:
    output_bit: int
    rule_name: str
    query_value: int


@dataclass(frozen=True, slots=True)
class BitManipulationSolveResult:
    examples: tuple[tuple[str, str], ...]
    query_bits: str
    input_columns: tuple[str, ...]
    output_columns: tuple[str, ...]
    rule_matches: tuple[BitRuleMatch, ...]
    prediction: str | None


def parse_bit_manipulation_prompt(prompt: str) -> tuple[list[tuple[str, str]], str] | None:
    """Extract the example ``8-bit -> 8-bit`` rows and the query bits."""
    examples: list[tuple[str, str]] = []
    for line in prompt.splitlines():
        match = BIT_EXAMPLE_PATTERN.fullmatch(line.strip())
        if match is not None:
            examples.append((match.group(1), match.group(2)))
    query_match = BIT_QUERY_PATTERN.search(prompt)
    if not examples or query_match is None:
        return None
    return examples, query_match.group(1)


def _column_mask(bits: list[str], bit_index: int) -> int:
    mask = 0
    for row in bits:
        mask = (mask << 1) | int(row[bit_index])
    return mask


def _find_all_rules_for_output_bit(
    input_masks: list[int],
    target_mask: int,
    full_mask: int,
    query_bits: list[int],
    out_bit: int,
) -> list[tuple[int, str, tuple[object, ...], int]]:
    """Return matching (tier, rule_name, cyclic_signature, query_value) tuples."""
    found: list[tuple[int, str, tuple[object, ...], int]] = []
    if target_mask == 0:
        found.append((0, "SET0", ("SET0",), 0))
    if target_mask == full_mask:
        found.append((0, "SET1", ("SET1",), 1))

    for i in range(N_BITS):
        d = (i - out_bit) % N_BITS
        if input_masks[i] == target_mask:
            found.append((1, f"I{i}", ("I", d), query_bits[i]))
        if (~input_masks[i] & full_mask) == target_mask:
            found.append((1, f"NOT{i}", ("NOT", d), 1 - query_bits[i]))

    for i in range(N_BITS):
        mi, qi = input_masks[i], query_bits[i]
        for j in range(i + 1, N_BITS):
            mj, qj = input_masks[j], query_bits[j]
            pair_sig = tuple(sorted(((i - out_bit) % N_BITS, (j - out_bit) % N_BITS)))
            candidates = (
                (2, f"AND{i}{j}", ("AND", pair_sig), mi & mj, qi & qj),
                (2, f"OR{i}{j}", ("OR", pair_sig), mi | mj, qi | qj),
                (2, f"XOR{i}{j}", ("XOR", pair_sig), mi ^ mj, qi ^ qj),
                (2, f"AND-NOT{i}{j}", ("AND-NOT", pair_sig), (~(mi & mj)) & full_mask, 1 - (qi & qj)),
                (2, f"OR-NOT{i}{j}", ("OR-NOT", pair_sig), (~(mi | mj)) & full_mask, 1 - (qi | qj)),
                (2, f"XOR-NOT{i}{j}", ("XOR-NOT", pair_sig), (~(mi ^ mj)) & full_mask, 1 - (qi ^ qj)),
                (2, f"AND-N{i}_{j}", ("AND-N", (i - out_bit) % N_BITS, (j - out_bit) % N_BITS), ((~mi) & mj) & full_mask, (1 - qi) & qj),
                (2, f"AND-{i}_N{j}", ("AND-N", (j - out_bit) % N_BITS, (i - out_bit) % N_BITS), (mi & (~mj)) & full_mask, qi & (1 - qj)),
                (2, f"OR-N{i}_{j}", ("OR-N", (i - out_bit) % N_BITS, (j - out_bit) % N_BITS), ((~mi) | mj) & full_mask, (1 - qi) | qj),
                (2, f"OR-{i}_N{j}", ("OR-N", (j - out_bit) % N_BITS, (i - out_bit) % N_BITS), (mi | (~mj)) & full_mask, qi | (1 - qj)),
            )
            for tier, name, sig, mask, qval in candidates:
                if mask == target_mask:
                    found.append((tier, name, sig, qval))

    if found:
        return found

    for i in range(N_BITS):
        mi, qi = input_masks[i], query_bits[i]
        for j in range(i + 1, N_BITS):
            mj, qj = input_masks[j], query_bits[j]
            for k in range(j + 1, N_BITS):
                mk, qk = input_masks[k], query_bits[k]
                tri_sig = tuple(sorted(((i - out_bit) % N_BITS, (j - out_bit) % N_BITS, (k - out_bit) % N_BITS)))
                xor3 = mi ^ mj ^ mk
                if xor3 == target_mask:
                    found.append((4, f"XOR3_{i}{j}{k}", ("XOR3", tri_sig), qi ^ qj ^ qk))
                if (~xor3 & full_mask) == target_mask:
                    found.append((4, f"XNOR3_{i}{j}{k}", ("XNOR3", tri_sig), 1 - (qi ^ qj ^ qk)))
                maj = (mi & mj) | (mi & mk) | (mj & mk)
                if maj == target_mask:
                    found.append((4, f"MAJ{i}{j}{k}", ("MAJ", tri_sig), int((qi + qj + qk) >= 2)))
                if (~maj & full_mask) == target_mask:
                    found.append((4, f"MAJ-NOT{i}{j}{k}", ("MAJ-NOT", tri_sig), int((qi + qj + qk) < 2)))

    if found:
        return found

    for s in range(N_BITS):
        ms, qs = input_masks[s], query_bits[s]
        nms = (~ms) & full_mask
        for a in range(N_BITS):
            if a == s:
                continue
            ma, qa = input_masks[a], query_bits[a]
            for b in range(N_BITS):
                if b == s or b == a:
                    continue
                mb, qb = input_masks[b], query_bits[b]
                sig = ((s - out_bit) % N_BITS, (a - out_bit) % N_BITS, (b - out_bit) % N_BITS)
                ch = (ms & ma) | (nms & mb)
                if ch == target_mask:
                    found.append((5, f"CH{s}{a}{b}", ("CH", sig), qa if qs else qb))
                if (~ch & full_mask) == target_mask:
                    found.append((5, f"CH-NOT{s}{a}{b}", ("CH-NOT", sig), 1 - (qa if qs else qb)))

    return found


def solve_bit_manipulation(prompt: str) -> BitManipulationSolveResult | None:
    """Solve 8-bit transforms column by column via bitmask comparison across all examples.

    Returns None on parse failure. When some columns are unsolvable, per-column
    diagnostics are preserved while prediction stays None so UNRESOLVED zero
    placeholders are never used as training labels.
    """
    parsed = parse_bit_manipulation_prompt(prompt)
    if parsed is None:
        return None

    examples, query_bits_str = parsed
    inputs = [lhs for lhs, _ in examples]
    outputs = [rhs for _, rhs in examples]
    full_mask = (1 << len(examples)) - 1
    input_masks = [_column_mask(inputs, bit) for bit in range(N_BITS)]
    output_masks = [_column_mask(outputs, bit) for bit in range(N_BITS)]
    query_bits = [int(ch) for ch in query_bits_str]

    per_bit_candidates = [
        _find_all_rules_for_output_bit(input_masks, output_masks[bit], full_mask, query_bits, bit)
        for bit in range(N_BITS)
    ]
    sig_counts: dict[tuple[object, ...], int] = {}
    for cands in per_bit_candidates:
        for sig in {sig for _, _, sig, _ in cands}:
            sig_counts[sig] = sig_counts.get(sig, 0) + 1

    matches: list[BitRuleMatch] = []
    solved_bits: list[str] = []
    complete = True
    for out_bit, cands in enumerate(per_bit_candidates):
        if not cands:
            complete = False
            matches.append(BitRuleMatch(output_bit=out_bit, rule_name="UNRESOLVED", query_value=0))
        else:
            # Prefer simpler tier first when unique, or cyclic-offset consensus across output bits
            best = min(cands, key=lambda item: (item[0] > 2, -sig_counts.get(item[2], 0), item[0], item[1]))
            _, rule_name, _, qval = best
            matches.append(BitRuleMatch(output_bit=out_bit, rule_name=rule_name, query_value=qval))
            solved_bits.append(str(qval))

    input_columns = tuple("".join(row[b] for row in inputs) for b in range(N_BITS))
    output_columns = tuple("".join(row[b] for row in outputs) for b in range(N_BITS))
    prediction = "".join(solved_bits) if complete else None
    return BitManipulationSolveResult(
        examples=tuple(examples),
        query_bits=query_bits_str,
        input_columns=input_columns,
        output_columns=output_columns,
        rule_matches=tuple(matches),
        prediction=prediction,
    )

__all__ = [
    "BitManipulationSolveResult",
    "BitRuleMatch",
    "parse_bit_manipulation_prompt",
    "solve_bit_manipulation",
]
