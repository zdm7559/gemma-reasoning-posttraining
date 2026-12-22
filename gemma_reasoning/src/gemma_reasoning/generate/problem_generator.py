"""Synthetic prompt generator covering all six reasoning puzzle families."""

from __future__ import annotations

import random
from dataclasses import dataclass

from gemma_reasoning.solver.quantity.quantity_traces import _to_roman


@dataclass(frozen=True, slots=True)
class GeneratedProblem:
    problem_type: str
    prompt: str
    answer: str


_DEFAULT_VOCAB = (
    "queen", "dragon", "castle", "valley", "forest", "silver", "golden",
    "student", "teacher", "secret", "mirror", "garden", "window", "shadow",
    "bridge", "river", "lantern", "knight", "wizard", "island", "planet",
    "discovers", "imagines", "follows", "creates", "guards", "opens", "reads",
    "near", "inside", "above", "under", "the", "ancient", "magical", "bright",
)


def generate_bit_manipulation_problem(rng: random.Random, *, num_examples: int = 10) -> GeneratedProblem:
    """Generate an 8-bit input/output puzzle and query."""
    ops = ("I", "NOT", "XOR", "AND", "OR", "XNOR")
    rules: list[tuple[str, int, int]] = []
    for out_bit in range(8):
        op = rng.choice(ops)
        i = rng.randrange(8)
        j = (i + rng.randint(1, 7)) % 8
        rules.append((op, min(i, j), max(i, j)))

    def apply_rules(bits: list[int]) -> str:
        out: list[str] = []
        for op, i, j in rules:
            if op == "I":
                v = bits[i]
            elif op == "NOT":
                v = 1 - bits[i]
            elif op == "XOR":
                v = bits[i] ^ bits[j]
            elif op == "AND":
                v = bits[i] & bits[j]
            elif op == "OR":
                v = bits[i] | bits[j]
            else:
                v = 1 - (bits[i] ^ bits[j])
            out.append(str(v))
        return "".join(out)

    seen: set[str] = set()
    examples: list[str] = []
    while len(examples) < num_examples:
        bits = [rng.randint(0, 1) for _ in range(8)]
        inp = "".join(str(b) for b in bits)
        if inp in seen:
            continue
        seen.add(inp)
        examples.append(f"{inp} -> {apply_rules(bits)}")

    while True:
        qbits = [rng.randint(0, 1) for _ in range(8)]
        qstr = "".join(str(b) for b in qbits)
        if qstr not in seen:
            break
    answer = apply_rules(qbits)
    prompt = (
        "In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. "
        "The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, "
        "and possibly majority or choice functions.\n\n"
        "Here are some examples of input -> output:\n"
        + "\n".join(examples)
        + f"\n\nNow, determine the output for: {qstr}"
    )
    return GeneratedProblem("bit_manipulation", prompt, answer)


def generate_numeral_system_problem(rng: random.Random, *, num_examples: int = 4) -> GeneratedProblem:
    """Generate a small Roman-numeral conversion puzzle."""
    nums = rng.sample(range(1, 100), num_examples + 1)
    examples = [f"{n} -> {_to_roman(n)}" for n in nums[:-1]]
    query = nums[-1]
    prompt = (
        "In Alice's Wonderland, numbers are secretly converted into a different numeral system. "
        "Some examples are given below:\n"
        + "\n".join(examples)
        + f"\nNow, write the number {query} in the Wonderland numeral system."
    )
    return GeneratedProblem("numeral_system", prompt, _to_roman(query))


def generate_physics_gravity_problem(rng: random.Random, *, num_examples: int = 4) -> GeneratedProblem:
    """Generate a constant-gravity distance puzzle."""
    k = round(rng.uniform(2.0, 12.0), 3)
    times = [round(rng.uniform(1.0, 5.0), 2) for _ in range(num_examples + 1)]
    examples = [f"For t = {t}s, distance = {round(k * t * t, 3)} m" for t in times[:-1]]
    qt = times[-1]
    answer = f"{k * qt * qt:.3f}".rstrip("0").rstrip(".")
    prompt = (
        "In Alice's Wonderland, objects fall under a different gravity constant. "
        "Below are a few observations:\n"
        + "\n".join(examples)
        + f"\nNow, determine the falling distance for t = {qt}s"
    )
    return GeneratedProblem("physics_gravity", prompt, answer)


def generate_unit_conversion_problem(rng: random.Random, *, num_examples: int = 4) -> GeneratedProblem:
    """Generate a linear unit-scale puzzle."""
    factor = round(rng.uniform(1.5, 9.5), 3)
    vals = [round(rng.uniform(2.0, 40.0), 2) for _ in range(num_examples + 1)]
    examples = [f"{x} m becomes {round(x * factor, 3)}" for x in vals[:-1]]
    qx = vals[-1]
    answer = f"{qx * factor:.3f}".rstrip("0").rstrip(".")
    prompt = (
        "In Alice's Wonderland, measurements are converted using a secret scale factor. "
        "Here are some examples:\n"
        + "\n".join(examples)
        + f"\nNow, convert the following measurement: {qx} m"
    )
    return GeneratedProblem("unit_conversion", prompt, answer)


def generate_text_cipher_problem(rng: random.Random, *, num_examples: int = 5) -> GeneratedProblem:
    """Generate a word-level substitution-cipher puzzle."""
    alphabet = list("abcdefghijklmnopqrstuvwxyz")
    shuffled = list(alphabet)
    rng.shuffle(shuffled)
    p2c = dict(zip(alphabet, shuffled, strict=True))

    def encode_word(word: str) -> str:
        return "".join(p2c[ch] for ch in word)

    example_sentences: list[list[str]] = [
        rng.sample(_DEFAULT_VOCAB, 4) for _ in range(num_examples)
    ]
    covered_chars = {ch for sent in example_sentences for w in sent for ch in w}
    query_pool = [w for w in _DEFAULT_VOCAB if set(w) <= covered_chars]
    query_words = rng.sample(query_pool, min(3, len(query_pool)))

    examples = [
        f"{' '.join(encode_word(w) for w in sent)} -> {' '.join(sent)}"
        for sent in example_sentences
    ]
    query_cipher = " ".join(encode_word(w) for w in query_words)
    query_plain = " ".join(query_words)
    prompt = (
        "In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:\n"
        + "\n".join(examples)
        + f"\nNow, decrypt the following text: {query_cipher}"
    )
    return GeneratedProblem("text_cipher", prompt, query_plain)


def generate_equation_transformation_problem(
    rng: random.Random,
    *,
    pure_symbol: bool = False,
    num_examples: int = 4,
) -> GeneratedProblem:
    """Generate a numeric or pure-symbol equation puzzle."""
    op = rng.choice(("+", "-", "*", "/"))
    mode = rng.choice(("add", "mul", "sub"))

    def eval_pair(a: int, b: int) -> int:
        if mode == "add":
            return a + b
        if mode == "mul":
            return a * b
        return abs(a - b)

    pairs = [(rng.randint(10, 89), rng.randint(10, 89)) for _ in range(num_examples + 1)]
    if not pure_symbol:
        examples = [f"{a}{op}{b} = {eval_pair(a, b)}" for a, b in pairs[:-1]]
        qa, qb = pairs[-1]
        prompt = (
            "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
            "Below are a few examples:\n"
            + "\n".join(examples)
            + f"\nNow, determine the result for: {qa}{op}{qb}"
        )
        return GeneratedProblem("equation_transformation", prompt, str(eval_pair(qa, qb)))

    symbols = rng.sample(list("abcdefghij"), 10)
    digit_to_sym = {str(d): symbols[d] for d in range(10)}
    sym_op = rng.choice(("@", "#", "$", "%"))

    def encode_num(n: int) -> str:
        return "".join(digit_to_sym[ch] for ch in str(n))

    examples = [f"{encode_num(a)}{sym_op}{encode_num(b)} = {encode_num(eval_pair(a, b))}" for a, b in pairs[:-1]]
    qa, qb = pairs[-1]
    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n"
        + "\n".join(examples)
        + f"\nNow, determine the result for: {encode_num(qa)}{sym_op}{encode_num(qb)}"
    )
    return GeneratedProblem("equation_transformation", prompt, encode_num(eval_pair(qa, qb)))


def generate_problem(problem_type: str, *, seed: int = 0) -> GeneratedProblem:
    """Dispatch a seeded generator by task name."""
    rng = random.Random(seed)
    generators = {
        "bit_manipulation": generate_bit_manipulation_problem,
        "numeral_system": generate_numeral_system_problem,
        "physics_gravity": generate_physics_gravity_problem,
        "unit_conversion": generate_unit_conversion_problem,
        "text_cipher": generate_text_cipher_problem,
        "equation_transformation": generate_equation_transformation_problem,
        "equation_pure_symbol": lambda r: generate_equation_transformation_problem(r, pure_symbol=True),
    }
    if problem_type not in generators:
        raise ValueError(f"Unsupported problem_type: {problem_type}")
    return generators[problem_type](rng)

__all__ = [
    "GeneratedProblem",
    "generate_problem",
]
