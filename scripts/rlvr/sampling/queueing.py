"""Queue state, dynamic oversampling and durable per-answer records.

Only the coordinator mutates the queue.  Workers take a per-question lock before
re-reading the slot files, so a partially written group can be resumed without
duplicating answers.  Training groups are selected from completed questions in
preset order; when fewer than ``target_valid_groups`` groups have both success
and failure, the coordinator issues the next deterministic wave of prompts
(``ceil(oversample * needed)``) instead of accepting a partial update.
"""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import hashlib
import json
import math
from collections import Counter, deque
from scripts.rlvr.runtime import c, BANK, sha, read


def signature(data):
    """Canonical SHA-256 of a JSON-serialisable object (used for truth checks)."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def policy(root, step):
    """Resolve the policy directory for a step, or the frozen SFT S0 checkpoint."""
    return c.S0 if not step else root / f"checkpoints/policy-{step:03d}"


def identity(root, step):
    """Return the adapter hash after checking its manifest and base revision."""
    folder = policy(root, step)
    ck = read(folder / "checkpoint.json")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        assert sha(folder / name) == ck["files"][name]
    assert ck["revision"] == read(BANK / "manifest.json")["revision"]
    return ck["files"]["adapter_model.safetensors"]


def pool(name):
    """Load one frozen split and verify its recorded SHA-256."""
    path = BANK / (name + ".json")
    assert sha(path) == read(BANK / "manifest.json")[name]["sha"]
    return read(path)


def plan(root, step, phase, a, engine, cursor=0):
    """Resolve the output folder, prompt rows and immutable metadata for one phase."""
    training = phase == "sample"
    calib = phase == "calibrate"
    name = "train" if training or calib else "dev_256" if phase == "dev" else "probe"
    rows = ordered(dict(phase=phase, cursor=cursor, direction=a.direction))
    manifest = read(BANK / "manifest.json")
    group = a.group_size if training else 4 if phase in ("probe", "calibrate") else 1
    assert rows and manifest["config"] == sha(c.VAL / "generation_config.json")
    meta = dict(
        step=step,
        phase=phase,
        group=group,
        temperature=float(group > 1),
        policy=identity(root, step),
        revision=manifest["revision"],
        config=manifest["config"],
        pool_sha=manifest[name]["sha"],
        base_seed=a.seed,
        engine=engine,
        direction=a.direction,
        cursor=cursor,
        backend="vllm-0.32.0",
        max_length=8704,
    )
    if not training and a.balance_eval:
        meta["balance_eval"] = True
    if training:
        meta.update(
            sampling=a.sampling_order_mode, target=a.target_valid_groups, oversample=a.oversample_factor
        )
    if training:
        folder = root / f"rollouts/round-{step+1:03d}"
    else:
        name = "calibrate-" + engine["kv_cache_dtype"] if calib else phase
        folder = root / f"evaluations/policy-{step:03d}" / name
    if (folder / "queue.json").exists() and read(folder / "queue.json")["meta"] != meta:
        # A changed engine configuration must not reuse a partially sampled batch.
        folder = folder / "attempts" / signature(meta)
    return folder, rows, meta


def checked(folder, row, slot, meta):
    """Validate one answer file against its queue key and structural invariants."""
    path = folder / f"{row['order']}-{slot}.json"
    x = c.lookup(path)
    if x is None:
        return None
    assert x["key"] == c.key(row, slot, meta), path
    ids = x["ids"]
    assert len(ids) == x["length"] and 0 < len(ids) <= row["max_new_tokens"]
    assert ids[-1] in (1, 50, 106) or len(ids) == row["max_new_tokens"]
    assert x["truncated"] == (x["finish_reason"] == "length" or ids[-1] != 106)
    assert x["reward"] == c.reward(x["status"], x["final"], not x["truncated"], row["answer"])
    assert len(x["lp"]) == (len(ids) if meta["temperature"] else 0)
    assert all(math.isfinite(z) and z <= 1e-4 for z in x["lp"])
    assert x["checksum"] == signature({k: v for k, v in x.items() if k != "checksum"})
    return x


def outputs(folder, row, meta):
    """Read all group slots for one question."""
    assert signature(row["input_ids"]) == row["input_sha256"]
    return [checked(folder, row, j, meta) for j in range(meta["group"])]


def select(done, g, target, mode):
    """Select the first ``target`` mixed groups in the configured order."""
    chosen = []
    order = range(len(done)) if mode == "preset_order" else map(int, done)
    for i in order:
        if str(i) not in done:
            break
        if 0 < done[str(i)] < g:
            chosen.append(i)
            if len(chosen) == target:
                return chosen
    return []


class Coordinator:
    """Own queue metadata, issued prompts, completed groups and summaries."""

    def __init__(self, spec):
        self.folder, self.rows, self.meta = spec
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "queue.json"
        self.train = self.meta["phase"] == "sample"
        self.state = read(self.path) if self.path.exists() else dict(meta=self.meta, issued=0, done={})
        assert self.state["meta"] == self.meta
        self.done = self.state["done"]
        for i, n in self.done.items():
            assert sum(x["reward"] for x in outputs(self.folder, self.rows[int(i)], self.meta)) == n
        self.todo = deque(i for i in range(self.state["issued"]) if str(i) not in self.done)
        self.inflight = set()
        self.stop = False
        self.refresh()
        self.persist()

    def persist(self):
        c.write(self.path, self.state)

    def refresh(self):
        """Filter mixed-outcome groups using raw 0/1 rewards; length shaping is deferred to the trainer."""
        if self.train:
            m = self.meta
            chosen = select(self.done, m["group"], m["target"], m["sampling"])
            if chosen:
                assert self.state.setdefault("chosen", chosen) == chosen
                self.stop = True
        if len(self.done) == len(self.rows):
            self.stop = True

    def take(self):
        """Return (question_index, row) or None; training backfills mixed-group deficits while eval scans all rows."""
        if self.stop:
            return None
        if not self.todo:
            start = self.state["issued"]
            if start >= len(self.rows):
                return None
            # Extend in deterministic waves as soon as all existing slots are assigned.
            m = self.meta
            if self.train:
                needed = m["target"] - sum(0 < n < m["group"] for n in self.done.values())
                if needed <= 0:
                    return None
                size = math.ceil(m["oversample"] * needed)
            else:
                size = len(self.rows)
            end = min(start + size, len(self.rows))
            self.todo.extend(range(start, end))
            self.state["issued"] = end
            self.persist()
        index = self.todo.popleft()
        self.inflight.add(index)
        return index, self.rows[index]

    def finish(self, index):
        self.inflight.remove(index)
        group = outputs(self.folder, self.rows[index], self.meta)
        assert all(group) and str(index) not in self.done
        self.done[str(index)] = sum(x["reward"] for x in group)
        self.refresh()
        self.persist()

    def summary(self):
        assert self.stop
        chosen = self.state.get("chosen", [])
        if self.train and len(chosen) != self.meta["target"]:
            raise RuntimeError("pool exhausted, refusing a partial update")
        counts = Counter(self.done.values())
        valid = valid_uncut = hits = trunc = tokens = 0
        hard = []
        for i, h in self.done.items():
            row = self.rows[int(i)]
            if h == 0:
                hard.append(row["sample_id"])
            for x in outputs(self.folder, row, self.meta):
                hits += x["reward"]
                trunc += int(x["truncated"])
                tokens += x["length"]
                formatted = x["status"] == "VALID" and x["ids"][-1] == 106
                valid += int(formatted)
                valid_uncut += int(formatted and not x["truncated"])
        g = self.meta["group"]
        n = g * len(self.done)
        res = dict(
            cursor=self.meta["cursor"],
            issued=self.state["issued"],
            completed=len(self.done),
            chosen=chosen,
            hits=hits,
            truncated=trunc,
            generated=tokens,
            format_valid_rate=valid / n,
            truncation_rate=trunc / n,
            non_truncated_format_valid_rate=valid_uncut / max(1, n - trunc),
            histogram=[counts[i] for i in range(g + 1)],
            all_wrong=hard,
            # Unused speculative suffix becomes eligible under the NEW policy.
            consumed=max(chosen) + 1
            if self.train and self.meta["sampling"] == "preset_order"
            else self.state["issued"],
        )
        c.write(self.folder / "summary.json", res)
        return res


def records(folder, rows, meta, indices):
    """Expand selected questions into per-response training records."""
    items = []
    for i in indices:
        r = rows[i]
        for x in outputs(folder, r, meta):
            assert x
            items.append(dict(x, prompt=r["input_ids"], index=len(items), budget=r["max_new_tokens"]))
    return items


def ordered(meta):
    """Return the frozen prompt order for a phase and cursor."""
    phase = meta["phase"]
    name = "train" if phase in ("sample", "calibrate") else "dev_256" if phase == "dev" else "probe"
    rows = pool(name)
    if phase == "calibrate":
        return [dict(r, max_new_tokens=min(512, r["max_new_tokens"])) for r in rows[:4]]
    if meta.get("direction", "forward") != "forward":
        raise ValueError("Only forward traversal is supported")
    return rows[meta["cursor"] :] if phase == "sample" else rows

__all__ = [
    "Coordinator",
    "checked",
    "identity",
    "ordered",
    "outputs",
    "plan",
    "policy",
    "pool",
    "records",
    "select",
    "signature",
]
