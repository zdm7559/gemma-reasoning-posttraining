"""Read-only likelihood replay. Never generate, backpropagate, or change a policy."""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.rlvr.bank import rollout_path

from scripts.rlvr.runtime import RUNS, TRAIN_IDS, c, read, torchrun, monitored


def check_shapes(model, items, a, context, suppress, folder, torch, alg):
    batch = alg.split_batch(items, a, 0, 0)[0]
    shard = alg.distribute([x for x in batch if x["loss_mask"]], len(TRAIN_IDS), a.snake)[c.GPU]
    local = []
    for x in shard:
        with torch.no_grad(), context():
            single = alg.forward_tokens(model, [x], suppress, a.chunk_size)[0].float().cpu()
        with context():
            new = alg.forward_tokens(model, [x], suppress, a.chunk_size)[0].detach().float().cpu()
        stats = dict(index=x["index"], tokens=len(new))
        for name, ref in (("batched", x["old_logp"]), ("singleton", single)):
            ratio = (new - ref).exp()
            stats[name] = int(((ratio < 1 - a.clip_ratio_low) | (ratio > 1 + a.clip_ratio_high)).sum())
            stats[name + "_abs_sum"] = float((ratio - 1).abs().sum())
        local.append(stats)
    rows = [r for shard in alg.gather(local) for r in shard]
    n = sum(r["tokens"] for r in rows)
    if c.GPU == 0:
        m = read(folder.parents[1] / "checkpoints/policy-001/checkpoint.json")["metrics"][0]
        assert n == m["global_valid_tokens"]
        c.write(
            folder / "alignment.json",
            dict(
                tokens=n,
                rows=rows,
                batched=sum(r["batched"] for r in rows) / n,
                singleton=sum(r["singleton"] for r in rows) / n,
            ),
        )


def main():
    root = RUNS / "dry"
    legacy = root.parent / "legacy/rollouts/round-001"
    current = rollout_path(root, read(root / "checkpoints/policy-001/checkpoint.json")["sampling"])
    assert read(root / "logs/status.json")["phase"] == "complete"
    c.setup()
    _guard = c.lock(RUNS / ".gpu-job")
    if not (legacy / "tis.json").exists() or not (current / "alignment.json").exists():
        with monitored(root):
            torchrun("trainer.py", [root, 0, "legacy_tis", legacy, current], root)
    print(read(legacy / "tis.json"), read(current / "alignment.json"))


if __name__ == "__main__":
    main()

__all__ = [
    "check_shapes",
    "main",
]
