"""One torchrun invocation per optimizer round or evaluation pass.

Each training invocation:
1. loads the frozen base + current PEFT adapter from the parent checkpoint;
2. optionally recomputes ``old_logp`` for all selected responses with the
   training engine and builds TIS weights;
3. splits responses into mini-batches, checks format/truncation flame-out
   gates, and performs token-level updates;
4. saves a verified adapter + optimizer state atomically.

If FP8 KV sampling drifts past the TIS calibration bounds, the trainer returns
*without* an optimizer step so ``run.py`` can reload the engine with ``auto`` KV
and resample.  This is why a failed update is detected by the coordinator
through drift, not by silently accepting a shifted policy.
"""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import os
import sys
import math
import json
import traceback
from contextlib import contextmanager
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
from scripts.rlvr.runtime import TRAIN_IDS, c, sha, read, append
from scripts.rlvr.sampling.queueing import policy, identity, records
from scripts.rlvr.timing import timed
from scripts.rlvr.options import compatible_config


def load_model(root, step, a, training):
    """Load the frozen base, attach the current trainable adapter and verify shapes/weights."""
    import train_full as full
    from peft import PeftModel
    from safetensors import safe_open

    smoke = full.trial.smoke_runtime()
    smoke.runtime()
    parent = policy(root, step)
    base, targets, *_ = smoke.load_base(full.SNAPSHOT)
    base.requires_grad_(False)
    base.name_or_path = full.MODEL
    model = PeftModel.from_pretrained(base, parent, is_trainable=True, local_files_only=True)
    full.trial.set_model_train_options(model)
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    smoke.verify_cuda_placement(model)
    shapes = smoke.adapter_shapes(model, targets, trainable=True)
    named = {k: v for k, v in model.named_parameters() if v.requires_grad}
    assert sum(x.numel() for x in named.values()) == 131137536
    with safe_open(parent / full.WEIGHT, framework="pt") as f:
        for name, v in named.items():
            assert torch.equal(v.detach().cpu(), f.get_tensor(name.replace(".default.weight", ".weight")))
    opt = None
    if training:
        opt = smoke.bnb.optim.AdamW8bit(
            named.values(), lr=a.lr, betas=(a.adam_beta1, a.adam_beta2), weight_decay=a.weight_decay
        )
        if step:
            path = parent / "optimizer.pt"
            assert sha(path) == read(parent / "checkpoint.json")["files"]["optimizer.pt"]
            data = torch.load(path, map_location="cpu", weights_only=False)
            assert data["names"] == list(named)
            opt.load_state_dict(data["optimizer"])
            full.trial.optimizer_matches(torch, opt, data["optimizer"])

    @contextmanager
    def context():
        with smoke.attention_context(), torch.autocast("cuda", dtype=torch.bfloat16):
            yield

    return model, opt, context, shapes, named


def dataset(folder, a):
    """Read one queue folder, apply its selected group indices and validate group reward structure."""
    q = read(folder / "queue.json")
    meta = q["meta"]
    from scripts.rlvr.sampling.queueing import ordered

    rows = ordered(meta)
    summary = read(folder / "summary.json")
    chosen = summary["chosen"] if meta["phase"] == "sample" else range(len(rows))
    items = records(folder, rows, meta, chosen)
    if meta["phase"] == "sample":
        assert len(items) == a.group_size * a.target_valid_groups
        for i in range(0, len(items), a.group_size):
            group = items[i : i + a.group_size]
            assert 0 < sum(x["reward"] for x in group) < a.group_size
            alg.targets(group, group[0]["budget"], a)
    return items


def kill(root, reason, **kw):
    """Write the halt marker on rank 0, then fail every rank with the same reason."""
    if c.GPU == 0:
        print("KILL SWITCH", reason, kw, flush=True)
        c.write(root / "halt.json", dict(reason=reason, **kw))
    raise FloatingPointError(reason)


def check_truncation(root, step, summary, prev, a):
    """Update truncation streaks and trip the halt gate when a run is persistently cut.

    A rate above ``trunc_kill_threshold`` for ``trunc_patience`` rounds or two
    fully truncated rounds stops training.  Warn-only rounds still record an
    event so long-run diagnostics are not lost."""
    rate = summary["truncation_rate"]
    streak = prev.get("trunc_streak", 0) + 1 if rate > a.trunc_kill_threshold else 0
    full = prev.get("full_trunc_streak", 0) + 1 if rate == 1.0 else 0
    event = dict(round=step + 1, truncation_rate=rate, trunc_streak=streak, full_trunc_streak=full)
    if rate > a.trunc_warn_threshold and c.GPU == 0:
        print("WARNING high truncation_rate", event, flush=True)
        append(root / "logs/truncation_warnings.jsonl", event)
    if full >= 2:
        kill(root, "two fully truncated rounds", **event)
    if streak >= a.trunc_patience:
        kill(root, "high truncation_rate", **event)
    return streak, full


def check_format(root, step, summary, streak, a):
    """Gate on the non-truncated format-valid rate.

    Fully truncated rounds are skipped because there is no eligible sample to
    judge.  Uses ``format_threshold`` and ``patience``; the state is carried in
    the checkpoint and reset when the denominator changes."""
    if summary["truncation_rate"] == 1.0:
        return streak  # No eligible answers. Skip this observation.
    rate = summary["non_truncated_format_valid_rate"]
    streak = streak + 1 if rate < a.format_threshold else 0
    if streak >= a.patience:
        kill(root, "low non_truncated_format_valid_rate", round=step + 1, rate=rate, streak=streak)
    return streak


def save(root, step, model, opt, shapes, named, rec):
    """Atomically save the PEFT adapter, optimizer state and checkpoint metadata."""
    import train_full as full

    dest = policy(root, step + 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    assert not dest.exists()
    with TemporaryDirectory(dir=root, prefix=".staging-") as tmp:
        stage = Path(tmp) / "adapter"
        model.save_pretrained(stage, safe_serialization=True, save_embedding_layers=False)
        (stage / "README.md").unlink(missing_ok=True)
        full.verify_adapter(stage, shapes)
        torch.save(dict(optimizer=opt.state_dict(), names=list(named)), stage / "optimizer.pt")
        files = {k: sha(stage / k) for k in (full.WEIGHT, full.CONFIG, "optimizer.pt")}
        assert files[full.WEIGHT] != rec["parent"]
        c.write(
            stage / "checkpoint.json",
            dict(
                rec,
                files=files,
                model=full.MODEL,
                revision=full.REVISION,
                global_step=rec["updates"],
                saved_at=full.NOW(),
            ),
        )
        for path in stage.iterdir():
            with path.open("rb") as f:
                os.fsync(f.fileno())
        stage.rename(dest)


def pin_trial(model, opt, context, items, suppress, a):
    """Time actual pinned D2H/H2D for every parameter and optimizer tensor, on all four cards."""
    values = list(model.parameters()) + list(model.buffers())
    for state in opt.state.values():
        values.extend(v for v in state.values() if isinstance(v, torch.Tensor))
    seen = set()
    tensors = []
    for t in values:
        if t.is_cuda and t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            tensors.append(t)
    size = sum(t.numel() * t.element_size() for t in tensors)
    mem = dict(
        (l.split()[0][:-1], int(l.split()[1]) * 1024)
        for l in Path("/proc/meminfo").read_text().splitlines()[:4]
    )
    if mem["MemTotal"] < 64 * 2**30 or mem["MemAvailable"] < size * len(TRAIN_IDS) + 32 * 2**30:
        return dict(
            enabled=False, reason="insufficient MemAvailable for pinned replicas with headroom", size=size
        )
    timing = {"size": size}
    with torch.no_grad():
        with timed(timing, "pin_d2h_sec", torch.cuda.synchronize):
            copies = [
                torch.empty_like(t, device="cpu", pin_memory=True).copy_(t, non_blocking=True)
                for t in tensors
            ]
        with timed(timing, "h2d_sec", torch.cuda.synchronize):
            for t, b in zip(tensors, copies, strict=True):
                t.copy_(b, non_blocking=True)
        assert all(torch.equal(b, t.cpu()) for b, t in zip(copies, tensors, strict=True))
    timing.update(
        enabled=False,
        reason="copy validated only; process exit releases pinned storage and NF4 quant_state",
    )
    return timing


def evaluate(model, items, suppress, a, context, folder, entropy):
    """Score old-policy log-probabilities (or condition entropy) for evaluation folders."""
    alg.freeze_old(model, items, suppress, a, context, entropy=entropy)
    metrics = alg.entropy_metrics([x["entropy"] for x in items]) if entropy else alg.tis_metrics(items, a)
    if c.GPU == 0:
        print(metrics, flush=True)
        c.write(folder / ("entropy.json" if entropy else "tis.json"), metrics)


def run(root, step, task, folders):
    """Execute one round/task inside a ready torchrun process group."""
    import hashlib
    from torch.nn.parallel import DistributedDataParallel as DDP

    a = SimpleNamespace(**compatible_config(read(root / "configs/config.json")))
    if (root / "configs/training_memory.json").exists():
        override = read(root / "configs/training_memory.json")
        a.chunk_size = min(a.chunk_size, override["chunk_size"])
        a.old_logp_batch_size = min(a.old_logp_batch_size, override["old_logp_batch_size"])
    torch.manual_seed(a.seed + step)
    timings = {}
    training = task == "train"
    parent = identity(root, step)
    suppress = read(c.VAL / "generation_config.json")["generation_config"]["suppress_tokens"]
    with timed(timings, "train_load_sec", torch.cuda.synchronize):
        model, opt, context, shapes, named = load_model(root, step, a, training)
        if training:
            ddp = DDP(
                alg.Objective(model, suppress, a),
                device_ids=[0],
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
            )
        dist.barrier()
    if task == "legacy_tis":
        from scripts.rlvr.sampling.queueing import pool

        assert step == 0
        folder = folders[0]
        meta = read(folder / "queue.json")["meta"]
        assert meta["policy"] == parent and meta["arm"] == "legacy-profile"
        raw = pool("train")[1039:]
        items = []
        for i in read(folder / "summary.json")["chosen"]:
            row = raw[i]
            for j in range(4):
                x = c.result(folder / f"{row['order']}-{j}.json", row, j, meta)
                items.append(dict(x, prompt=row["input_ids"], index=len(items)))
        assert len(items) == 64
        if not (folder / "tis.json").exists():
            evaluate(model, items, suppress, a, context, folder, False)
        if len(folders) > 1:
            from scripts.rlvr.analysis.replay import check_shapes

            current = folders[1]
            assert read(current / "queue.json")["meta"]["policy"] == parent
            batch = dataset(current, a)
            alg.freeze_old(model, batch, suppress, a, context)
            check_shapes(model, batch, a, context, suppress, current, torch, alg)
        return
    if not training:
        for folder in folders:
            assert read(folder / "queue.json")["meta"]["policy"] == parent
            evaluate(model, dataset(folder, a), suppress, a, context, folder, task == "entropy")
        return
    prev = read(policy(root, step) / "checkpoint.json") if step else {}
    updates = prev.get("updates", 0)
    cursor = prev.get("cursor", a.start_cursor)
    clip_streak = prev.get("clip_streak", 0)
    trunc_streak = full_trunc_streak = 0
    # A streak computed with the old denominator cannot be carried into the new gate.
    format_streak = prev.get("format_streak", 0)
    if prev.get("metrics") and "non_truncated_format_valid_rate" not in prev["metrics"][-1]:
        format_streak = 0
    folder = folders[0]
    summary = read(folder / "summary.json")
    assert summary["cursor"] == cursor
    rate = summary.get("format_valid_rate")
    meta = read(folder / "queue.json")["meta"]
    assert meta["policy"] == parent
    # Freeze the training-engine probability for this round.  The difference
    # from the sampler's stored lp is handled by TIS, not by an extra KL term.
    items = dataset(folder, a)
    with timed(timings, "old_logp_forward_sec", torch.cuda.synchronize):
        try:
            alg.freeze_old(model, items, suppress, a, context)
        except FloatingPointError as exc:
            kill(root, str(exc), round=step + 1, phase="old_logp")
        dist.barrier()
    tis = alg.tis_metrics(items, a)
    if c.GPU == 0:
        c.write(folder / "tis.json", tis)
    dist.barrier()
    if meta["engine"]["kv_cache_dtype"] == "fp8":
        from scripts.rlvr.evaluation.checks import drift

        # A drifted FP8 run must not update the policy: return before any
        # optimizer step and let the coordinator fall back to auto KV.
        if drift(read(root / "configs/auto_tis.json"), tis, a):
            print("FP8 drift; no optimizer step", tis)
            return
    trunc_streak, full_trunc_streak = check_truncation(root, step, summary, prev, a)
    format_streak = check_format(root, step, summary, format_streak, a)
    from scripts.rlvr.protection import Guard

    guard = Guard(root, f"train-{step}", a.gpu_limit_mib, a.min_free_mib, record=c.GPU == 0, devices=TRAIN_IDS)
    logs = []
    model.train()
    with timed(timings, "train_backward_step_sec", torch.cuda.synchronize):
        for epoch in range(a.ppo_epochs):
            for m, batch in enumerate(alg.split_batch(items, a, epoch, step)):
                lr = alg.learning_rate(a, updates + 1)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
                metrics = dict(
                    round=step + 1,
                    epoch=epoch,
                    mini_batch=m + 1,
                    optimizer_step=updates + 1,
                    lr=lr,
                    format_valid_rate=rate,
                    truncation_rate=summary.get("truncation_rate"),
                    non_truncated_format_valid_rate=summary.get("non_truncated_format_valid_rate"),
                    **alg.masses(batch),
                )
                metrics.update(alg.tis_metrics(batch, a))
                try:
                    metrics.update(alg.backward(ddp, batch, a, context))
                except FloatingPointError as e:
                    kill(root, str(e), snapshot=metrics)
                gpu_memory = alg.gather(torch.cuda.mem_get_info())
                guard.check(
                    [(total - free) // (2**20) for free, total in gpu_memory],
                    [free // (2**20) for free, _ in gpu_memory],
                )
                grad = torch.nn.utils.clip_grad_norm_(list(named.values()), 1.0)
                if not torch.isfinite(grad):
                    kill(root, "non-finite gradient", snapshot=metrics, grad=str(grad))
                metrics["pre_clip_grad_norm"] = float(grad)
                frac = metrics["clip_frac_low"] + metrics["clip_frac_high"]
                clip_streak = clip_streak + 1 if frac > a.clip_threshold else 0
                if clip_streak >= a.patience:
                    kill(root, "clip threshold", snapshot=metrics, streak=clip_streak)
                with torch.no_grad():
                    before = [p.detach().clone() for p in named.values()]
                    opt.step()
                    updates += 1
                    delta = sum(
                        (p - b).float().square().sum() for p, b in zip(named.values(), before, strict=True)
                    )
                    denom = sum(b.float().square().sum() for b in before)
                    rel = float((delta / denom).sqrt())
                    del before
                if not math.isfinite(rel):
                    kill(root, "nonfinite parameter update", snapshot=metrics)
                metrics["rel_param_update"] = rel
                logs.append(metrics)
                if c.GPU == 0:
                    append(root / "logs/steps.jsonl", metrics)
                    print(json.dumps(metrics), flush=True)
                dist.barrier()
        opt.zero_grad(set_to_none=True)
        assert {int(opt.state[v]["step"]) for v in named.values()} == {updates}
    with timed(timings, "save_ckpt_sec", torch.cuda.synchronize):
        h = hashlib.sha256()
        for p in named.values():
            h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        assert len(set(alg.gather(h.hexdigest()))) == 1
        peak = alg.gather(torch.cuda.max_memory_reserved() / 2**20)
        if max(peak) > a.gpu_limit_mib and c.GPU == 0:
            append(root / "logs/memory_events.jsonl", dict(event="training_reserved_warning", peak=peak))
            print("VRAM warning, continue", peak, flush=True)
        if c.GPU == 0:
            rec = dict(
                round=step + 1,
                updates=updates,
                cursor=cursor + summary["consumed"],
                parent=parent,
                sampling=str(folder.relative_to(root / "rollouts")),
                format_streak=format_streak,
                trunc_streak=trunc_streak,
                full_trunc_streak=full_trunc_streak,
                clip_streak=clip_streak,
                metrics=logs,
                peak_reserved_mib=peak,
                config_sha=sha(root / "configs/config.json"),
            )
            save(root, step, model, opt, shapes, named, rec)
        dist.barrier()
    timings["rank"] = c.GPU
    ranks = alg.gather(timings)
    if c.GPU == 0:
        c.write(folder / "train.json", ranks)
    if a.pinned_offload and step == 0:
        try:
            trial = pin_trial(model, opt, context, items, suppress, a)
        except Exception:
            trial = dict(enabled=False, traceback=traceback.format_exc())
        trials = alg.gather(trial)
        if c.GPU == 0:
            c.write(folder / "pinned.json", trials)


if __name__ == "__main__":
    c.setup()
    assert int(os.environ.pop("LOCAL_RANK")) == int(os.environ["RANK"]) == c.GPU
    assert int(os.environ["WORLD_SIZE"]) == len(TRAIN_IDS)
    sys.path.insert(0, str(c.SFT_SCRIPTS))
    import torch
    import torch.distributed as dist
    from scripts.rlvr.training import objective as alg

    torch.cuda.set_device(0)
    assert str(torch.cuda.get_device_properties(0).uuid) == c.UUID[4:]
    dist.init_process_group("nccl")
    try:
        run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], list(map(Path, sys.argv[4:])))
    finally:
        dist.destroy_process_group()

__all__ = [
    "check_format",
    "check_truncation",
    "dataset",
    "evaluate",
    "kill",
    "load_model",
    "run",
    "save",
]
