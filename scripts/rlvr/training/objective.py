"""Token-level RLVR objective, TIS correction and PPO clipping.

The real policy lives in SFT ``train_full`` (PEFT LoRA over an NF4 base); this
module contains the differentiable head, reward shaping and the DDP-safe loss
denominator.  It deliberately has no vLLM dependency so the CPU tests can check
the exact gradient math with a tiny torch model.

Loss convention (per mini-batch):
    for each response i, new log-probabilities are recomputed under the current
    LoRA weights; the behaviour log-probabilities were stored by the vLLM
    sampler.  TIS corrects train/sample engine mismatch with a stopped-gradient
    weight in ``[tis_min, tis_max]``.  The PPO ratio is clipped asymmetrically
    against ``old_logp``.  Every token in a response gets the same advantage,
    but all responses contribute by token count across the *global* batch:
    ``backward`` multiplies each response's mean loss by
    ``world_size * response_tokens / global_tokens`` before DDP's own average.
"""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import math
import random
import statistics
from contextlib import nullcontext
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint


def targets(group, budget, a):
    """Compute group-relative advantages and loss masks for one sampled group.

    ``cut`` marks a response that hit the length limit or did not end at the
    turn-end token (106).  With ``overlong_mode="filter"`` cut responses are
    excluded from the loss; ``"soft"`` instead subtracts a linear penalty over
    the last ``overlong_buffer_len`` tokens, with the maximum penalty fixed by
    ``overlong_penalty_factor``.  Advantages subtract the group mean and,
    optionally, divide by the population standard deviation.  All inputs are
    modified in place and returned for the callers."""
    rewards = []
    for x in group:
        cut = x.get("finish_reason") == "length" or x["ids"][-1] != 106
        x["cut"] = cut
        x["loss_mask"] = int(not (cut and a.overlong_mode == "filter"))
        r = 0.0 if cut else float(x["reward"])
        # Apply linear penalty once a response enters the tail buffer, including normally finished long responses.
        if a.overlong_mode == "soft":
            buffer = min(budget, a.overlong_buffer_len)
            fraction = max(0.0, min(1.0, (len(x["ids"]) - budget + buffer) / buffer))
            r -= a.overlong_penalty_factor * fraction
        rewards.append(r)
    mean = statistics.mean(rewards)
    sd = statistics.pstdev(rewards) if a.advantage_norm == "pstdev" else 1.0
    for x, r in zip(group, rewards, strict=True):
        x["adv"] = (r - mean) / (sd or 1.0)
        x["shaped_reward"] = r
    return group


def learning_rate(a, step):
    """Linearly warm up for ``warmup_steps``, then hold or cosine decay."""
    total = a.rounds * a.ppo_epochs * a.num_mini_batches
    if step <= a.warmup_steps:
        return a.lr * step / a.warmup_steps
    if a.lr_scheduler == "cosine":
        return (
            a.lr
            * 0.5
            * (1 + math.cos(math.pi * (step - a.warmup_steps - 1) / max(1, total - a.warmup_steps)))
        )
    return a.lr


def distribute(items, world, snake=True):
    """Shard responses across DDP ranks by descending length.

    Snake assignment balances total prompt+response tokens while keeping long
    sequences from piling onto one rank.  The caller normalises by the global
    token count, so this function only decides placement, never weighting."""
    shards = [[] for _ in range(world)]
    loads = [0] * world
    for i, x in enumerate(sorted(items, key=lambda x: -len(x["ids"]))):
        k = i % world
        rank = (world - 1 - k if (i // world) % 2 else k) if snake else loads.index(min(loads))
        shards[rank].append(x)
        loads[rank] += len(x["prompt"]) + len(x["ids"])
    return shards


def split_batch(items, a, epoch, round_id):
    # Each mini-batch receives valid responses even at 75% filtering.
    """Split filtered responses into mini-batches, stratified by mask.

    Filtering can leave fewer valid responses than mini-batches; the first
    pass places valid responses round-robin, the second appends filtered ones,
    so every mini-batch has at least one gradient-bearing response."""
    rng = random.Random(a.seed + 100 * round_id + epoch)
    n = a.num_mini_batches
    out = [[] for _ in range(n)]
    for mask in (1, 0):
        subset = [x for x in items if x["loss_mask"] == mask]
        rng.shuffle(subset)
        for x in subset:
            min(out, key=len).append(x)
    if any(not any(x["loss_mask"] for x in b) for b in out):
        raise ValueError("not enough unmasked responses for requested mini-batches")
    return out


def projection(base, h, y, suppress, entropy=False):
    """Project hidden states to next-token log-probabilities (or entropy).

    Applies the model final-logit soft-capping before log-softmax, masks
    suppressed token ids to ``-inf``, and gathers the target token ids.  Shape
    is ``[tokens, hidden] -> [tokens]``."""
    z = base.get_output_embeddings()(h)
    cap = base.config.get_text_config().final_logit_softcapping
    if cap is not None:
        z = torch.tanh(z / cap) * cap
    fp = z.float()
    fp[:, suppress] = -torch.inf
    if entropy:
        return torch.special.entr(fp.softmax(-1)).sum(-1)
    return fp.log_softmax(-1).gather(1, y[:, None]).squeeze(1)


def forward_tokens(model, batch, suppress, chunk, entropy=False):
    """Score responses with one padded base-model forward per chunk.

    Prompt tokens are retained so the causal model sees the question; only
    hidden states from ``prompt_len - 1`` onward predict response tokens.  The
    projection over the vocabulary is gradient-checkpointed in ``chunk`` token
    slices to keep activation memory bounded on 24 GB cards."""
    base = model.get_base_model()
    device = next(model.parameters()).device
    seq = [x["prompt"] + x["ids"][:-1] for x in batch]
    width = max(map(len, seq))
    assert width < 8704 and all(x["prompt"] and x["ids"] for x in batch)
    ids = torch.tensor([s + [0] * (width - len(s)) for s in seq], device=device)
    mask = (
        torch.arange(width, device=device)[None, :]
        < torch.tensor(list(map(len, seq)), device=device)[:, None]
    )
    hidden = base.model(
        input_ids=ids, attention_mask=mask.long(), use_cache=False, return_dict=True
    ).last_hidden_state

    def project(h, y):
        return projection(base, h, y, suppress, entropy)

    out = []
    for i, x in enumerate(batch):
        acts = hidden[i, len(x["prompt"]) - 1 : len(seq[i])]
        targets = torch.tensor(x["ids"], device=device)
        parts = []
        for h, y in zip(acts.split(chunk), targets.split(chunk), strict=True):
            parts.append(
                checkpoint(project, h, y, use_reentrant=False) if torch.is_grad_enabled() else project(h, y)
            )
        out.append(torch.cat(parts))
    return out


def frozen_weights(old, behavior, a):
    """Build stopped-gradient TIS weights from train/sample log-prob deltas.

    ``old`` is the training-engine policy log-probability and ``behavior`` is
    the sampler log-probability recorded with each token.  Their difference is
    clamped to ``[log(tis_min), log(tis_max)]`` before exponentiation."""
    delta = old.detach().float() - behavior.float()
    weights = delta.clamp(min=math.log(a.tis_min), max=math.log(a.tis_max)).exp().detach()
    return delta, weights


def clipped(new, old, weights, adv, a):
    """PPO clipped surrogate with asymmetric bounds and TIS weighting.

    Returns the per-token loss and five detached diagnostics (low/high clip
    counts, the approximate KL ``expm1(diff)-diff``, absolute ratio shift and
    active-clip count).  The final reduction happens in ``backward``."""
    diff = new.float() - old.detach().float()
    ratio = diff.exp()
    surr1 = ratio * adv
    surr2 = ratio.clamp(1 - a.clip_ratio_low, 1 + a.clip_ratio_high) * adv
    loss = -weights.detach() * torch.minimum(surr1, surr2)
    with torch.no_grad():
        r = ratio.detach()
        stats = torch.stack(
            [
                (r < 1 - a.clip_ratio_low).sum(),
                (r > 1 + a.clip_ratio_high).sum(),
                (torch.expm1(diff) - diff).sum(),
                (r - 1).abs().sum(),
                (surr2 < surr1).sum(),
            ]
        )
    return loss, stats


class Objective(torch.nn.Module):
    """DDP-compatible wrapper around the differentiable policy head.

    ``forward`` receives either one response item or ``None`` for an empty
    local shard.  The empty path returns a zero scalar that still touches a
    trainable parameter, so DDP's final bucket all-reduce cannot hang.
    """

    def __init__(self, model, suppress, a):
        super().__init__()
        self.model, self.suppress, self.a = model, suppress, a
        self._ddp_params_and_buffers_to_ignore = [
            k for k, p in self.named_parameters() if not p.requires_grad
        ]

    def forward(self, x):
        if x is None:
            # Empty local shard must still participate in the final all-reduce.
            zero = sum(p.view(-1)[0] * 0.0 for p in self.parameters() if p.requires_grad)
            return zero, zero.new_zeros(5)
        new = forward_tokens(self.model, [x], self.suppress, self.a.chunk_size)[0]
        loss, stats = clipped(new, x["old_logp"].to(new.device), x["tis"].to(new.device), x["adv"], self.a)
        return loss.sum(), stats


def gather(obj):
    """All-gather arbitrary Python objects over the default process group."""
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, obj)
    return result


@torch.no_grad()
def freeze_old(model, items, suppress, a, context, entropy=False):
    """Recompute current-policy log-probabilities and TIS weights before an update.

    At round start training and sampling should share the same adapter, so this
    is the training-engine probability used as ``old_logp``.  Responses are
    distributed across ranks, scored in memory-bounded chunks and merged.  If
    a chunk OOMs, the batch size falls back to one and the loop retries."""
    model.eval()
    gc = model.is_gradient_checkpointing
    if gc:
        model.gradient_checkpointing_disable()
    local = distribute(items, dist.get_world_size(), a.snake)[dist.get_rank()]
    result = {}
    limit = a.old_logp_batch_size
    try:
        while local:
            n = min(len(local), limit)
            while (
                n > 1
                and n * max(len(x["prompt"]) + len(x["ids"]) for x in local[:n]) > a.old_logp_batch_tokens
            ):
                n -= 1
            batch = local[:n]
            try:
                with context():
                    vectors = forward_tokens(model, batch, suppress, a.chunk_size, entropy)
            except torch.cuda.OutOfMemoryError:
                if n == 1:
                    raise
                import traceback

                traceback.print_exc()
                limit = 1
                torch.cuda.empty_cache()
                continue
            for x, v in zip(batch, vectors, strict=True):
                assert v.ndim == 1 and v.numel() == len(x["ids"])
                result[x["index"]] = v.float().contiguous().cpu()
            del local[:n]
    finally:
        if gc:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    merged = {k: v for group in gather(result) for k, v in group.items()}
    assert len(merged) == len(items)
    for x in items:
        value = merged[x["index"]]
        if not torch.isfinite(value).all():
            raise FloatingPointError("nonfinite probability or entropy")
        if entropy:
            x["entropy"] = value
        else:
            x["old_logp"] = value
            _, x["tis"] = frozen_weights(value, torch.tensor(x["lp"]), a)


def tis_metrics(items, a):
    """Summarise training-versus-sampling log-probability drift for a batch."""
    d = torch.cat([x["old_logp"] - torch.tensor(x["lp"], dtype=torch.float32) for x in items])
    low = (d < math.log(a.tis_min)).float().mean().item()
    high = (d > math.log(a.tis_max)).float().mean().item()
    return dict(
        tis_abs_delta_mean=d.abs().mean().item(),
        tis_abs_delta_p99=d.abs().quantile(0.99).item(),
        tis_clamped_low_frac=low,
        tis_clamped_high_frac=high,
        tis_clamped_frac=low + high,
    )


def masses(batch):
    """Measure positive/negative advantage token mass and filtered tokens.

    The ratio is diagnostic only: it shows whether filtering a group leaves
    more negative or positive advantage tokens, not the actual gradient norm."""
    valid = [x for x in batch if x["loss_mask"]]
    pos = sum(len(x["ids"]) * max(0, x["adv"]) for x in valid)
    neg = sum(len(x["ids"]) * max(0, -x["adv"]) for x in valid)
    all_tokens = sum(len(x["ids"]) for x in batch)
    masked = sum(len(x["ids"]) for x in batch if not x["loss_mask"])
    return dict(
        pos_adv_token_mass=pos,
        neg_adv_token_mass=neg,
        neg_pos_mass_ratio=neg / pos if pos else None,
        truncated_filtered_count=len(batch) - len(valid),
        filtered_tokens=masked,
        filtered_token_frac=masked / all_tokens,
    )


def backward(ddp, batch, a, context):
    """Run one DDP mini-batch update and return normalised diagnostics.

    The global valid-token count is all-reduced first.  Each response loss is
    multiplied by ``world_size * response_tokens / global_tokens`` so that
    after DDP averages gradients the result equals the token-level mean over
    the global batch.  Rank-local empty shards still call ``ddp(None)`` to
    participate in the final gradient all-reduce."""
    world = dist.get_world_size()
    valid = [x for x in batch if x["loss_mask"]]
    shard = distribute(valid, world, a.snake)[dist.get_rank()]
    device = next(ddp.parameters()).device
    count = torch.tensor(sum(len(x["ids"]) for x in shard), device=device, dtype=torch.long)
    dist.all_reduce(count)
    total = int(count)
    assert total == sum(len(x["ids"]) for x in valid) > 0
    stats = torch.zeros(6, dtype=torch.float64, device=device)
    for i, x in enumerate(shard or [None]):
        with ddp.no_sync() if i + 1 < len(shard) else nullcontext():
            with context():
                loss, aux = ddp(x)
            # Loss is already summed over response tokens; do not multiply by response length again.
            (loss * (world / total)).backward()
        stats[0] += loss.detach()
        stats[1:] += aux.detach()
    dist.all_reduce(stats)
    if not torch.isfinite(stats).all():
        raise FloatingPointError("non-finite loss or ratio diagnostics")
    keys = [
        "loss",
        "clip_frac_low",
        "clip_frac_high",
        "approx_kl_old_new",
        "ratio_abs_shift",
        "active_clip_frac",
    ]
    return dict(zip(keys, (stats / total).tolist()), global_valid_tokens=total)


def entropy_metrics(vectors):
    """Return mean and tail condition-entropy statistics over fixed contexts."""
    v = torch.cat(vectors).float().sort().values
    n = len(v)
    return dict(
        entropy_mean=v.mean().item(),
        entropy_bottom80=v[: int(n * 0.8)].mean().item(),
        entropy_top20=v[int(n * 0.8) :].mean().item(),
        entropy_top5=v[int(n * 0.95) :].mean().item(),
        entropy_tokens=n,
    )

__all__ = [
    "Objective",
    "backward",
    "clipped",
    "distribute",
    "entropy_metrics",
    "forward_tokens",
    "freeze_old",
    "frozen_weights",
    "gather",
    "learning_rate",
    "masses",
    "projection",
    "split_batch",
    "targets",
    "tis_metrics",
]
