"""mixed QLoRA DDP entry point.

One process per selected GPU, global update batch 16.  Each sample loss is a
token mean; the backward multiplier is
``world_size * local_tokens / global_tokens`` because DDP averages gradients
across ranks.  This reproduces the single-process global supervised-token
weighting without summing rank-local means unweighted.
"""
import argparse
import subprocess
from contextlib import nullcontext
import fcntl
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

if __package__:
    from . import train_full as full
else:
    import train_full as full

CHECK, DIGEST, NOW, OUT, WRITE, trial = full.CHECK, full.DIGEST, full.NOW, full.OUT, full.WRITE, full.trial


def configure():
    """Parse device/launch flags and re-exec under torch.distributed.run when needed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--output", type=Path, default=OUT / "runs/sft")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true", help="CPU gradient equivalence test")
    args = parser.parse_args()
    ids = [int(x) for x in args.gpus.split(",")]
    CHECK(len(ids) in (1, 2, 4) and len(set(ids)) == len(ids) and min(ids) >= 0, "Expected 1, 2 or 4 unique GPUs")
    CHECK(args.save_every > 0 and args.output.resolve() != OUT, "Invalid schedule or historical output")
    if "LOCAL_RANK" not in os.environ:
        os.execv(sys.executable, [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
                                  f"--nproc-per-node={len(ids)}", __file__, *sys.argv[1:]])
    rank = int(os.environ["RANK"])
    CHECK(int(os.environ["WORLD_SIZE"]) == len(ids) and int(os.environ["LOCAL_RANK"]) == rank,
          "DDP rank count must match --gpus")
    uuids = [] if args.check else [subprocess.check_output(
        ["nvidia-smi", "-i", str(i), "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip() for i in ids]
    if not args.check:
        busy = subprocess.check_output(
            ["nvidia-smi", "-i", uuids[rank], "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        CHECK(not busy.strip(), f"GPU {ids[rank]} is occupied")
    full.GPU_INDEX = ids[rank]
    full.GPU_UUID = "" if args.check else uuids[rank]
    os.environ.update(full.GPU_ENV, CUDA_VISIBLE_DEVICES=full.GPU_UUID)
    return args, ids, uuids, rank


if __name__ == "__main__":
    args, IDS, GPUS, RANK = configure()
    WORLD = len(IDS)
    TEST = args.check
    OUT = full.OUT = args.output.resolve()
    SAVE_STEPS = full.SAVE_STEPS = (*range(args.save_every, full.STEPS, args.save_every), full.STEPS)


import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def accumulate(ddp, group, device):
    """Run local micro-batches and reproduce global supervised-token weighting.

    DDP averages gradients over ``WORLD`` ranks.  Each response loss is a token
    mean, so multiplying by ``WORLD * count / global_tokens`` yields the exact
    global supervised-token mean after the average.  No extra division by the
    local accumulation count is applied."""
    local = group[RANK::WORLD]
    CHECK(len(group) == 16 and len(local) == 16 // WORLD, "Incomplete global batch")
    counts = [info["loss_tokens"] for _, info in local]
    total = torch.tensor(sum(counts), device=device, dtype=torch.long)
    dist.all_reduce(total)
    tokens = total.item()
    CHECK(tokens == sum(info["loss_tokens"] for _, info in group), "Inconsistent denominator")
    weighted = []
    for i, (sample, count) in enumerate(zip(local, counts, strict=True)):
        with ddp.no_sync() if i < len(local) - 1 else nullcontext():
            loss, value = ddp(sample)
            # DDP divides the summed gradients by WORLD. Each loss is a token mean.
            weight = count / tokens if TEST else trial.microbatch_weight(count, tokens)
            (loss * (WORLD * weight)).backward()
            weighted.append(value * count)
            del loss
    parts = torch.zeros(WORLD, 2, dtype=torch.float64, device=device)
    parts[RANK, 0] = math.fsum(weighted)
    parts[RANK, 1] = sum(counts)
    dist.all_reduce(parts)
    return parts[:, 0].sum().item(), tokens, parts[:, 1].long().tolist()


def check_gradient():
    """Check the global-token DDP scaling against a single-process reference on CPU."""
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([0.25, 0.8], dtype=torch.float64))

        def forward(self, sample):
            x, info = sample
            value = (x @ self.weight - 1).square().mean()
            return value, value.detach().item()

    torch.manual_seed(42)
    group = [(torch.randn(i, 2, dtype=torch.float64), {"loss_tokens": i})
             for i in [1, 21, 2, 34, 5, 67, 12, 37, 1, 54, 3, 36, 2, 44, 1, 22]]
    model = Toy()
    ddp = DDP(model)
    total = sum(info["loss_tokens"] for _, info in group)
    single = 0.
    for sample in group:
        loss, v = model(sample)
        weight = sample[1]["loss_tokens"] / total
        (loss * weight).backward()
        single += v * weight
    expected = model.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    value, n, counts = accumulate(ddp, group, "cpu")
    torch.testing.assert_close(model.weight.grad, expected, rtol=1e-12, atol=1e-12)
    CHECK(math.isclose(value / n, single, rel_tol=1e-12), "Loss mismatch")
    if not RANK:
        print("CPU DDP checked", counts, single, value / n, "max grad delta",
              (model.weight.grad - expected).abs().max().item())


if __name__ == "__main__" and TEST:
    dist.init_process_group("gloo")
    check_gradient()
    dist.destroy_process_group()
    sys.exit()


class Objective(torch.nn.Module):
    """Keep the custom chunked loss inside DDP.forward.

    The wrapped model method computes a token mean; ``accumulate`` applies the
    global-token weight before backward.  Non-trainable base parameters are
    excluded from DDP so only LoRA tensors are synchronised.
    """

    def __init__(self, model, smoke):
        super().__init__()
        self.model = model
        self.smoke = smoke
        self._ddp_params_and_buffers_to_ignore = [
            k for k, p in self.named_parameters() if not p.requires_grad
        ]

    def forward(self, sample):
        return trial.sample_loss(self.smoke, self.model, sample)


def verify_replicas(named):
    """All-gather each rank's LoRA hash after an update to detect divergence."""
    import hashlib

    digest = hashlib.sha256()
    for p in named.values():
        digest.update(p.detach().view(torch.uint8).cpu().numpy().tobytes())
    replicas = [None] * WORLD
    dist.all_gather_object(replicas, digest.hexdigest())
    CHECK(len(set(replicas)) == 1, "LoRA replicas diverged")
    return replicas[0]


def run():
    """Run the full mixed SFT loop across the selected DDP ranks."""
    import datasets
    import numpy as np
    from transformers import AutoTokenizer

    datasets.disable_caching()
    datasets.disable_progress_bars()
    smoke = trial.smoke_runtime()
    smoke.runtime()
    trial.gpu_setup(smoke)
    torch.cuda.set_device(0)
    CHECK(str(torch.cuda.get_device_properties(0).uuid) == GPUS[RANK][4:], "Unexpected CUDA UUID")
    CHECK(torch.cuda.mem_get_info()[0] > 22 * 2**30, "Insufficient free memory")
    print(NOW(), RANK, GPUS[RANK], "preflight", flush=True)
    facts, offsets, reference = full.preflight(smoke, args.resume)
    dist.init_process_group("nccl")
    if not RANK:
        order = full.build_or_load_run(facts, args.resume)
    dist.barrier()
    if RANK:
        order = full.build_or_load_run(facts, True)
    hashes = {"plan": DIGEST(OUT / "configs/sampling_plan.json"), "config": DIGEST(OUT / "configs/training_config.json"),
              "model_metadata": DIGEST(OUT / "configs/model_metadata.json")}
    shapes = reference["train"]["lora"]["runtime_parameter_shapes"]
    totals = {"input_tokens": 0, "supervised_tokens": 0, "step_seconds": 0.0, "loss_times_tokens": 0.0,
              "sum_step_losses": 0.0, "final_loss": None, "peak_nvml_mib": 0.0,
              "peak_torch_allocated_mib": 0.0, "peak_torch_reserved_mib": 0.0}
    start, path, saved = 0, None, None
    prior = {"training_wall_seconds": 0.0}
    if args.resume:
        start = max((i for i in SAVE_STEPS if (OUT / f"checkpoints/checkpoint-{i}").exists()), default=0)
        CHECK(0 < start < full.STEPS, "No unfinished checkpoint to resume")
        path = OUT / f"checkpoints/checkpoint-{start}"
        _, saved = full.verify_checkpoint(path, start, order, hashes, shapes, torch)
        prior = saved["progress"]
        totals = prior["totals"]
    random.seed(full.SEED)
    np.random.seed(full.SEED)
    torch.manual_seed(full.SEED)
    tokenizer = AutoTokenizer.from_pretrained(full.SNAPSHOT, local_files_only=True)
    print(NOW(), RANK, "verified", path, flush=True)
    base, targets, _, _, info = smoke.load_base(full.SNAPSHOT)
    trial.verify_model(smoke, base, targets, info, reference)
    model, named = (full.restore_training(smoke, base, targets, reference, path, saved) if saved
                    else trial.inject_lora(smoke, base, targets, reference))
    model.train()
    optimizer, schedule = full.make_optimizer(smoke, named)
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["scheduler"])
        trial.optimizer_matches(torch, optimizer, saved["optimizer"])
        CHECK(schedule.state_dict() == saved["scheduler"] and
              optimizer.param_groups[0]["lr"] == schedule.get_last_lr()[0], "Schedule mismatch")
    ddp = DDP(Objective(model, smoke), device_ids=[0], broadcast_buffers=False, gradient_as_bucket_view=True)
    if saved:
        trial.restore_rng(torch, saved["rng"])
    if RANK:
        if f"rank{RANK}_cuda_rng" not in prior:
            torch.cuda.manual_seed(full.SEED + RANK)
        else:
            state = torch.tensor(prior[f"rank{RANK}_cuda_rng"], dtype=torch.uint8)
            torch.cuda.set_rng_state(state)
            CHECK(torch.equal(state, torch.cuda.get_rng_state()), "CUDA RNG mismatch")
    del saved
    logs = OUT / "logs/training" / f"metrics-{start}-{os.getpid()}.jsonl"
    config = {"physical_gpus": IDS, "uuids": GPUS, "world_size": WORLD, "microbatch_size": 1,
              "gradient_accumulation_steps": 16 // WORLD, "effective_batch_size": 16, "resume": str(path),
              "source_sha256": DIGEST(Path(__file__)), "original": hashes, "metrics": str(logs),
              "loss": f"global supervised token mean; DDP scale {WORLD}",
              "save_steps": SAVE_STEPS, "save_interval": args.save_every}
    if not RANK:
        WRITE(logs.with_suffix(".json"), config)
        WRITE(OUT / "logs/status.json", dict(state="running", phase="training", pid=os.getpid(),
              updated_at=NOW(), metrics_path=str(logs), physical_gpus=IDS,
              global_step=start, samples_processed=start*16, save_interval=args.save_every))
    print(NOW(), RANK, "restored", start, "lr", schedule.get_last_lr(), flush=True)
    began = perf_counter()
    # Set the per-process NVML monitor after the original preflight/config checks.
    full.GPU_UUID = GPUS[RANK]
    with full.DATA.open("rb") as file, full.measure_process(smoke) as peak, (
        logs.open("x", buffering=1) if not RANK else nullcontext()
    ) as stream:
        for step in range(start + 1, full.STEPS + 1):
            t = perf_counter()
            indices = order[(step - 1) * 16:step * 16]
            group = full.prepared_group(smoke, tokenizer, file, offsets, indices)
            CHECK([info["output_row"] - 1 for _, info in group] == indices, "Sampling mismatch")
            inputs = sum(info["tokens"] for _, info in group)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.zero_grad(set_to_none=True)
            with smoke.attention_context():
                weighted, tokens, counts = accumulate(ddp, group, "cuda:0")
            CHECK(all(p.grad is not None for p in named.values()), "Missing LoRA gradient")
            norm = torch.nn.utils.clip_grad_norm_(list(named.values()), 1., error_if_nonfinite=True).item()
            CHECK(norm > 0, "Zero gradient")
            optimizer.step()
            schedule.step()
            trial.assert_finite_parameters(torch, named)
            CHECK(schedule.last_epoch == step and {int(optimizer.state[p]["step"]) for p in named.values()}
                  == {step}, "Step mismatch")
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            elapsed = perf_counter() - t
            memory = [None] * WORLD
            dist.all_gather_object(memory, trial.memory_fields(smoke, peak))
            saving = step in full.SAVE_STEPS
            replica_hash = verify_replicas(named) if step == start + 1 or saving else None
            if saving:
                states = [None] * WORLD
                dist.all_gather_object(states, torch.cuda.get_rng_state().tolist())
                CHECK(len({tuple(r) for r in states}) == WORLD, "Duplicate CUDA streams")
            if not RANK:
                loss = weighted / tokens
                totals["input_tokens"] += inputs
                totals["supervised_tokens"] += tokens
                totals["loss_times_tokens"] += weighted
                totals["sum_step_losses"] += loss
                totals["final_loss"] = loss
                totals["step_seconds"] += elapsed
                for key, field in (("peak_nvml_mib", "nvml_process_peak_mib"),
                                   ("peak_torch_allocated_mib", "torch_max_memory_allocated_mib"),
                                   ("peak_torch_reserved_mib", "torch_max_memory_reserved_mib")):
                    totals[key] = max(totals[key], *(item[field] for item in memory))
                record = dict(global_step=step, train_loss=loss, learning_rate=lr, gradient_norm=norm,
                              next_learning_rate=schedule.get_last_lr()[0], step_time_seconds=elapsed,
                              tokens_per_second=inputs / elapsed, samples_per_second=16 / elapsed,
                              input_tokens=inputs, supervised_tokens=tokens, rank_tokens=counts,
                              memory_by_rank=memory, samples_processed=step * 16, replica_sha256=replica_hash)
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                WRITE(OUT / "logs/status.json", dict(state="running", phase="training", pid=os.getpid(),
                      updated_at=NOW(), metrics_path=str(logs), physical_gpus=IDS, save_interval=args.save_every) | record)
                print(NOW(), step, counts, loss, norm, elapsed, replica_hash, flush=True)
                if saving:
                    progress = full.state_progress(step, order, hashes["plan"], totals,
                                                   prior["training_wall_seconds"] + perf_counter() - began)
                    progress.update({f"rank{i}_cuda_rng": states[i] for i in range(1, WORLD)})
                    progress.update(ddp_config=str(logs.with_suffix(".json")), world_size=WORLD,
                                    save_interval=args.save_every)
                    full.save_checkpoint(model, named, optimizer, schedule, progress, order, hashes, shapes, torch)
                    if step == full.STEPS:
                        full.finalize(progress, shapes)
            if saving:
                dist.barrier()


if __name__ == "__main__":
    # Fail before creating output directories when the historical protocol is unavailable.
    getattr(trial, "smoke_runtime")
    for folder in ("configs", "checkpoints", "logs/training"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    with (OUT / ".train.lock").open("a") as lock:
        if not RANK:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run()
        except BaseException as error:
            status = full.READ(OUT / "logs/status.json") if (OUT / "logs/status.json").exists() else {}
            if not RANK and status.get("pid") == os.getpid():
                WRITE(OUT / "logs/status.json", status | dict(state="failed", updated_at=NOW(), error=str(error)))
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()

__all__ = [
    "Objective",
    "accumulate",
    "check_gradient",
    "configure",
    "run",
    "verify_replicas",
]
