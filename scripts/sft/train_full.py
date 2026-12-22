"""One epoch of Gemma 4 mixed QLoRA using the validated short-trial training path."""

import argparse
from array import array
import ctypes
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
# Local artefact / archive roots.  They are intentionally outside the Git
# release; override them when the frozen files live elsewhere.
OUT = Path(os.environ.get("GEMMA_SFT_ROOT", REPO_ROOT / "outputs/sft"))
# ``train_ddp --output`` overrides the module-level OUT for the new run; keep
# the original SFT root for the historical reference checkpoint used in
# preflight checks.
SFT_ROOT = OUT
TRIAL = Path(
    os.environ.get(
        "GEMMA_SFT_TRIAL_DIR",
        REPO_ROOT / "outputs/archive/early_experiments/mixed_trial_100steps",
    )
)
DATA_ROOT = Path(os.environ.get("GEMMA_SFT_DATA", REPO_ROOT / "outputs/data"))



class _Trial:
    """Only full training loads historical label/LoRA/checkpoint hooks; CPU gradient checks run standalone."""

    def __getattr__(self, name):
        if not (TRIAL / "run_trial.py").is_file():
            raise ModuleNotFoundError(
                f"Missing {TRIAL / 'run_trial.py'}. Set GEMMA_SFT_TRIAL_DIR to the "
                "100-step trial archive before training."
            )
        if str(TRIAL) not in sys.path:
            sys.path.insert(0, str(TRIAL))
        import run_trial
        return getattr(run_trial, name)


trial = _Trial()

MODEL = "google/gemma-4-12B-it"
REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
SNAPSHOT = Path(
    os.environ.get(
        "GEMMA_MODEL_SNAPSHOT",
        Path.home()
        / ".cache/huggingface/hub/models--google--gemma-4-12B-it/snapshots"
        / REVISION,
    )
)
DATA = DATA_ROOT / "mixed_train.jsonl"
GPU_UUID = None
GPU_INDEX = None
GPU_ENV = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
}
ROWS, ACCUMULATION, SEED, LIMIT = 220_000, 16, 42, 8704
STEPS = ROWS // ACCUMULATION
SAVE_STEPS = (*range(1000, STEPS, 1000), STEPS)
WARMUP = 688
PREPARE_ROWS = ACCUMULATION * 4
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json",
                   "generation_config.json")
WEIGHT = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
STATE = "trainer_state.pt"
PROGRESS = "trainer_state.json"
MEMBERS = (WEIGHT, CONFIG, STATE, PROGRESS)


def READ(path):
    return trial.read_json(path)


def WRITE(path, obj):
    return trial.write_json(path, obj)


def DIGEST(path):
    return trial.digest(path)


def CHECK(condition, message):
    if not condition:
        raise RuntimeError(message)


def NOW():
    return trial.now()


def gpu_preflight():
    """Verify the selected physical card is the expected RTX 4090 and report its memory/process state."""
    fields = subprocess.check_output([
        "nvidia-smi", "-i", str(GPU_INDEX), "--query-gpu=index,uuid,name,memory.total,memory.free,memory.used",
        "--format=csv,noheader,nounits",
    ], text=True).strip().split(", ")
    index, uuid, name, total, free, used = fields
    CHECK((index, uuid, name) == (str(GPU_INDEX), GPU_UUID, "NVIDIA GeForce RTX 4090"), f"Unexpected physical GPU: {fields}")
    CHECK(int(total) == 24564, f"Unexpected RTX 4090 memory: {total} MiB")
    processes = subprocess.check_output([
        "nvidia-smi", "-i", str(GPU_INDEX), "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits",
    ], text=True).strip()
    return {"physical_index": int(index), "uuid": uuid, "name": name, "total_mib": int(total),
            "free_mib": int(free), "used_mib": int(used),
            "other_compute_processes_at_check": processes.splitlines()}


def verify_data(manifest):
    """Record byte offsets and check the frozen train SHA, without retokenizing."""
    offsets = array("Q")
    digest = sha256()
    position = 0
    with DATA.open("rb") as handle:
        for line in handle:
            offsets.append(position)
            digest.update(line)
            position += len(line)
    stats = READ(TRIAL.parent / "sft_protocol_audit/full_corpus_cpu_statistics.json")["splits"]["mixed_train"]
    CHECK(len(offsets) == ROWS == manifest["records"] and digest.hexdigest() == manifest["sha256"],
          "mixed train length or checksum differs from the frozen data")
    counts = stats["counts"]
    CHECK(set(manifest["records_by_problem_type"]) == set(trial.KINDS)
          and sum(manifest["records_by_problem_type"].values()) == ROWS
          and stats["lengths"]["full"]["max"] <= LIMIT
          and stats["lengths"]["full"]["above"]["8704"] == counts["collator_label_or_id_mismatch"] == 0
          and all(counts[f"assistant_label_id_{i}"] == ROWS for i in (100, 101, 106)),
          "mixed protocol evidence differs from the audited training data")
    return offsets


def preflight(smoke, resume):
    """Re-verify the 100-step trial provenance, model/tokenizer hashes and available resources."""
    old = READ(TRIAL / "configs/training_config.json")
    reference = READ(trial.SMOKE / "result.json")
    manifest = READ(DATA.parent / "manifest.json")
    execution = READ(TRIAL / "logs/status.json")
    prior = [json.loads(line) for line in (TRIAL / "logs/metrics.jsonl").read_text().splitlines()]
    CHECK(old["environment"] == smoke.environment() and reference["environment"] == old["environment"],
          "Runtime differs from 100-step training")
    CHECK(old["model"] == manifest["model"] == smoke.MODEL_ID == MODEL
          and old["revision"] == manifest["revision"] == smoke.REVISION == REVISION
          and trial.historical_smoke_sha() == old["smoke_implementation_sha256"], "Reference files changed")
    CHECK((old["optim"], old["lr_scheduler_type"], old["learning_rate"], old["weight_decay"],
           old["max_grad_norm"], old["warmup_steps"], old["max_steps"]) ==
          ("AdamW8bit", "cosine", 1e-4, 0.0, 1.0, 5, 100), "Historical optimizer or schedule differs")
    CHECK(execution["state"] == "completed" and [item["global_step"] for item in prior] == list(range(1, 101))
          and all(len(item["microbatches"]) == 4 for item in prior)
          and prior[4]["next_learning_rate"] == prior[5]["learning_rate"] == old["learning_rate"]
          and prior[-1]["next_learning_rate"] == 0
          and all(a["next_learning_rate"] == b["learning_rate"] for a, b in zip(prior, prior[1:])),
          "100-step scheduler logs disagree with configuration")
    targets = reference["train"]["lora"]["target_modules"]
    from safetensors import safe_open

    reference_dir = SFT_ROOT / "checkpoints/checkpoint-1000"
    CHECK(DIGEST(reference_dir / WEIGHT) == READ(reference_dir / "checkpoint.json")["files"][WEIGHT],
          "Reference adapter checksum mismatch")
    with safe_open(reference_dir / WEIGHT, framework="numpy") as adapter:
        names = {key.rsplit(".lora_", 1)[0].removeprefix("base_model.model.") for key in adapter.keys()}
    CHECK(len(targets) == old["lora"]["modules"] == 328 and names == set(targets), "Historical target modules differ")
    CHECK(old["bf16"] and old["gradient_checkpointing"] and old["max_sequence_length"] == LIMIT
          and not old["packing"] and not old["truncation"] and not old["use_cache"], "Historical input policy differs")
    tokenizer = {name: DIGEST(SNAPSHOT / name) for name in TOKENIZER_FILES}
    CHECK(all(tokenizer[name] == expected for name, expected in manifest["tokenizer"]["file_sha256"].items()),
          "Tokenizer checksums differ from mixed")
    weight_path = SNAPSHOT / "model.safetensors"
    CHECK(weight_path.is_file() and weight_path.resolve().name == old["model_weights_sha256"]
          == smoke.WEIGHTS_SHA256, "Local previously verified base model is unavailable")
    entry = manifest["files"]["mixed_train"]
    CHECK(entry["sha256"] == old["inputs"]["train"]["sha256"], "mixed input checksum differs from trial")
    offsets = verify_data(entry)
    gpu = gpu_preflight()
    free_disk = shutil.disk_usage(OUT).free
    CHECK(free_disk >= (20 << 30), "Target filesystem has under 20 GiB available")
    if not resume:
        CHECK(gpu["free_mib"] >= math.ceil(execution["train_process_memory"]["nvml_process_peak_mib"]),
              f"GPU {GPU_INDEX} has {gpu['free_mib']} MiB free, below the measured 100-step training peak")
    config = {
        "model": MODEL, "revision": REVISION, "snapshot": str(SNAPSHOT), "base_weights_sha256": smoke.WEIGHTS_SHA256,
        "data": {"path": str(DATA), "sha256": entry["sha256"], "rows": ROWS,
                 "by_problem_type": entry["records_by_problem_type"], "max_sequence_length_observed": 8379,
                 "duplicate_sample_ids_beyond_first_in_published_file": ROWS - entry["unique_sample_ids"]},
        "environment": old["environment"], "torch_device": "cuda:0",
        "seed": SEED, "epochs": 1, "microbatch_size": 1,
        "gradient_accumulation_steps": ACCUMULATION // int(os.getenv("WORLD_SIZE", "1")), "effective_batch_size": ACCUMULATION,
        "dataloader_microbatches": len(offsets), "optimizer_steps": STEPS, "warmup_steps": WARMUP,
        "epochs_to_sample": "one random.Random(42) permutation of physical source rows, without replacement",
        "optimizer": old["optim"], "lr_scheduler_type": old["lr_scheduler_type"], "learning_rate": old["learning_rate"],
        "weight_decay": old["weight_decay"], "max_grad_norm": old["max_grad_norm"], "save_steps": SAVE_STEPS,
        "packing": False, "truncation": False, "max_sequence_length": LIMIT,
        "gradient_checkpointing": True, "bf16": True, "use_cache": False, "quantization": old["model_load"],
        "lora": old["lora"] | {"bias": "none", "target_modules": targets},
        "loss": old["loss"].split(";")[0] + ".",
        "tokenizer_sha256": tokenizer, "source_code_sha256": {
            "ddp": DIGEST(Path(__file__).with_name("train_ddp.py")), "full": DIGEST(Path(__file__).resolve()), "trial": DIGEST(TRIAL / "run_trial.py"),
            "smoke": DIGEST(trial.SMOKE / "run_smoke.py"),
        },
    }
    # Match JSON's types when comparing a stored config during resume.
    config = json.loads(json.dumps(config))
    facts = {"gpu": gpu, "disk_free_bytes": free_disk, "config": config}
    return facts, offsets, reference


def build_or_load_run(facts, resume):
    """Create the frozen sampling permutation / metadata, or resume and verify it."""
    config = OUT / "configs/training_config.json"
    plan = OUT / "configs/sampling_plan.json"
    if resume:
        stored = READ(config)
        stored["gradient_accumulation_steps"] = facts["config"]["gradient_accumulation_steps"]
        CHECK(facts["config"] == stored, "Resume configuration or training implementation changed")
        order = READ(plan)["row_indices_0"]
    else:
        CHECK(not any(path.exists() for path in (config, plan, OUT / "tokenizer", OUT / "configs/model_metadata.json")),
              "This run is initialized already. Use --resume for a saved checkpoint.")
        order = list(range(ROWS))
        random.Random(SEED).shuffle(order)
        WRITE(config, facts["config"])
        WRITE(plan, {"seed": SEED, "row_indices_0": order})
        with TemporaryDirectory(prefix=".tokenizer-", dir=OUT) as temporary:
            target = Path(temporary) / "tokenizer"
            target.mkdir()
            for filename in TOKENIZER_FILES:
                shutil.copyfile(SNAPSHOT / filename, target / filename)
                CHECK(DIGEST(target / filename) == facts["config"]["tokenizer_sha256"][filename],
                      f"Tokenizer copy differs: {filename}")
            target.rename(OUT / "tokenizer")
        WRITE(OUT / "configs/model_metadata.json", {
            "model": MODEL, "revision": REVISION, "local_snapshot": str(SNAPSHOT),
            "base_weights_sha256": facts["config"]["base_weights_sha256"],
            "lora": facts["config"]["lora"], "data": facts["config"]["data"],
            "tokenizer_path": str(OUT / "tokenizer"), "tokenizer_sha256": facts["config"]["tokenizer_sha256"],
            "sampling_plan_sha256": DIGEST(plan), "training_config_sha256": DIGEST(config),
        })
    model_metadata = READ(OUT / "configs/model_metadata.json")
    CHECK(model_metadata["sampling_plan_sha256"] == DIGEST(plan)
          and model_metadata["training_config_sha256"] == DIGEST(config) and model_metadata["revision"] == REVISION,
          "Run metadata no longer matches")
    for name, expected in model_metadata["tokenizer_sha256"].items():
        CHECK(DIGEST(OUT / "tokenizer" / name) == expected, f"Persisted tokenizer differs: {name}")
    CHECK(len(order) == ROWS and set(order) == set(range(ROWS)) and ROWS == STEPS * ACCUMULATION,
          "Sampling plan must be a complete, single-epoch permutation")
    return order


def measure_process(smoke):
    """Return a context manager tracking this process's peak NVML GPU memory."""
    class SharedGpuPeak(smoke.PeakMemory):
        def __enter__(self):
            self.check_status(self.nvml.nvmlInit_v2(), "init")
            try:
                self.check_status(self.nvml.nvmlDeviceGetHandleByUUID(GPU_UUID.encode(), ctypes.byref(self.handle)),
                                  "get selected GPU")
                self.measure()
                self.thread.start()
                return self
            except BaseException:
                self.nvml.nvmlShutdown()
                raise

        def measure(self):
            processes = (smoke.NvmlProcess * 32)()
            count = ctypes.c_uint(len(processes))
            code = self.nvml.nvmlDeviceGetComputeRunningProcesses_v3(self.handle, ctypes.byref(count), processes)
            self.check_status(code, "get compute processes")
            with self.lock:
                for process in processes[:count.value]:
                    if process.pid == os.getpid() and process.used_bytes != 2**64 - 1:
                        self.peak = max(self.peak, process.used_bytes)
                self.samples += 1

    return SharedGpuPeak()


def verify_adapter(path, shapes):
    """Check adapter config plus tensor names/shapes and parameter count."""
    from safetensors import safe_open

    config = READ(path / CONFIG)
    CHECK((config["base_model_name_or_path"], config["revision"], config["r"], config["lora_alpha"],
           config["lora_dropout"], config["bias"], config["peft_type"]) ==
          (MODEL, REVISION, 32, 32, 0.05, "none", "LORA"), f"Adapter config mismatch: {path}")
    CHECK((path / WEIGHT).stat().st_size > 0, f"Empty adapter weights: {path}")
    with safe_open(path / WEIGHT, framework="numpy") as handle:
        actual = {key: handle.get_slice(key).get_shape() for key in handle.keys()}
    expected = {name.replace(".default.weight", ".weight"): shape for name, shape in shapes.items()}
    CHECK(actual == expected and len(actual) == 656 and sum(math.prod(shape) for shape in actual.values()) == 131137536,
          f"Adapter tensor names/shapes differ: {path}")
    # PEFT may minimize full names to suffixes when saving target_modules.
    module_names = {key.rsplit(".lora_", 1)[0].removeprefix("base_model.model.") for key in actual}
    short_names = config["target_modules"]
    CHECK(isinstance(short_names, list)
          and all(any(name == module or module.endswith("." + name) for name in short_names) for module in module_names)
          and all(any(name == module or module.endswith("." + name) for module in module_names) for name in short_names),
          f"Adapter configuration targets do not match tensors: {path}")


def cursor(step, order, plan_hash):
    """Return the deterministic sampling cursor for one optimizer step."""
    count = step * ACCUMULATION
    return {"samples_consumed": count, "plan_sha256": plan_hash,
            "next_rows_0": order[count:count + ACCUMULATION]}


def state_progress(step, order, plan_hash, totals, run_seconds):
    """Return the serialisable trainer progress for one step."""
    return {"global_step": step, "epoch": step / STEPS, "sampling": cursor(step, order, plan_hash),
            "totals": totals, "training_wall_seconds": run_seconds}


def verify_checkpoint(path, step, order, hashes, shapes, torch):
    """Verify checkpoint hashes, adapter shapes, optimizer counters and sampler state."""
    meta = READ(path / "checkpoint.json")
    CHECK(meta["global_step"] == step and meta["revision"] == REVISION and meta["model"] == MODEL
          and meta["sampling"] == cursor(step, order, hashes["plan"])
          and meta["training_config_sha256"] == hashes["config"]
          and meta["model_metadata_sha256"] == hashes["model_metadata"]
          and set(meta["files"]) == set(MEMBERS)
          and all(DIGEST(path / name) == digest for name, digest in meta["files"].items())
          and meta["adapter_size_bytes"] == (path / WEIGHT).stat().st_size,
          f"Checkpoint metadata or hashes do not match: {path}")
    verify_adapter(path, shapes)
    state = torch.load(path / STATE, map_location="cpu", weights_only=True)
    progress = READ(path / PROGRESS)
    CHECK(state["progress"] == progress and progress["global_step"] == step and progress["sampling"] == meta["sampling"]
          and state["scheduler"]["last_epoch"] == step and set(state["rng"]) == {"python", "numpy", "torch_cpu", "torch_cuda"}
          and set(state["parameter_names"]) == set(shapes), f"Checkpoint trainer state differs: {path}")
    states = state["optimizer"]["state"]
    groups = state["optimizer"]["param_groups"]
    CHECK(len(groups) == 1 and len(states) == len(shapes) and set(states) == set(groups[0]["params"])
          and {int(value["step"]) for value in states.values()} == {step}
          and groups[0]["lr"] == state["scheduler"]["_last_lr"][0], f"Optimizer counters or LR differ: {path}")
    return meta, state


def checkpoint_list():
    """List the metadata of all saved checkpoints in the configured schedule."""
    return [READ(OUT / f"checkpoints/checkpoint-{step}" / "checkpoint.json") for step in SAVE_STEPS
            if (OUT / f"checkpoints/checkpoint-{step}" / "checkpoint.json").is_file()]


def flush_directory(path):
    """fsync a directory after an atomic rename."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_checkpoint(model, named, optimizer, schedule, progress, order, hashes, shapes, torch):
    """Atomically stage, verify and publish one full checkpoint."""
    step = progress["global_step"]
    target = OUT / f"checkpoints/checkpoint-{step}"
    CHECK(not target.exists(), f"Checkpoint already exists: {target}")
    with TemporaryDirectory(prefix=f".checkpoint-{step}-", dir=OUT) as temporary:
        stage = Path(temporary) / "checkpoint"
        model.save_pretrained(stage, safe_serialization=True, save_embedding_layers=False)
        card = stage / "README.md"
        if card.is_file() and "[More Information Needed]" in card.read_text(encoding="utf-8"):
            card.unlink()
        WRITE(stage / PROGRESS, progress)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": schedule.state_dict(),
                    "rng": trial.rng_state(torch), "progress": progress, "parameter_names": list(named)}, stage / STATE)
        metadata = {
            "global_step": step, "path": str(target), "model": MODEL, "revision": REVISION, "saved_at": NOW(),
            "sampling": progress["sampling"], "adapter_size_bytes": (stage / WEIGHT).stat().st_size,
            "adapter_sha256": DIGEST(stage / WEIGHT),
            "training_config_sha256": hashes["config"], "model_metadata_sha256": hashes["model_metadata"],
            "files": {name: DIGEST(stage / name) for name in MEMBERS},
            "adapter_file_integrity_verified": True,
        }
        WRITE(stage / "checkpoint.json", metadata)
        verify_checkpoint(stage, step, order, hashes, shapes, torch)
        for member in stage.iterdir():
            with member.open("rb") as handle:
                os.fsync(handle.fileno())
        flush_directory(stage)
        stage.rename(target)
        flush_directory(OUT)
    WRITE(OUT / "configs/checkpoint_manifest.json", checkpoint_list())
    print(f"{NOW()} saved and verified {target.name} samples={progress['sampling']['samples_consumed']} "
          f"sha256={metadata['adapter_sha256']}", flush=True)


def restore_training(smoke, base, targets, reference, path, saved):
    """Reattach an adapter and verify its shapes/parameter order for a resume."""
    from peft import PeftModel

    base.requires_grad_(False)
    base.name_or_path = MODEL
    model = PeftModel.from_pretrained(base, path, is_trainable=True, local_files_only=True)
    trial.set_model_train_options(model)
    smoke.verify_cuda_placement(model)
    shapes = smoke.adapter_shapes(model, targets, trainable=True)
    named = {name: p for name, p in model.named_parameters() if p.requires_grad}
    CHECK(shapes == reference["train"]["lora"]["runtime_parameter_shapes"] and list(named) == saved["parameter_names"],
          "Resume LoRA shape or optimizer parameter order differs")
    return model, named


def make_optimizer(smoke, named):
    """Create AdamW8bit and the cosine schedule used by full mixed SFT."""
    from transformers import get_cosine_schedule_with_warmup

    optimizer = smoke.bnb.optim.AdamW8bit(named.values(), lr=1e-4, weight_decay=0.0)
    schedule = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=WARMUP, num_training_steps=STEPS)
    return optimizer, schedule


def prepared_group(smoke, tokenizer, file, offsets, indices):
    """Read and collate the 16 frozen rows belonging to one optimizer step."""
    records = []
    for index in indices:
        file.seek(offsets[index])
        row = json.loads(file.readline())
        provenance = row["provenance"]
        CHECK(provenance["dataset"] == "mixed" and provenance["split"] == "train"
              and provenance["problem_type"] in trial.KINDS, f"Wrong training source at {index}")
        records.append((index + 1, row))
    return trial.prepare_split(smoke, tokenizer, records, "train")


def finalize(progress, shapes):
    """Verify the final adapter and write the completed training summary."""
    source = OUT / f"checkpoints/checkpoint-{STEPS}"
    final = OUT / "final_adapter"
    files = READ(source / "checkpoint.json")["files"]
    if not final.exists():
        with TemporaryDirectory(prefix=".final-adapter-", dir=OUT) as tmp:
            stage = Path(tmp) / "final_adapter"
            stage.mkdir()
            for name in (CONFIG, WEIGHT):
                shutil.copyfile(source / name, stage / name)
                CHECK(DIGEST(stage / name) == files[name], f"Final adapter copy differs: {name}")
            verify_adapter(stage, shapes)
            stage.rename(final)
    verify_adapter(final, shapes)
    CHECK(all(DIGEST(final / name) == files[name] for name in (CONFIG, WEIGHT)), "Final adapter differs")
    checkpoints = checkpoint_list()
    CHECK([item["global_step"] for item in checkpoints] == list(SAVE_STEPS), "Missing checkpoint from the final list")
    totals = progress["totals"]
    counted = READ(TRIAL.parent / "sft_protocol_audit/full_corpus_cpu_statistics.json")["splits"]["mixed_train"]["counts"]
    CHECK(totals["input_tokens"] == counted["tokens"] and totals["supervised_tokens"] == counted["supervised_tokens"],
          "Completed epoch token totals differ from the frozen mixed audit")
    result = {
        "state": "completed", "finished_at": NOW(), "model": MODEL, "revision": REVISION,
        "snapshot": str(SNAPSHOT), "optimizer_steps": STEPS, "epoch": 1, "samples_processed": ROWS,
        "final_training_loss": totals["final_loss"], "average_step_seconds": totals["step_seconds"] / STEPS,
        "training_wall_seconds": progress["training_wall_seconds"], "supervised_tokens": totals["supervised_tokens"],
        "input_tokens": totals["input_tokens"], "peak_gpu_memory_mib": totals["peak_nvml_mib"],
        "peak_torch_allocated_mib": totals["peak_torch_allocated_mib"], "peak_torch_reserved_mib": totals["peak_torch_reserved_mib"],
        "mean_step_loss": totals["sum_step_losses"] / STEPS, "mean_loss_per_token": totals["loss_times_tokens"] / totals["supervised_tokens"],
        "final_adapter": str(final), "tokenizer": str(OUT / "tokenizer"),
        "lora": READ(OUT / "configs/model_metadata.json")["lora"], "checkpoints": checkpoints,
    }
    WRITE(OUT / "configs/checkpoint_manifest.json", checkpoints)
    WRITE(OUT / "training_summary.json", result)
    WRITE(OUT / "logs/status.json", result)
    print(f"{NOW()} completed {STEPS} steps final_adapter={final}", flush=True)

__all__ = [
    "build_or_load_run",
    "checkpoint_list",
    "cursor",
    "finalize",
    "flush_directory",
    "gpu_preflight",
    "make_optimizer",
    "measure_process",
    "preflight",
    "prepared_group",
    "restore_training",
    "save_checkpoint",
    "state_progress",
    "verify_adapter",
    "verify_checkpoint",
    "verify_data",
]
