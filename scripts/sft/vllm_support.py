"""vLLM worker extension and adapter-identity checks for mixed evaluation.

The worker extension exposes the deterministic process title used by the
cross-card lock protocol.  Adapter verification checks that the LoRA files and
checkpoint metadata belong to the requested step before any query is served.
"""

if __package__:
    from . import evaluate_base as base
else:
    import evaluate_base as base

PROCESS_TITLE = "11111111111111"
WORKER_EXTENSION = f"{__name__}.ValidationWorkerExtension"


class ValidationWorkerExtension:
    """Set recognizable process titles inside vLLM workers for multi-GPU evaluation coordination."""

    def set_validation_process_title(self, title):
        from setproctitle import setproctitle

        setproctitle(title)


def verify_adapter(adapter, expected_step):
    """Verify the checkpoint/adapter identity and file hashes before loading LoRA."""
    checkpoint = base.READ(adapter / "checkpoint.json")
    config = base.READ(adapter / "adapter_config.json")
    base.CHECK(checkpoint["global_step"] == expected_step and checkpoint["model"] == base.MODEL
               and checkpoint["revision"] == config["revision"] == base.REVISION
               and config["base_model_name_or_path"] == base.MODEL and config["r"] == 32,
               "Checkpoint or adapter configuration differs")
    hashes = {name: base.DIGEST(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
    base.CHECK(all(value == checkpoint["files"][name] for name, value in hashes.items()), "Adapter checksum mismatch")
    return {"checkpoint_step": expected_step, "adapter_path": str(adapter), "adapter_files_sha256": hashes}


def enqueue_rows(llm, batch, prompts, params, adapter):
    """Map vLLM internal request ids back to ordered input rows."""
    internal_ids = llm.enqueue(prompts, params, lora_request=adapter, use_tqdm=False)
    # Completion objects expose the external ID, while enqueue returns internal IDs.
    states = llm.llm_engine.output_processor.request_states
    pending = {states[internal_id].external_req_id: row
               for internal_id, row in zip(internal_ids, batch, strict=True)}
    base.CHECK(len(pending) == len(batch), "vLLM assigned duplicate completion IDs")
    return pending

__all__ = [
    "PROCESS_TITLE",
    "WORKER_EXTENSION",
    "ValidationWorkerExtension",
    "enqueue_rows",
    "verify_adapter",
]
