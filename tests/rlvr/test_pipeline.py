"""CPU-only numerical and queue invariants. No model, network or validation file access."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import math
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from contextlib import nullcontext
from scripts.rlvr.options import parse
from scripts.rlvr.sampling.queueing import select
from scripts.rlvr.evaluation.checks import dev_metrics, compare, drift
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from scripts.rlvr.training import objective as alg
from torch.nn.parallel import DistributedDataParallel as DDP

torch.set_num_threads(1)


def config(*args):
    return parse(["--run", "fixture", *args])


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(100)
        self.emb = torch.nn.Embedding(16, 4)
        self.head = torch.nn.Linear(4, 16)
        self.is_gradient_checkpointing = False

    def get_base_model(self):
        return SimpleNamespace(
            model=lambda input_ids, **kw: SimpleNamespace(last_hidden_state=self.emb(input_ids)),
            get_output_embeddings=lambda: self.head,
            config=SimpleNamespace(get_text_config=lambda: SimpleNamespace(final_logit_softcapping=30.0)),
        )


def ddp_check(rank, path, backend="gloo"):
    dist.init_process_group(backend, init_method=path, rank=rank, world_size=4)
    a = config("--chunk_size", "3", "--ppo_epochs", "2")
    model = Tiny()
    ddp = DDP(alg.Objective(model, [15], a), broadcast_buffers=False)
    batch = [
        dict(
            ids=[i % 10] * ((i % 4) + 2) + [106 if i % 4 != 3 else 7],
            prompt=[1, 2],
            index=i,
            lp=[-3.0] * (i % 4 + 3),
            reward=int(i % 4 == 0),
        )
        for i in range(64)
    ]
    for i in range(0, 64, 4):
        alg.targets(batch[i : i + 4], 10, a)
    for x in batch:
        x["ids"][-1] = 5
    alg.freeze_old(model, batch, [15], a, nullcontext)
    old = [x["old_logp"].clone() for x in batch]
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    for epoch in range(2):
        for i, b in enumerate(alg.split_batch(batch, a, epoch, 0)):
            opt.zero_grad()
            stats = alg.backward(ddp, b, a, nullcontext)
            assert stats["global_valid_tokens"] == sum(len(x["ids"]) for x in b if x["loss_mask"])
            if epoch == 0 and i == 0:
                assert stats["clip_frac_low"] == stats["clip_frac_high"] == 0
            elif epoch:
                assert stats["ratio_abs_shift"] > 0
            ref = Tiny()
            ref.load_state_dict(model.state_dict())
            losses = []
            for x in b:
                if not x["loss_mask"]:
                    continue
                ids = torch.tensor(x["prompt"] + x["ids"])
                z = ref.head(ref.emb(ids[1:-1]))[:, :15]
                lp = (30 * torch.tanh(z / 30)).log_softmax(-1).gather(1, ids[2:, None]).flatten()
                ratio = (lp - old[x["index"]]).exp()
                losses.append(
                    -x["tis"] * torch.minimum(ratio * x["adv"], ratio.clamp(0.8, 1.28) * x["adv"])
                )
            torch.cat(losses).mean().backward()
            for p, q in zip(model.parameters(), ref.parameters(), strict=True):
                torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5)
            opt.step()
    assert all(torch.equal(x["old_logp"], old[i]) for i, x in enumerate(batch))
    # Three empty ranks still need to synchronize.
    opt.zero_grad()
    stats = alg.backward(ddp, batch[:1], a, nullcontext)
    assert stats["global_valid_tokens"] == 3
    dist.destroy_process_group()


def threaded_ddp_check(path):
    """Run the same four DDP ranks without TCP, using PyTorch's test-only backend."""
    from concurrent.futures import ThreadPoolExecutor
    from torch.testing._internal.distributed import multi_threaded_pg as pg

    def worker(rank):
        try:
            ddp_check(rank, path, "threaded")
        except BaseException as error:
            # Wake any other ranks waiting in a collective before propagating.
            pg.ProcessLocalGroup.exception_handle(error)
            raise

    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    pg._install_threaded_pg()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, range(4)))
    finally:
        pg.ProcessLocalGroup.reset()
        pg._uninstall_threaded_pg()
        torch._C._distributed_c10d._set_thread_isolation_mode(False)


class Test(unittest.TestCase):
    def test_ddp(self):
        with tempfile.TemporaryDirectory() as d:
            path = (Path(d) / "rendezvous").as_uri()
            if os.getenv("GEMMA_TEST_DDP_BACKEND") == "threaded":
                threaded_ddp_check(path)
            else:
                mp.spawn(ddp_check, args=(path,), nprocs=4)

    def test_filter(self):
        def group():
            return [
                dict(ids=[1, 106], reward=1),
                dict(ids=[1, 106], reward=0),
                dict(ids=[1, 2, 3, 4], reward=0),
                dict(ids=[1, 106], reward=1, finish_reason="length"),
            ]

        x = alg.targets(group(), 4, config())
        self.assertEqual([r["adv"] for r in x], [0.75, -0.25, -0.25, -0.25])
        self.assertEqual([r["loss_mask"] for r in x], [1, 1, 0, 0])
        y = alg.targets(group(), 4, config("--overlong_mode", "soft", "--overlong_buffer_len", "2"))
        self.assertEqual(y[2]["shaped_reward"], -1)
        self.assertEqual(y[2]["loss_mask"], 1)
        z = alg.targets(group(), 4, config("--overlong_mode", "none", "--advantage_norm", "pstdev"))
        self.assertAlmostEqual(z[0]["adv"], math.sqrt(3))
        self.assertTrue(all(v["loss_mask"] for v in z))

    def test_exp4_schedule_and_soft_penalty(self):
        from scripts.rlvr.options import should_evaluate

        a = config("--rounds", "40", "--eval_rounds", "20", "30", "40",
                   "--overlong_mode", "soft", "--overlong_penalty_factor", "0.5")
        self.assertEqual([i for i in range(1, 41) if should_evaluate(a, i)], [20, 30, 40])
        self.assertNotIn("eval_rounds", vars(config()))
        self.assertEqual(config().overlong_penalty_factor, 1.0)
        group = [dict(ids=[106] * n, reward=1) for n in (2048, 3072, 4096)]
        group.append(dict(ids=[1] * 4096, reward=0, finish_reason="length"))
        self.assertEqual([x["shaped_reward"] for x in alg.targets(group, 4096, a)],
                         [1.0, 0.75, 0.5, -0.5])

    def test_tis(self):
        a = config()
        old = torch.tensor([-4.0, -1.0])
        _, w = alg.frozen_weights(old, torch.tensor([-1.0, -5.0]), a)
        torch.testing.assert_close(w, torch.tensor([0.5, 2.0]))
        for sign in (1.0, -1.0):
            new = (old + torch.tensor([-0.5, 0.5])).requires_grad_()
            loss, stats = alg.clipped(new, old, w, sign, a)
            loss.sum().backward()
            self.assertEqual(stats[[0, 1, 4]].tolist(), [1, 1, 1])
            self.assertEqual(new.grad[int(sign > 0)], 0.0)

    def test_selection(self):
        for g in (4, 8):
            d = {"4": 1, "3": 2, "1": 0, "2": g}
            self.assertEqual(select(d, g, 2, "preset_order"), [])
            self.assertEqual(select(d, g, 2, "first_finished"), [4, 3])
            d["0"] = g - 1
            self.assertEqual(select(d, g, 2, "preset_order"), [0, 3])

    def test_resume(self):
        from scripts.rlvr.sampling.queueing import Coordinator, signature, checked
        from scripts.rlvr.runtime import c

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            meta = dict(
                phase="sample",
                sampling="preset_order",
                group=4,
                oversample=1.5,
                target=2,
                cursor=0,
                base_seed=1,
            )
            rows = [
                dict(
                    input_ids=[1],
                    input_sha256=signature([1]),
                    order=i,
                    sample_id=str(i),
                    answer="a",
                    max_new_tokens=2,
                )
                for i in range(8)
            ]
            spec = (root, rows, meta)
            q = Coordinator(spec)

            def put(i):
                for j in range(4):
                    x = dict(
                        key=c.key(rows[i], j, meta),
                        ids=[106],
                        length=1,
                        lp=[-2.0],
                        status="VALID",
                        final=r"\boxed{a}" if j == 0 and i else "",
                        reward=int(j == 0 and i > 0),
                        finish_reason="stop",
                        truncated=False,
                    )
                    c.write(root / f"{i}-{j}.json", dict(x, checksum=signature(x)))

            meta["temperature"] = 1.0
            for i in range(3):
                self.assertEqual(q.take()[0], i)
            self.assertEqual(q.state["issued"], 3)
            for i in (2, 1):
                put(i)
                q.finish(i)
            self.assertFalse(q.stop)
            self.assertIsNone(q.take())
            q = Coordinator(spec)
            self.assertEqual(q.take()[0], 0)
            put(0)
            q.finish(0)
            self.assertEqual(q.summary()["chosen"], [1, 2])
            self.assertTrue(Coordinator(spec).stop)
            with self.assertRaises(AssertionError):
                checked(root, rows[1], 1, dict(meta, policy="other"))
            c.write(root / "1-1.json", {})
            with self.assertRaises(KeyError):
                Coordinator(spec)

    def test_non_truncated_format_guard(self):
        from scripts.rlvr.sampling.queueing import Coordinator
        from scripts.rlvr.training.trainer import check_format
        from scripts.rlvr.bank import read

        a = config()
        self.assertEqual(a.old_logp_batch_size, 1)
        self.assertEqual(config("--old_logp_batch_size", "2").old_logp_batch_size, 2)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            q = Coordinator((root, [{}], dict(phase="probe", group=4, cursor=0)))
            q.done["0"] = 1
            q.stop = True
            ok = dict(status="VALID", ids=[106], length=1, reward=1, truncated=False)
            cut = dict(ok, ids=[7], reward=0, truncated=True)
            bad = dict(ok, status="INVALID", reward=0)
            def summary(group):
                with patch("scripts.rlvr.sampling.queueing.outputs", return_value=group):
                    return q.summary()

            high = summary([ok, cut, cut, cut])
            self.assertEqual(high["truncation_rate"], .75)
            self.assertEqual(high["format_valid_rate"], .25)
            self.assertEqual(high["non_truncated_format_valid_rate"], 1.)
            self.assertEqual(check_format(root, 2, high, 2, a), 0)
            all_cut = summary([cut, cut, cut, dict(cut, ids=[106])])
            self.assertEqual(all_cut["non_truncated_format_valid_rate"], 0.)
            self.assertEqual(check_format(root, 2, all_cut, 2, a), 2)
            low = summary([ok, bad, cut, cut])
            self.assertEqual(low["non_truncated_format_valid_rate"], .5)
            boundary = dict(low, non_truncated_format_valid_rate=.90)
            self.assertEqual(check_format(root, 1, boundary, 2, a), 0)
            streak = check_format(root, 0, low, 0, a)
            streak = check_format(root, 1, low, streak, a)
            self.assertEqual(streak, 2)
            self.assertFalse((root / "halt.json").exists())
            with self.assertRaises(FloatingPointError):
                check_format(root, 2, low, streak, a)
            self.assertEqual(read(root / "halt.json")["rate"], .5)

    def test_truncation_warning_only(self):
        from scripts.rlvr.training.trainer import check_truncation
        from scripts.rlvr.bank import read

        a = config()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            log = root / "logs/truncation_warnings.jsonl"
            self.assertEqual(check_truncation(root, 0, dict(truncation_rate=.65), {}, a), (0, 0))
            self.assertFalse(log.exists())
            with patch("builtins.print") as warn:
                result = check_truncation(root, 1, dict(truncation_rate=.70), {}, a)
            warn.assert_called_once()
            self.assertEqual(result, (0, 0))
            self.assertEqual(read(log)["truncation_rate"], .70)
            self.assertFalse((root / "halt.json").exists())

    def test_truncation_streak_across_rounds(self):
        from scripts.rlvr.training.trainer import check_truncation
        from scripts.rlvr.runtime import c, read

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            checkpoint = root / "checkpoint.json"
            c.write(checkpoint, {"format_streak": 2})  # pre-patch checkpoint
            for step, rate in enumerate((.81, .95, .80, .82, .85)):
                high, full = check_truncation(root, step, dict(truncation_rate=rate), read(checkpoint), config())
                self.assertEqual(high, (1, 2, 0, 1, 2)[step])
                c.write(checkpoint, dict(trunc_streak=high, full_trunc_streak=full))
            self.assertFalse((root / "halt.json").exists())
            with self.assertRaisesRegex(FloatingPointError, "high truncation_rate"):
                check_truncation(root, 5, dict(truncation_rate=.90), read(checkpoint), config())
            self.assertEqual(read(root / "halt.json")["trunc_streak"], 3)

    def test_full_truncation_streak(self):
        from scripts.rlvr.training.trainer import check_truncation
        from scripts.rlvr.bank import read

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prev = {}
            for step, rate in enumerate((1., .70, 1.)):
                high, full = check_truncation(root, step, dict(truncation_rate=rate), prev, config())
                self.assertEqual(full, (1, 0, 1)[step])
                prev = dict(trunc_streak=high, full_trunc_streak=full)
            with self.assertRaisesRegex(FloatingPointError, "fully truncated"):
                check_truncation(root, 3, dict(truncation_rate=1.), prev, config())
            self.assertEqual(read(root / "halt.json")["full_trunc_streak"], 2)

    def test_truncation_config(self):
        from scripts.rlvr.options import compatible_config, TRUNC_DEFAULTS

        saved = {k: v for k, v in vars(config()).items() if k not in TRUNC_DEFAULTS}
        self.assertEqual(compatible_config(saved), vars(config()))
        custom = config("--trunc_warn_threshold", ".5", "--trunc_kill_threshold", ".7",
                        "--trunc_patience", "4")
        self.assertEqual(compatible_config(vars(custom)), vars(custom))
        self.assertEqual((custom.trunc_warn_threshold, custom.trunc_kill_threshold, custom.trunc_patience),
                         (.5, .7, 4))

    def test_exp2_includes_none(self):
        from scripts.rlvr.evaluation import select_best
        from scripts.rlvr.runtime import c

        with tempfile.TemporaryDirectory() as d, patch.object(select_best, "RUNS", Path(d)):
            def arm(name, lr, mode, hits, wrong, length=4500):
                root = Path(d) / name
                c.write(root / "configs/config.json", dict(rounds=20, lr=lr, overlong_mode=mode))
                c.write(root / "logs/status.json", dict(phase="complete"))
                c.write(root / "checkpoints/policy-020/checkpoint.json", dict(updates=80))
                dev = dict(n=256, correct_count=hits, non_truncated_wrong_count=wrong, correct_mean_length=length)
                c.write(root / "evaluations/policy-020/summary.json", dict(dev_256=dev))

            for label, hits in zip(("3e-6", "5e-6", "1e-5"), (170, 185, 181)):
                arm("exp1_" + label, float(label), "none", hits, 10)
            arm("exp2_filter", 5e-6, "filter", 185, 12)
            arm("exp2_soft", 5e-6, "soft", 184, 5)
            self.assertEqual(select_best.best("exp1"), "5e-6")
            self.assertEqual(select_best.best("exp2"), "none")
            arm("exp2_filter", 5e-6, "filter", 185, 9)
            self.assertEqual(select_best.best("exp2"), "filter")
            arm("exp2_soft", 5e-6, "soft", 186, 10)
            self.assertEqual(select_best.best("exp2"), "soft")

            # Equal accuracy and error counts: length, then LR, then none > soft > filter.
            arm("exp2_filter", 5e-6, "filter", 185, 10)
            arm("exp2_soft", 5e-6, "soft", 185, 10)
            self.assertEqual(select_best.best("exp2"), "none")
            arm("exp1_5e-6", 5e-6, "none", 185, 10, 4600)
            self.assertEqual(select_best.best("exp2"), "soft")
            arm("exp2_filter", 5e-6, "filter", 185, 10, 4400)
            self.assertEqual(select_best.best("exp2"), "filter")
            arm("exp2_filter", 5e-6, "filter", 185, 10, None)
            self.assertEqual(select_best.best("exp2"), "soft")
            arm("exp1_3e-6", 3e-6, "none", 185, 10, 4700)
            self.assertEqual(select_best.best("exp1"), "5e-6")
            arm("exp1_3e-6", 3e-6, "none", 185, 10, 4600)
            self.assertEqual(select_best.best("exp1"), "3e-6")

    def test_sampling_cap(self):
        from scripts.rlvr.sampling.scheduler import config as engine_config, graph_cap, sampling_config
        from scripts.rlvr.runtime import c

        cfg = engine_config(config("--compact_graph", "--vllm_kv_cache_dtype", "fp8", "--max_num_seqs", "48"))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(sampling_config(root, cfg, 12), cfg)
            for cap in (48, 52, 56, 60, 64):
                c.write(root / "sampling_cap.json", dict(from_round=14, max_num_seqs=cap))
                self.assertEqual(sampling_config(root, cfg, 12), cfg)
                result = sampling_config(root, cfg, 13)
                self.assertEqual(result["max_num_seqs"], cap)
                self.assertEqual(result, graph_cap(cfg, cap))
                self.assertEqual(cfg["max_num_seqs"], 48)
            self.assertEqual(result["compact_graph_extra"], [56, 64])
            (root / "logs").mkdir(exist_ok=True)
            (root / "logs/fallback.jsonl").touch()
            self.assertEqual(sampling_config(root, cfg, 13), cfg)

    def test_eval_handoff(self):
        from collections import deque
        from scripts.rlvr.sampling.scheduler import next_eval_queue

        def queue(remaining, issued=32):
            return SimpleNamespace(stop=False, todo=deque(range(remaining)),
                                   rows=range(32), state={"issued": issued})

        queues = dict(dev=queue(8), greedy=queue(1), probe=queue(2))
        self.assertEqual(next_eval_queue(queues, "greedy"), "greedy")
        queues["greedy"].stop = True
        self.assertEqual(next_eval_queue(queues), "probe")
        queues["probe"].todo.clear()
        self.assertEqual(next_eval_queue(queues), "dev")
        queues["dev"].todo.clear()
        self.assertIsNone(next_eval_queue(queues))
        queues["probe"].state["issued"] = 0
        self.assertEqual(next_eval_queue(queues), "probe")

    def test_first_wave(self):
        from scripts.rlvr.sampling.scheduler import initial_quota

        q = SimpleNamespace(meta=dict(balance_eval=True, group=4), rows=range(32), done={})
        cfg = dict(max_num_seqs=64)
        self.assertEqual(initial_quota(q, cfg), [8, 8, 8, 8])
        q.done = {1: 1, 2: 2}
        self.assertEqual(initial_quota(q, cfg), [8, 8, 7, 7])
        q.rows = range(100)
        self.assertEqual(initial_quota(q, cfg), [16] * 4)
        q.meta.pop("balance_eval")
        self.assertEqual(initial_quota(q, cfg), [0] * 4)

    def test_pressure(self):
        from scripts.rlvr.protection import Guard, lower, pressure, restore
        from scripts.rlvr.sampling.scheduler import config as engine_config, Engines
        from scripts.rlvr.runtime import append

        a = config("--vllm_kv_cache_dtype", "fp8")
        cfg = engine_config(a)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            guard = Guard(root, "fixture", 23552, 300)
            guard.check([23552, 23769, 23551, 24000], [300, 400, 600, 300])
            with self.assertRaises(MemoryError):
                guard.check([1, 1, 1, 1], [900, 299, 901, 902])
            old = dict(cfg, enforce_eager=True)
            append(root / "logs/fallback.jsonl", dict(reason="MemoryError: rollout VRAM", next=old))
            self.assertEqual(restore(root, old, a), cfg)
            engine = Engines(root, a)
            for key, x in [
                ("gpu_memory_utilization", 0.88),
                ("gpu_memory_utilization", 0.85),
                ("max_num_seqs", 56),
                ("max_num_seqs", 48),
                ("max_num_batched_tokens", 8192),
                ("compact_graph", True),
                ("enforce_eager", True),
            ]:
                before = engine.cfg.copy()
                engine.fallback("simulated torch.cuda.OutOfMemoryError", "sample", before)
                self.assertEqual(engine.cfg, dict(before, **{key: x}))
            self.assertEqual(lower(engine.cfg)["max_num_seqs"], 40)
            self.assertTrue(pressure("CUDA out of memory."))
            self.assertFalse(pressure("tokenizer error"))

    def test_guard(self):
        from scripts.rlvr.training.trainer import kill
        from scripts.rlvr.bank import read

        a = config()
        ref = dict(tis_clamped_frac=0.01, tis_abs_delta_mean=0.01, tis_abs_delta_p99=0.05)
        self.assertFalse(drift(ref, ref, a))
        for key in ref:
            self.assertTrue(drift(ref, dict(ref, **{key: 0.2}), a))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FloatingPointError):
                kill(Path(d), "non-finite loss", snapshot={"optimizer_step": 3})
            self.assertEqual(read(Path(d) / "halt.json")["snapshot"]["optimizer_step"], 3)
        self.assertAlmostEqual(alg.learning_rate(a, 1), 5e-7)
        self.assertAlmostEqual(alg.learning_rate(a, 10), 5e-6)

    def test_probe(self):
        m = alg.entropy_metrics([torch.arange(100.0)])
        self.assertEqual([m["entropy_bottom80"], m["entropy_top20"], m["entropy_top5"]], [39.5, 89.5, 97.0])
        k = dict(key=dict(input_sha256="x"), ids=[1], length=1, reward=1, truncated=False)
        self.assertEqual(compare([k], [dict(k, ids=[1, 2])])["first_divergent_token_idx"], 1)
        self.assertEqual(dev_metrics([k, dict(k, reward=0)])["non_truncated_wrong_count"], 1)


if __name__ == "__main__":
    unittest.main()
