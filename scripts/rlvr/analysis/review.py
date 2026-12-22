"""Rebuild the local review from committed round directories. No model imports or inference."""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import ast
import json
import statistics
import subprocess
from pathlib import Path
from scripts.rlvr.bank import HERE, BANK, REPO_ROOT, RUNS, read, sha
from scripts.rlvr.options import parser

runs = RUNS
legacy = runs / "legacy"
dry = runs / "dry"
report = RUNS / "review.md"
out = []
put = out.append


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.8g}"
    return str(x).replace("|", "／")


def table(labels, rows):
    keys = labels.split()
    put(
        "| "
        + " | ".join(keys)
        + " |\n|"
        + "---|" * len(keys)
        + "\n"
        + "\n".join("| " + " | ".join(map(fmt, row)) + " |" for row in rows)
    )


def raw(text, kind=""):
    put("\n```" + kind + "\n" + text.rstrip() + "\n```")


def lines(path):
    if path.exists():
        with path.open() as f:
            for l in f:
                yield json.loads(l)


def snippets(file, names):
    path = next(HERE.rglob(file))
    text = path.read_text()
    selected = []
    for item in ast.parse(text).body:
        if getattr(item, "name", None) in names.split():
            i = min([item.lineno] + [d.lineno for d in getattr(item, "decorator_list", [])])
            selected.append(
                f"# {file} L{i}–{item.end_lineno}\n" + "\n".join(text.splitlines()[i - 1 : item.end_lineno])
            )
    raw("\n\n".join(selected), "python")


def inventory():
    put("## 1. 路径、差异与复现")
    files = sorted([*HERE.rglob("*.py"), *(REPO_ROOT / "tests/rlvr").glob("*.py"), *HERE.glob("launch/*.sh")])
    put("代码与文档采用绝对路径。每题结果、锁、权重和日志按目录列出，文末有完整文件清单。")
    raw("\n".join(map(str, [*files, report, *sorted(BANK.iterdir()), legacy, dry])))
    cmd = subprocess.run(["git", "diff", "--stat"], cwd=HERE, text=True, capture_output=True)
    put(f"在项目内执行 `git diff --stat` 的退出码为 {cmd.returncode}。")
    raw(cmd.stdout.strip() or cmd.stderr.strip() or "工作区无未暂存差异。")
    put(
        "训练环境为 Python 3.12.12，推理使用独立的 vLLM 0.32.0。按 GPU UUID 固定 0–3。旧版测试从同一模型和新训练池相同偏移开始，在独立目录用原采样、损失与更新代码运行一次。"
    )
    raw(
        f'cd "{REPO_ROOT}"\nGLOO_SOCKET_IFNAME=lo CUDA_VISIBLE_DEVICES="" python -sB -m unittest discover -s tests/rlvr -v',
        "bash",
    )
    put(
        "同名配置冻结，重新执行会验证并复用已提交的结果。各正式入口调用 detached.sh 自动在独立 tmux 中运行。重连可使用 tmux -L gemma4rl ls 查看。Exp1 三档学习率，Exp2 对照过滤与软惩罚，Exp3 对照 G=8 和 G=4。后两项默认读取前序 20 轮、80 步完整开发集结果，按正确数降序、非触顶错误升序及较低学习率选优。可显式传 BEST_LR 和 BEST_MODE。若熔断，不能把未跑完的臂当作最优。"
    )
    for f in sorted(HERE.glob("launch/*.sh")):
        put("**" + f.name + "**")
        raw(f.read_text(), "bash")
    put("### run.py 的参数与默认值")
    table(
        "CLI 默认值 选项或类型",
        [
            (
                a.option_strings[0],
                "必填" if a.required else a.default,
                ", ".join(map(str, a.choices))
                if a.choices
                else a.option_strings[-1]
                if isinstance(a.default, bool)
                else a.type.__name__
                if a.type
                else "str",
            )
            for a in parser()._actions
            if a.dest != "help"
        ],
    )
    put(
        "rounds 按采样轮，warmup_steps 按更新数。eval_every=0 仅末轮评估。gpu_limit_mib 是每卡告警线。min_free_mib=300 是剩余空间下限。原配置缺失的新字段按默认值补齐，原始 config.json 和检查点哈希不改。pinned_offload 只在首轮提交后评估复制成本。关闭 snake 使用原贪心负载分配。旧版严格对照使用 baseline.py，单独关闭某一新特性不等于复现旧版。"
    )
    put("### 数据证据")
    raw((BANK / "manifest.json").read_text(), "json")
    put(
        "沿用 v2 冻结的 continuation 纯符号算术池。对 37,424 条记录检查结构、源行、题号和输入摘要唯一。保留原 32 题探针及 256 题终测，尾部按原比例交错的 256 题独立作开发集，含 31 道 short。训练池 36,880 题，默认从历史游标 1,039 开始。只复用生成协议和配置，未向 mixed 正式验证集提交请求。"
    )
    raw((runs / "cpu-tests.log").read_text())
    put("上面的 KILL SWITCH 来自隔离的故障注入。")


def metrics(ck):
    steps = [m for _, rec in ck for m in rec["metrics"]]
    put("## 2. 更新和评估")
    put(
        "按已原子提交的 checkpoint.json 汇总，完整记录见 runs/dry/steps.jsonl。重试时以已提交权重内的指标为准。clip_frac 按越界计，active_clip_frac 按实际改变目标计。ratio_abs_shift 是比率与 1 之差的绝对值均值。"
    )
    for fields in (
        "round mini_batch optimizer_step lr loss rel_param_update pre_clip_grad_norm global_valid_tokens format_valid_rate",
        "optimizer_step clip_frac_low clip_frac_high active_clip_frac ratio_abs_shift approx_kl_old_new",
        "optimizer_step tis_abs_delta_mean tis_abs_delta_p99 tis_clamped_low_frac tis_clamped_high_frac tis_clamped_frac",
        "optimizer_step pos_adv_token_mass neg_adv_token_mass neg_pos_mass_ratio truncated_filtered_count filtered_tokens filtered_token_frac",
    ):
        table(fields, [[r[k] for k in fields.split()] for r in steps])
    put("### 同轨迹反事实检查")
    put(
        "每轮用本轮实际选中的同一批有效组重算负正优势 Token 质量比。三列依次为标准差标准化不滤、只减均值不滤、只减均值加过滤。质量按优势绝对值乘长度汇总，不代表向量梯度范数。TIS 统计含过滤前的所有回答。"
    )
    rows = []
    bank = read(BANK / "train.json")
    for path, rec in ck:
        folder = dry / rec["sampling"]
        info = read(folder / "summary.json")
        q = read(folder / "queue.json")
        assert q["meta"]["direction"] == "forward"
        mass = [[0.0, 0.0] for _ in range(3)]
        masked = valid = count = 0
        for i in info["chosen"]:
            order = bank[info["cursor"] + i]["order"]
            group = [read(folder / f"{order}-{j}.json") for j in range(q["meta"]["group"])]
            rewards = [x["reward"] for x in group]
            for x in group:
                adv = x["reward"] - statistics.mean(rewards)
                cut = x["finish_reason"] == "length" or x["ids"][-1] != 106
                if cut:
                    masked += x["length"]
                    count += 1
                else:
                    valid += x["length"]
                for acc, v in zip(mass, [adv / statistics.pstdev(rewards), adv, adv * (not cut)]):
                    acc[int(v < 0)] += abs(v) * x["length"]
        assert valid == sum(x["global_valid_tokens"] for x in rec["metrics"])
        assert masked == sum(x["filtered_tokens"] for x in rec["metrics"])
        assert count == sum(x["truncated_filtered_count"] for x in rec["metrics"])
        assert mass[2] == [
            sum(x[k] for x in rec["metrics"]) for k in ["pos_adv_token_mass", "neg_adv_token_mass"]
        ]
        rows.append(
            [
                rec["round"],
                info["completed"],
                info["histogram"],
                info["consumed"],
                count,
                valid,
                masked,
                *[n / p for p, n in mass],
            ]
        )
    table("轮 完整组 0到G答对分布 前缀长度 过滤条数 实际分母 过滤Token pstdev none filter", rows)
    put("### 探针与开发集")
    put(
        "评估单位为轮末策略，不将一个检查点的数值复制到各 mini-batch。熵使用 T=1、G=4 自采样轨迹，由训练端逐位置重算完整词表条件熵，按所有生成位置排序，单位 nat。T=0 比较含终止符的完整 ID 序列，首分歧从 0 开始，仅在发生变化的题中求均值。开发集按严格 Final、格式、Turn End 判定。"
    )
    aux = []
    for f in sorted(dry.rglob("profile.json")):
        folder = f.parent
        if folder.name.startswith(("round-", "calibrate")):
            continue
        info = read(f)
        summary = read(folder / "summary.json")
        aux.append(
            [
                folder.name,
                summary["hits"],
                summary["truncated"],
                [r["answers"] for r in info["cards"]],
                info["rollout_prefill_and_decode_sec"],
                info["rollout_tail_idle_sec"],
            ]
        )
    table("评估目录 正确回答 截断数 各卡回答量 采样秒 尾差秒", aux)
    put(
        "固定小题池在四卡首次抢领时分配不均。本次实测沿用原动态队列。新增 --balance_eval 按未完成题数均分首波，超出容量后继续动态派发，默认关闭，已做 CPU 配额测试，未测 GPU 提速。"
    )
    for f in sorted(dry.glob("evaluations/policy-*/summary.json")):
        data = read(f)
        table(
            "检查点 指标 值",
            [(f.stem, k, v) for k, v in {**data, **data.pop("dev_256", {})}.items() if k != "dev_256"],
        )
    if not list(dry.glob("evaluations/policy-*/summary.json")):
        put("暂无已完成的整套评估。")
        for f in dry.glob("evaluations/policy-*/probe/entropy.json"):
            raw(f.read_text())
    return steps, rows


def perf(ck):
    put("## 3. 实测性能与瓶颈")
    put(
        "同一主机单调时钟，GPU 使用 nvidia-smi 500 ms 采样。速度按引擎生成 Token 总数除以首卡就绪至末卡结束的墙钟时间，包含最终取消的部分生成。利用率为窗口内四卡平均值。启动取最慢卡，尾差为各卡末次解码时刻之差，未扣除投机生成。耗时单位秒，列独立测量，不能相加推算总墙钟。旧版模型加载包含原探针，旧版无单独 old_logp。"
    )
    from scripts.rlvr.analysis.comparison import row

    comparisons = []
    profiles = []
    cards = []
    peaks = []
    for root in [legacy, dry]:
        samples = list(lines(root / "logs/gpu.jsonl"))
        if not samples:
            continue
        peaks.append([root.name, *[max(v for _, i, v, _ in samples if i == g) for g in range(4)]])
        for profile in (
            [legacy / "rollout.json"] if root == legacy else sorted(root.glob("rollouts/round-*/profile.json"))
        ):
            if not profile.exists():
                continue
            info = read(profile)
            start = min(r["ready"] for r in info["cards"])
            end = max(r["last"] for r in info["cards"])
            label = profile.parent.name
            util = []
            for gpu, r in enumerate(info["cards"]):
                u = [v for t, i, _, v in samples if i == gpu and start <= t <= end]
                util += u
                cards.append(
                    [
                        label,
                        gpu,
                        r["tokens"],
                        r.get("completed_tokens"),
                        r["running_seqs_mean"],
                        r["running_seqs_peak"],
                        r["preempted_seqs"],
                        r["swapped_seqs"],
                        statistics.mean(u) if u else None,
                        r.get("sleep_mib"),
                    ]
                )
            comparisons.append(row(root, profile, info, samples, statistics.mean(util)))
            trains = read(profile.parent / "train.json") if (profile.parent / "train.json").exists() else []
            if isinstance(trains, dict):
                trains = [trains]
            profiles.append(
                [
                    label,
                    info["tokens_per_sec"],
                    statistics.mean(util) if util else None,
                    *[
                        info[k]
                        for k in [
                            "vllm_init_or_wake_sec",
                            "rollout_prefill_and_decode_sec",
                            "rollout_tail_idle_sec",
                        ]
                    ],
                    *[
                        max([r[k] for r in trains], default=None)
                        for k in [
                            "train_load_sec",
                            "old_logp_forward_sec",
                            "train_backward_step_sec",
                            "save_ckpt_sec",
                        ]
                    ],
                ]
            )
    table(
        "配置 四卡tok/s 利用率% 各卡峰值MiB 各卡KV容量Token 抢占次数 生成秒 含初始化秒 TIS均值 p99 越界比例",
        comparisons,
    )
    put(
        "仅列出成功收齐的完整批次。KV 容量来自各卡就绪前的 vLLM 日志。第一行是旧队列、旧损失和 40 并发的端到端基准。第二行与其同起点、同游标，改变了调度及 KV 精度。第三行是第 4 次更新后的策略和新题目。三行不能单独归因于 FP8 或 Graph。TIS 以各自策略、入选的 64 条回答及双边界重算，旧版单边 TIS 另保存在旧版检查点。"
    )
    table("阶段 tok/s GPU均值% 初始化或唤醒 采样 尾差 加载 old_logp 反传更新 保存", profiles)
    table("阶段 GPU 引擎Token 完成Token running均值 running峰值 preempted swapped 利用率% 睡眠MiB", cards)
    put(
        "V1 未提供 swapped 计数时留空。抢占按事件累计，同一序列可重复。下表分别给出全过程设备采样峰值及训练端 PyTorch reserved 峰值，采样可能漏过瞬时峰值。23 GiB 为 23,552 MiB。"
    )
    table(
        "范围 GPU0_MiB GPU1_MiB GPU2_MiB GPU3_MiB",
        peaks + [[p.name, *rec["peak_reserved_mib"]] for p, rec in ck],
    )
    return profiles, peaks


def compatibility():
    put("## 4. 兼容性、回退和错误证据")
    put(
        "初筛为同一 SFT 起点的 4 道训练题，每题 4 条、每条至多 512 Token，不能代表长上下文。完整 FP8 rollout 在任何梯度更新前再次检查。触发阈值为越界占比超过 3%，或均值超过 max(0.02, 2×参考)，或 p99 超过 max(0.10, 2×参考)。"
    )
    for f in [
        dry / "configs/config.json",
        dry / "configs/calibration.json",
        dry / "configs/effective.json",
        dry / "logs/status.json",
        dry / "halt.json",
        legacy / "rollouts/round-001/tis.json",
        *sorted(dry.glob("rollouts/round-*/alignment.json")),
        *sorted(dry.glob("rollouts/round-*/tis.json")),
        *sorted(dry.glob("rollouts/round-*/pinned.json")),
    ]:
        if f.exists():
            put(str(f))
            raw(json.dumps(read(f), ensure_ascii=False, indent=2), "json")
    put(
        "Pinned Memory 试验只测首轮更新后已注册参数、缓冲区与优化器张量往返并比对。独立 torchrun 退出时释放锁页内存，NF4 的非注册量化状态也需要随模型保留，未启用跨轮主机常驻。"
    )
    put("### 日志和回退栈")
    put(
        "首次初始化误用原生 GemmaTokenizer 触发 max_token_id 异常，改为 llm.get_tokenizer()。暂停旧初始化后重新校准。level=1 休眠释放 16.14 GiB 后仍占 6045 MiB，超出 1800 MiB 的休眠门槛。四卡退出时均记录 cumem_allocator.cpp:249 的 CUDA invalid argument，未进入唤醒和跨轮热切换，未试 level=2。原先第一轮 Graph 因 GPU1 达 23769 MiB 触发旧的 23 GiB 保护，转用独立 Eager 目录。首轮提交后按授权暂停并更新策略，第二次在尚未派题时移入 tmux。KeyboardInterrupt 对应主动切换。两次早期 tmux 启动显示 server exited unexpectedly，已改用显式 Bash 并核验独立进程树。CPU 测试中的模拟 OOM 不计入 GPU 故障。"
    )
    put(
        "23 GiB 以上记录告警并继续，实际剩余低于 300 MiB 或 CUDA OOM 依次降至 0.88、0.85、56、48、8192、精简捕获档位、Eager。采样按配置摘要隔离，失败尝试不混入训练和完整轮吞吐。"
    )
    raw("\n".join(json.dumps(x) for x in lines(dry / "logs/memory_events.jsonl")) or "暂无显存事件", "jsonl")
    for f in [dry / "logs/fallback.jsonl", dry / "logs/errors.jsonl"]:
        for obj in lines(f):
            put(str(f))
            raw(str(obj))
            for k in ("reason", "trace"):
                if k in obj:
                    raw(obj[k])
    for folder in (legacy, dry):
        for f in sorted(folder.glob("logs/*.log")):
            logs = f.read_text(errors="replace").splitlines()
            facts = [
                l[:450]
                for l in logs
                if any(
                    t in l
                    for t in (
                        "verified name",
                        "GPU KV cache size:",
                        "effective config",
                        "Graph capturing finished",
                        "sleep mode freed",
                        "FlashInfer kernels are disabled",
                    )
                )
            ]
            if facts and f.name == "workers.log":
                put(str(f))
                raw("\n".join(dict.fromkeys(facts)))
            stacks = [
                i
                for i, l in enumerate(logs)
                if "Traceback (most recent call last)" in l
                or "ERROR " in l
                or "OutOfMemoryError:" in l
                or "CUDA Error:" in l
            ]
            if stacks:
                put(f"原始日志 {f}，以下摘录含首个异常至最后异常后 40 行。")
                raw("\n".join(logs[max(0, min(stacks) - 1) : max(stacks) + 41]))
    put("### 额外环境与测试记录")
    put("静态检查首次报未使用导入和锁变量，已改为显式重导出和保留锁句柄。运行时环境未安装 Ruff，使用独立的 Ruff 可执行文件检查 v3，未安装依赖。第一轮结束切换控制器时当前 Python 缺少 os.pidfd_open，改用 PID、启动时间、工作目录及命令行核验。第一次清理临时日志的强制删除命令被工具拒绝，随后用普通删除清理本次测试文件。训练与评估输出均保留。")
    put("首次探查时也遇到错误的 v2/policy_loss.py 相对路径，实际使用的是 v1/sampling_v2/policy_loss.py。vLLM 提示 FlashInfer cubin 缺失和部分内核在运行时编译。工作进程和训练端的完整标准输出与异常均保存在 runs/{legacy,dry}/logs/workers.log、run.log 和 update.log。")
    put("### 原始更新记录")
    raw(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in lines(dry / "logs/steps.jsonl")) or "尚无记录",
        "jsonl",
    )


def source():
    put("## 5. 逐行复核代码")
    put("### 一维概率、双边 TIS、非对称裁剪、过滤与全局分母")
    snippets(
        "objective.py",
        "targets projection forward_tokens frozen_weights clipped Objective freeze_old masses backward",
    )
    snippets("trainer.py", "run")
    put("### 无偏前缀选择与调度")
    snippets("queueing.py", "select Coordinator")
    snippets("scheduler.py", "initial_quota Engines")
    snippets("protection.py", "lower Guard restore")
    snippets("engine.py", "generate")
    put("### 探针与拆分统计")
    snippets("objective.py", "entropy_metrics")
    snippets("checks.py", "compare dev_metrics probe_metrics")
    put("## 6. 文件清单")
    put("本次 v3 目录文件的完整路径，包含逐题结果和锁。学习日志路径见第一节。")
    put("<details><summary>展开绝对路径</summary>")
    raw("\n".join(map(str, sorted({report} | {p for p in HERE.rglob("*") if p.is_file()}))))
    put("</details>")


def main():
    ck = [(p.parent, read(p)) for p in sorted(dry.glob("checkpoints/policy-*/checkpoint.json"))]
    for path, rec in ck:
        assert all(sha(path / k) == v for k, v in rec["files"].items())
    inventory()
    steps, mass = metrics(ck)
    profiles, peaks = perf(ck)
    compatibility()
    source()
    out.insert(
        0,
        "# Gemma 4 12B-IT · continuation 在线 RLVR 四卡技术审查\n\n"
        + f"已提交 {len(ck)} 轮、{len(steps)} 次更新。以下以本机日志和已提交权重为准，空值表示未测或该阶段无此接口。\n\n"
        + conclusions(steps, mass, profiles),
    )
    report.write_text("\n\n".join(out) + "\n")
    print(report.resolve())
    print(profiles, peaks, mass)


def conclusions(steps, mass, profiles):
    if len(steps) != 8 or len(mass) != 2 or len(profiles) != 3:
        return "仍在验收。请按已提交的轮数解读以下记录。"
    final = dry / "evaluations/policy-002/summary.json"
    alignment = next(dry.glob("rollouts/round-001/alignment.json"), None)
    if alignment:
        r = read(alignment)
        replay = f"对第一轮首批 {r['tokens']} 个有效位置做固定权重回放，批量旧概率的越界比例为 {r['batched']:.8%}，单条无梯度旧概率为 {r['singleton']:.8%}。回放不修改历史训练结果。"
    else:
        replay = "首批数值回放尚待核验。"
    dev = "开发集与探针仍在评估。"
    if final.exists():
        e = read(final)
        d = e["dev_256"]
        dev = f"开发集严格正确 {d['correct_count']}/256，触顶失败 {d['truncated_fail_count']}，非触顶错误 {d['non_truncated_wrong_count']}。探针高熵 20% 均值 {e['entropy_top20']:.5f} nat。贪心 32 题中有 7 条完整序列变化，2 个 Final 文本变化，1 题从错变对。未单独测量 SFT 起点的 dev 正确率，不能从本次结果推断能力提升。"
    return f"""## 验收结论及待确认事项

**两轮、八步均已落盘，性能目标在完整 Graph 轮达到，算法验收有未通过项。** 从 checkpoint-10000 开始，每轮取 16 个混合组，每组 4 条，每个 mini-batch 16 条。四路独立 vLLM 后接四卡 DDP。两轮都只跑一个 PPO epoch，按优化器更新次数预热，8 次更新的学习率从 5e-7 升至 4e-6，尚未到达设定峰值。没有启动 20 轮实验。

1. **性能。** 三次成功采样按同一口径分别达到 {profiles[0][1]:.1f}、{profiles[1][1]:.1f}、{profiles[2][1]:.1f} tokens/s。Graph 轮平均 GPU 利用率 {profiles[2][2]:.2f}%，该轮实测最低剩余 425 MiB，后续探针最低 409 MiB。全程日志未发现实际 CUDA OOM、DDP 死锁或非有限训练指标。第二轮采样完成，未触发新保护。利用率是采样窗口内有 GPU 工作的时间比例，不能当作计算单元占用率。即便如此，Graph 轮仍有 187 次抢占。后续建议先在完全固定的策略和题单上单变量比较 56 与 64 并发，同时看每个入选组的秒数。
2. **首批越界未通过。** 两轮首次更新前分别有 {steps[0]["clip_frac_low"] + steps[0]["clip_frac_high"]:.6%} 和 {steps[4]["clip_frac_low"] + steps[4]["clip_frac_high"]:.6%} 的 Token 超界。后续各步有非零偏移和实际裁剪，但偏移和首批噪声同量级，不能将全部裁剪归因于更新。{replay} 逐条回放仍有 1 个位置越界。下一步核查索引 28 的梯度模式、注意力内核及数值精度，不手动改写比率。
3. **过滤分母通过，平衡目标未通过。** 独立用每条轨迹检查终止符和长度，合计排除 {sum(m[4] for m in mass)} 条回答、{sum(m[6] for m in mass):,} 个 Token。两轮负正质量比分别为 {mass[0][-1]:.3f} 与 {mass[1][-1]:.3f}，已偏向正优势。全滤会移除负样本中的大量 Token，均值仍包含这些零奖励。建议保留 none、soft 对照，不在本次运行中改奖励。
4. **熔断风险。** 完整组格式有效率 {steps[0]["format_valid_rate"]:.2%} 和 {steps[4]["format_valid_rate"]:.2%}，已连续两轮低于 90%。若继续且第三轮仍低，更新前将停止。20 轮脚本保留此门槛，可能无法跑满。建议先区分协议失败与长度耗尽再决定是否调整门槛。
5. **评估。** {dev}
6. **稳定性边界。** 训练更新有全局梯度与权重摘要检查，断点以完整轮为单位。半轮退出时会重放该轮更新，不能仅按 JSONL 最大步号恢复。锁页试验未实现跨轮常驻。休眠保留显存过多，本次采用冷重载。当前只有两轮，无法确认长期稳定性或排除奖励投机。"""


if __name__ == "__main__":
    main()

__all__ = [
    "fmt",
    "inventory",
    "raw",
    "snippets",
    "table",
]
