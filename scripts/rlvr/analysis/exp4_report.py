"""Exp4 continuation dev and probe only. Run after successful completion."""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.rlvr.bank import RUNS, checkpoint_record, rollout_path

import itertools
import json
import statistics as st
from collections import Counter
from pathlib import Path


if __name__ == "__main__":
    root = RUNS / "exp4_soft05_g4_40r"


    def read(path):
        return json.loads(path.read_bytes())


    def folder(base, phase, i):
        dirs = [d for d in (base / "evaluations").glob(f"policy-{i:03}/{phase}") if (d / "summary.json").exists()]
        [d] = dirs
        m = read(d / "queue.json")["meta"]
        assert m["engine"]["kv_cache_dtype"] == "auto"
        assert (m["temperature"], m["group"]) == ((1, 4) if phase == "probe" else (0, 1))
        return d


    lines = []


    def add(s):
        lines.append(s + "\n")


    def table(header, rows):
        columns = header.split()

        def row(vals):
            assert len(vals) == len(columns)
            return "| " + " | ".join(map(str, vals)) + " |"

        add("\n".join([row(columns), row(["---"] * len(columns))] + [row(r) for r in rows]))


    def pct(x):
        return f"{x:.2%}"


    def fmt(x):
        return f"{x:.6g}"


    status = read(root / "logs/status.json")
    assert status["phase"] == "complete" and status["round"] == 40
    cfg = read(root / "configs/config.json")
    ref = RUNS / "exp2_soft"
    assert {k for k, v in cfg.items() if read(ref / "configs/config.json").get(k) != v} == {
        "run",
        "rounds",
        "overlong_penalty_factor",
        "eval_rounds",
    }
    assert cfg["overlong_penalty_factor"] == 0.5 and cfg["eval_rounds"] == [20, 30, 40]
    runs = [
        ("S0", RUNS / "baseline_s0", 0),
        ("Exp2 Soft 1.0", ref, 20),
    ] + [(f"Exp4 {i:03}", root, i) for i in cfg["eval_rounds"]]
    add(
        "# Gemma 4 12B-IT · Exp4 轻惩罚与延长训练\n\n完成于 "
        + status["at"]
        + "（北京时间） · continuation 纯符号方程变换"
    )
    add("""## 1. 实验设置

    从 mixed QLoRA checkpoint-10000（S0）独立训练。Exp2 Soft 使用 1.0 最大扣分，20 轮。Exp4 使用 0.5，40 轮。两组 RL 的起始游标为 1039，采用固定随机种子。Exp4 的三个检查点来自同一次训练。与 Exp2 比较第 20 轮时训练步数相同，实际硬件和预算见末节。

    每题 T=1 采样 4 条，按预设顺序选取 16 个原始奖励有对有错的组。每轮 64 条，1 个 PPO epoch、4 批各 16 条，共 160 步、640 个入选组、2,560 条回答。严格正确要求未截断、状态 VALID 且去掉首尾空白的 Final 与标准答案的 boxed 表示完全一致。长度结束或末 token 非 106 均标为截断，基础分为 0。所有回答按实际生成长度在单题预算最后 2,048 token 线性扣分，耗尽预算扣 0.5。最大上下文 8,704 token，含输入。

    奖励减组均值，不除以标准差。PPO 裁剪区间 [0.80, 1.28]，TIS [0.5, 2.0]。old_logp 单条前向，按全局有效回答 token 归一化。AdamW8bit，β=(0.9, 0.99)，权重衰减 0，预热 10 步后固定学习率 3e-6。仅使用 continuation 开发集与固定探针。""")
    dev = {}
    pairs = {}
    rows = []
    probes = []
    entropy = []
    evperf = []
    for label, p, i in runs:
        e = read(p / f"evaluations/policy-{i:03}/summary.json")
        d = dev[label] = e["dev_256"]
        f = folder(p, "dev", i)
        items = pairs[label] = {}
        from scripts.rlvr.evaluation.checks import load
        for x in load(f):
            key = x["key"]
            idx = key["sample_id"], key["input_sha256"]
            assert idx not in items
            items[idx] = "C" if x["reward"] else "T" if x["truncated"] else "W"
        assert len(items) == 256 and items.keys() == pairs["S0"].keys()
        counts = Counter(items.values())
        c, t, w = [counts[k] for k in "CTW"]
        assert [c, t, w] == [
            d[k]
            for k in ["correct_count", "truncated_fail_count", "non_truncated_wrong_count"]
        ]
        rows.append(
            [
                label,
                c,
                pct(c / 256),
                256 - c,
                t,
                w,
                round(d["correct_mean_length"], 1),
                round(d["wrong_mean_length"], 1),
            ]
        )
        if not i:
            continue
        g = read(folder(p, "greedy", i) / "summary.json")
        r = read(folder(p, "probe", i) / "summary.json")
        assert g["completed"] == r["completed"] == 32
        probes.append(
            [
                label,
                g["hits"],
                g["truncated"],
                pct(e["changed_output_ratio"]),
                round(e["first_divergent_token_idx"], 1),
                r["hits"],
                e["truncated"],
                pct(e["pass_at_4"]),
                pct(e["mixed_rate"]),
            ]
        )
        entropy.append(
            [
                label,
                e["entropy_tokens"],
                *[fmt(e["entropy_" + k]) for k in ["mean", "bottom80", "top20", "top5"]],
            ]
        )
        if p == root:
            for phase in ("greedy", "probe", "dev"):
                folder_i = folder(p, phase, i)
                prof = read(folder_i / "profile.json")
                evperf.append(
                    [
                        label,
                        phase,
                        len(prof["cards"]),
                        round(prof["tokens_per_sec"], 1),
                        sum(x["preempted_seqs"] for x in prof["cards"]),
                        round(prof["rollout_prefill_and_decode_sec"], 1),
                    ]
                )


    def score(name):
        d = dev[name]
        return (
            -d["correct_count"],
            d["non_truncated_wrong_count"],
            d["correct_mean_length"] or float("inf"),
        )


    best = min([k for k, p, i in runs if p == root], key=score)
    add(
        "## 2. dev_256 · T=0，每题一次\n\n按开发集正确数、较少未截断错、较短正确平均长度依次选优，完全并列取较早轮次。选中 **"
        + best
        + "**。长度单位为生成 token。此集合用于选优，未使用封存测试集。"
    )
    table("实验 正确 正确率 错误 截断失败 未截断错 正确平均长度 错误平均长度", rows)
    add(
        "### 同题变化矩阵\n\n按题目 ID 与输入 SHA-256 配对。C 为正确，T 为截断失败，W 为未截断错误。每行共 256 道。"
    )
    rows = []
    for label, p, i in runs[:2]:
        h = Counter((x, pairs[best][key]) for key, x in pairs[label].items())
        rows.append(
            [label + " → " + best] + [h[k] for k in itertools.product("CTW", repeat=2)]
        )
    table("实验 C→C C→T C→W T→C T→T T→W W→C W→T W→W", rows)
    s0 = read(folder(root, "greedy", 0) / "summary.json")
    add(
        "## 3. 固定 32 题探针\n\n本次 S0 贪心正确 "
        + str(s0["hits"])
        + " 题，截断 "
        + str(s0["truncated"])
        + " 题。各策略输出变化以各自实验的 S0 为参照。首处分歧为变化样本的平均 token 索引。随机采样 T=1，每题 4 条。Pass@4 为至少一次答对的题目比例。"
    )
    table(
        "实验 贪心正确/32 贪心截断 变化率 首处分歧 随机正确/128 随机截断 Pass@4 混合组比例",
        probes,
    )
    table("实验 熵统计token数 平均熵(nat) 低80% 高20% 高5%", entropy)
    add(
        "## 4. 动态采样和训练统计\n\n仅使用正式检查点引用的采样目录。组分布覆盖全部完成组，包含未入选组。截断率分母为完成组数乘 4。"
    )
    steps = [json.loads(s) for s in (root / "logs/steps.jsonl").read_text().splitlines()]
    assert [x["optimizer_step"] for x in steps] == list(range(1, 161))
    sampling = []
    optim = []
    diag = []
    perf = []
    details = []
    settings = []
    for i in range(1, 41):
        ck = checkpoint_record(root, i)
        f = rollout_path(root, ck["sampling"])
        q = read(f / "summary.json")
        assert (
            ck["updates"] == 4 * i
            and len(q["chosen"]) == 16
            and sum(q["histogram"]) == q["completed"]
        )
        m = read(f / "queue.json")["meta"]
        cfg = m["engine"]
        b = read(f / "profile.json")
        assert m["group"] == 4
        details.append((q, b))
        settings.append(
            (
                len(b["cards"]),
                cfg["kv_cache_dtype"],
                cfg["max_num_seqs"],
                cfg["gpu_memory_utilization"],
                not cfg["enforce_eager"],
            )
        )
    for lo, hi in [(1, 20), (21, 40), (1, 40)]:
        seg = f"{lo}–{hi}"
        block = details[lo - 1 : hi]
        xs = steps[4 * (lo - 1) : 4 * hi]
        hist = [sum(q["histogram"][j] for q, b in block) for j in range(5)]
        cut = sum(q["truncated"] for q, b in block)
        sampling.append(
            [seg, sum(hist), 16 * len(block), *hist, cut, pct(cut / (4 * sum(hist)))]
        )

        def total(k):
            return sum(x[k] for x in xs)

        optim.append(
            [
                seg,
                total("global_valid_tokens"),
                round(total("neg_adv_token_mass") / total("pos_adv_token_mass"), 4),
                *[
                    fmt(total(k) / len(xs))
                    for k in (
                        "clip_frac_low",
                        "clip_frac_high",
                        "tis_clamped_frac",
                        "rel_param_update",
                    )
                ],
            ]
        )
        diag.append(
            [
                seg,
                *[
                    fmt(fn(x[k] for x in xs))
                    for k in ("approx_kl_old_new", "pre_clip_grad_norm")
                    for fn in (st.mean, st.median, max)
                ],
                ",".join(
                    str(x["optimizer_step"])
                    for x in xs
                    if x["approx_kl_old_new"] > 0.01 or x["pre_clip_grad_norm"] > 0.2
                )
                or "无",
            ]
        )
        perf.append(
            [
                seg,
                round(st.mean(b["tokens_per_sec"] for q, b in block), 1),
                round(
                    sum(sum(x["tokens"] for x in b["cards"]) for q, b in block)
                    / sum(b["rollout_prefill_and_decode_sec"] for q, b in block),
                    1,
                ),
                sum(x["preempted_seqs"] for q, b in block for x in b["cards"]),
                round(sum(b["rollout_prefill_and_decode_sec"] for q, b in block), 1),
            ]
        )
    table("轮次 完成组 入选组 0/4 1/4 2/4 3/4 4/4 截断回答 截断率", sampling)
    add(
        "负正比为有效 token 上的负优势绝对量之和除以正优势量之和。其后四列为各步算术平均，比例用小数。"
    )
    table("轮次 有效token 负正比 clip_low clip_high TIS裁剪率 参数相对更新量", optim)
    table("轮次 KL均值 中位数 最大值 裁剪前梯度均值 中位数 最大值 超阈值步号", diag)
    add("超阈值指 approx_kl_old_new > 0.01 或 pre_clip_grad_norm > 0.2。")
    table(
        "步号 轮次 KL 裁剪前梯度 负正比",
        [
            [
                x["optimizer_step"],
                x["round"],
                fmt(x["approx_kl_old_new"]),
                fmt(x["pre_clip_grad_norm"]),
                fmt(x["neg_pos_mass_ratio"]),
            ]
            for x in steps
            if x["approx_kl_old_new"] > 0.01 or x["pre_clip_grad_norm"] > 0.2
        ],
    )
    add(
        "## 5. 实际执行配置与性能\n\nRTX 4090 24 GB。Exp2 Soft 使用四卡和双卡，预算曾为 0.95、0.88 和 0.92。Exp4 的实际训练采样配置按队列记录分段。吞吐单位为 token/s，生成时间单位为秒，不含引擎启动。"
    )
    rows = []
    start = 1
    for setting, group in itertools.groupby(settings):
        end = start + len(list(group)) - 1
        profiles = [b for _, b in details[start-1:end]]
        rows.append([f"{start}–{end}", *setting,
                     round(st.mean(b["tokens_per_sec"] for b in profiles), 1),
                     sum(c["preempted_seqs"] for b in profiles for c in b["cards"])])
        start = end + 1
    table("训练轮次 卡数 KV 每卡并发上限 显存预算 CUDA图 平均吞吐 抢占", rows)
    add("前 6 轮使用 GPU0～3。第 7 轮开始前 GPU0 出现占用冲突，调度器两次尝试降低预算，均未派发回答。改用 GPU1、2 后，GPU1 出现其他进程，剩余显存降至 62 MiB，触发 300 MiB 保护。0.88 队列未派发，恢复 0.95 后从 policy-006 的第 24 步继续。三次中断均在第 7 轮更新前，保留错误与回退日志。吞吐只统计正式检查点引用的 profile。")
    table("训练轮次 各轮平均吞吐 总token/总生成时间 抢占 总生成时间", perf)
    add("评估使用 KV=auto。greedy、probe、dev 分别为贪心探针、随机探针和开发集。")
    table("检查点 评估 卡数 吞吐 抢占 生成时间", evperf)
    events = [
        json.loads(line) for line in (root / "logs/memory_events.jsonl").read_text().splitlines()
    ]
    used = {checkpoint_record(root, i)["sampling"] for i in range(1,41)}
    peaks = list({e["phase"]: e for e in events if e["event"] == "peak" and e["phase"] in used and min(e["peak_mib"]) > 0}.values())
    if peaks:
        table(
            "参与卡 训练采样GPU 峰值MiB 最低剩余MiB",
            [
                [
                    ",".join(map(str, devices)), gpu,
                    max(e["peak_mib"][i] for e in peaks if tuple(e["devices"]) == devices),
                    min(e["min_free_mib"][i] for e in peaks if tuple(e["devices"]) == devices),
                ]
                for devices in sorted({tuple(e["devices"]) for e in peaks})
                for i, gpu in enumerate(devices)
            ],
        )
    for name in ("fallback.jsonl", "errors.jsonl"):
        path = root / "logs" / name
        add(f"{name} 共 {len(path.read_text().splitlines()) if path.exists() else 0} 条。")
    add(
        "## 6. 数据来源\n\n相对目录为 outputs/rl/v3/。开发集来自 bank/dev_256.json。对照目录为 runs/baseline_s0、runs/exp2_soft。Exp4 来自 runs/exp4_soft05_g4_40r/ 下的 config.json、eval-020/030/040 对应 JSON、逐题结果、steps.jsonl、memory_events.jsonl 及 policy-*/checkpoint.json 指向的采样记录。启动与统计入口为 exp4_soft05.sh 和 exp4_report.py。"
    )
    target = RUNS / "gemma4-exp4-results.md"
    tmp = target.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(target)
    print(target.resolve())
