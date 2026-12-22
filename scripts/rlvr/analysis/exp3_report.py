"""Offline Exp3 (group size) report builder."""

if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.rlvr.bank import RUNS, checkpoint_record, rollout_path
from pathlib import Path
import json, statistics as st, collections as co, itertools


if __name__ == "__main__":
    R = lambda p: json.loads(Path(p).read_text())
    exp3 = RUNS / "exp3_g8"
    assert R(exp3 / "logs/status.json")["phase"] == "complete"
    assert R(exp3 / "checkpoints/policy-020/checkpoint.json")["updates"] == 80
    out = []


    def add(x):
        out.append(x + "\n")


    def table(h, rows):
        h = h.split()
        t = ["| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
        for row in rows:
            assert len(row) == len(h), row
            t.append("| " + " | ".join(map(str, row)) + " |")
        add("\n".join(t))


    names = ["S0", "Soft G4", "Soft G8"]
    roots = dict(
        zip(
            names,
            map(
                Path, [RUNS / "baseline_s0", RUNS / "exp2_soft", RUNS / "exp3_g8"]
            ),
        )
    )


    def folder(p, pat):
        [d] = list((p / "evaluations").glob(pat))
        return d


    def records(d):
        from scripts.rlvr.evaluation.checks import load
        yield from load(d)


    pct = lambda a: f"{a:.2%}"
    fmt = lambda a: f"{a:.6g}"
    add(
        """# Gemma 4 12B-IT · Exp3 组大小实验结果

    数据截至 """
        + R(exp3 / "logs/status.json")["at"]
        + """（北京时间） · continuation 纯符号方程变换 · 在线 RLVR

    ## 1. 实验范围与评分

    S0 是 `google/gemma-4-12B-it` 在 mixed 上进行 QLoRA 微调得到的 `checkpoint-10000`。两组 RL 均从 S0 独立开始，使用 Exp1 选出的学习率 3e-6。Soft G4 复用 Exp2 Soft，Soft G8 为 Exp3，均评估最终 `policy-020`。

    continuation 冻结训练池有 36,880 题，开发集 256 题，固定探针 32 题。下表只使用开发集和探针，不含 continuation 最终测试集或 mixed 正式验证集。开发集用于选优，每个配置只有一次训练结果。

    最大上下文为 8,704 token，含输入。生成因长度结束或末 token 不为 106 时记为截断。严格正确要求未截断、状态为 VALID，且 Final 去掉首尾空白后与 `\\boxed{标准答案}` 一致。以下长度均以生成 token 计。

    ## 2. dev_256 · T=0，每题一次"""
    )
    E = {}
    D = {}
    rows = []
    eng = []
    for n, p in roots.items():
        e = E[n] = R(p / "evaluations" / ("policy-000/summary.json" if n == "S0" else "policy-020/summary.json"))
        d = e["dev_256"]
        f = folder(p, "policy-*/dev")
        m = R(f / "queue.json")["meta"]
        assert m["temperature"] == 0
        z = D[n] = {}
        for x in records(f):
            k = x["key"]
            idx = (k["sample_id"], k["input_sha256"])
            assert idx not in z
            z[idx] = "C" if x["reward"] else "T" if x["truncated"] else "W"
        c, t, w = [list(z.values()).count(i) for i in "CTW"]
        assert (
            len(z) == 256
            and z.keys() == D["S0"].keys()
            and [c, t, w]
            == [
                d[a]
                for a in [
                    "correct_count",
                    "truncated_fail_count",
                    "non_truncated_wrong_count",
                ]
            ]
        )
        rows.append(
            [
                n,
                c,
                pct(c / 256),
                256 - c,
                t,
                w,
                round(d["correct_mean_length"], 1),
                round(d["wrong_mean_length"], 1),
            ]
        )
        if n in names[1:]:
            a = m["engine"]
            b = R(f / "profile.json")
            eng.append(
                [
                    n,
                    len(b["cards"]),
                    a["kv_cache_dtype"],
                    a["max_num_seqs"],
                    a["gpu_memory_utilization"],
                    round(b["tokens_per_sec"], 1),
                    sum(x["preempted_seqs"] for x in b["cards"]),
                ]
            )
    table("实验 正确 正确率 错误 截断失败 未截断错 正确平均长度 错误平均长度", rows)
    add(
        "### 同题结果变化（题数）\n\n按题目 ID 与输入 SHA-256 配对，三组各 256 条，键集合一致。C 表示正确，T 表示截断失败，W 表示未截断错误。箭头从左侧实验指向右侧实验，每行合计 256。"
    )
    rows = []
    for a, b in [(a, names[-1]) for a in names[:-1]]:
        counts = co.Counter((D[a][k], D[b][k]) for k in D[a])
        rows.append(
            [a + " → " + b] + [counts[i] for i in itertools.product("CTW", repeat=2)]
        )
    table("实验 C→C C→T C→W T→C T→T T→W W→C W→T W→W", rows)
    add(
        "## 3. RL 训练方法\n\n每轮用当前策略以 T=1 采样，按预设顺序选混合组。G4 每题 4 条，入选 16 组。G8 每题 8 条，入选 8 组。两者每轮 64 条回答，每轮 4 个 mini-batch，每批 16 条，PPO epoch 为 1。20 轮共 80 步、1,280 条入选回答。按原始二元得分选组，随后使用 Soft 处理。截断基础奖励为 0，所有回答进入单题生成预算最后 2,048 token 后线性扣分，到上限扣 1 分，正确回答也适用。全部参与反传。"
    )
    add(
        "优势为处理后的奖励减组均值，不除以标准差。PPO 比率裁剪区间 [0.80, 1.28]，TIS 范围 [0.5, 2.0]，按全局有效回答 token 归一化。AdamW8bit，β 为 0.9 和 0.99，权重衰减 0，预热 10 步后固定学习率。起始游标 1039。"
    )
    rounds = []
    samp = []
    opt = []
    conf = []
    diag = []
    s0 = R(folder(roots["Soft G8"], "policy-000/greedy") / "summary.json")
    prior = R(folder(roots["Soft G4"], "policy-000/greedy") / "summary.json")
    pr = [
        [label, result["hits"], result["truncated"], "—", "—", "—", "—", "—", "—"]
        for label, result in [("S0（Exp2 复测）", prior), ("S0（Exp3 复测）", s0)]
    ]
    entropy = []
    for n in names[1:]:
        p = roots[n]
        cfg = R(p / "configs/config.json")
        assert cfg["lr"] == 3e-6 and cfg["overlong_mode"] == "soft"
        steps = list(map(json.loads, (p / "logs/steps.jsonl").read_text().splitlines()))
        assert [x["optimizer_step"] for x in steps] == list(range(1, 81))
        size = cfg["group_size"]
        assert size == (4 if n == "Soft G4" else 8)
        h = [0] * (size + 1)
        cut = hits = 0
        settings = []
        for i in range(1, 21):
            ck = checkpoint_record(p, i)
            d = rollout_path(p, ck["sampling"])
            q = R(d / "summary.json")
            a = R(d / "queue.json")["meta"]["engine"]
            b = R(d / "profile.json")
            assert len(q["chosen"]) * size == 64 and ck["updates"] == 4 * i
            assert sum(q["histogram"][j] * j for j in range(size + 1)) == q["hits"]
            assert len(q["histogram"]) == size + 1 and sum(q["histogram"]) == q["completed"]
            if size == 8:
                rounds.append(
                    [
                        i,
                        q["completed"],
                        len(q["chosen"]),
                        *q["histogram"],
                        pct(q["truncation_rate"]),
                        round(b["tokens_per_sec"], 1),
                        sum(c["preempted_seqs"] for c in b["cards"]),
                    ]
                )
            h = [u + v for u, v in zip(h, q["histogram"])]
            cut += q["truncated"]
            hits += q["hits"]
            settings.append(
                (
                    (
                        len(b["cards"]),
                        a["kv_cache_dtype"],
                        a["max_num_seqs"],
                        a["gpu_memory_utilization"],
                    ),
                    b,
                )
            )
        start = 1
        for key, g in itertools.groupby(settings, key=lambda x: x[0]):
            ss = [b for _, b in g]
            end = start + len(ss) - 1
            conf.append(
                [
                    n,
                    f"{start}–{end}",
                    *key,
                    round(st.mean(b["tokens_per_sec"] for b in ss), 1),
                    sum(c["preempted_seqs"] for b in ss for c in b["cards"]),
                ]
            )
            start = end + 1
        samp.append([n, sum(h), 1280 // size, *h, hits, cut, pct(cut / (size * sum(h)))])
        tot = lambda k: sum(x[k] for x in steps)
        opt.append(
            [
                n,
                tot("truncated_filtered_count"),
                tot("global_valid_tokens"),
                round(tot("neg_adv_token_mass") / tot("pos_adv_token_mass"), 4),
                *[
                    fmt(tot(k) / 80)
                    for k in [
                        "clip_frac_low",
                        "clip_frac_high",
                        "tis_clamped_frac",
                        "rel_param_update",
                    ]
                ],
            ]
        )
        diag.append(
            [
                n,
                *[
                    fmt(fun(x[k] for x in steps))
                    for k in ["approx_kl_old_new", "pre_clip_grad_norm"]
                    for fun in [st.mean, st.median, max]
                ],
                ",".join(
                    str(x["optimizer_step"])
                    for x in steps
                    if x["approx_kl_old_new"] > 0.01 or x["pre_clip_grad_norm"] > 0.2
                )
                or "无",
            ]
        )
    for n in names[1:]:
        p = roots[n]
        e = E[n]
        g = R(folder(p, "policy-020/greedy") / "summary.json")
        r = R(folder(p, "policy-020/probe") / "summary.json")
        pr.append(
            [
                n,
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
                n,
                e["entropy_tokens"],
                *[fmt(e["entropy_" + k]) for k in ["mean", "bottom80", "top20", "top5"]],
            ]
        )
    add(
        "## 4. 固定 32 题探针\n\n贪心为 T=0，每题一次。输出变化率以 S0 贪心输出为参照，首处分歧为发生变化的回答中首个不同 token 的平均索引。随机采样为 T=1，每题 4 条。Pass@4 统计至少一次正确的题目，混合组指同题有对有错。"
    )
    table(
        "实验 贪心正确/32 贪心截断 输出变化率 首处分歧 随机正确/128 随机截断 Pass@4 混合组比例",
        pr,
    )
    add("各实验输出变化率使用各自的 greedy-000 记录作参照。S0 只做贪心探针。两次 S0 复测的截断数有差异，原因未确定。")
    table("实验 熵统计token数 平均熵 低80% 高20% 高5%", entropy)
    add("熵以 nat 计，在模型自采样轨迹上计算。")
    add(
        "## 5. 训练采样与更新\n\n只统计 20 个正式检查点引用的采样目录。以下分布涵盖所有完成题组，包括未入选组。分母为完成组数乘 G，同一题可能跨轮重复。"
    )
    for size, row in zip([4, 8], samp):
        table(
            "实验 完成组 入选组 "
            + " ".join(f"{j}/{size}" for j in range(size + 1))
            + " 正确回答 截断回答 截断率",
            [row],
        )
    add("### Exp3 分轮采样")
    table(
        "轮 完成组 入选组 0/8 1/8 2/8 3/8 4/8 5/8 6/8 7/8 8/8 截断率 token/s 抢占", rounds
    )
    add(
        "以下只统计进入更新的回答。屏蔽数和有效 token 为 80 步合计，负正比为负优势绝对量与正优势量按有效 token 加权累加后的比值。其后四列为逐步算术均值，比例用小数。"
    )
    table("实验 屏蔽回答 有效token 负正比 clip_low clip_high TIS裁剪率 参数相对更新量", opt)
    table("实验 KL均值 KL中位数 KL最大值 裁剪前梯度均值 中位数 最大值 超阈值步号", diag)
    add(
        "KL 为 approx_kl_old_new。末列列出 KL > 0.01 或裁剪前梯度范数 > 0.2 的 optimizer_step。"
    )
    add(
        "## 6. 实际执行配置\n\n训练采样按正式轮次分段。并发为每卡上限，吞吐为各轮多卡合计生成速度的算术平均，单位 token/s。抢占为各卡累计次数。"
    )
    table("实验 轮次 卡数 KV 并发 显存预算 吞吐 抢占", conf)
    add("开发集评估使用 vLLM 0.32.0。下表为完整 dev_256 生成阶段的实测数据。")
    table("实验 卡数 KV 并发 显存预算 吞吐 抢占", eng)
    for n in names[1:]:
        p = roots[n]
        events = [
            len((p / "logs" / f).read_text().splitlines()) if (p / "logs" / f).exists() else 0
            for f in ("errors.jsonl", "fallback.jsonl")
        ]
        add(
            f"{n} 完成于 {R(p / 'logs/status.json')['at']}。错误日志 {events[0]} 条，回退日志 {events[1]} 条。"
        )
    add(
        "硬件为 RTX 4090 24 GB。卡数和显存预算以实际队列与 profile 为准。两组运行条件有差异。"
    )
    add(
        "## 7. 数据来源\n\n仓库路径以 `outputs/rl/v3/` 为起点。所有表格已内嵌，无需读取服务器文件。\n\n- 数据清单为 `bank/manifest.json`，开发集 SHA-256 为 `"
        + m["pool_sha"]
        + "`。\n- 起点目录为 `runs/baseline_s0/`，两组 RL 目录为 `runs/exp2_soft/` 和 `runs/exp3_g8/`。\n- S0 读取 `eval-000.json`，其余读取 `eval-020.json`。逐题核对使用 `dev-*/`，固定探针来自 `greedy-020-*/` 和 `probe-020-*/`。\n- 训练来源包括 `steps.jsonl`、`policy-*/checkpoint.json` 及其引用的 `summary.json`、`queue.json`、`profile.json`。实现见 `objective.py`、`queueing.py`、`checks.py`。"
    )
    doc = "\n".join(out)
    target = Path("gemma4-exp3-results.md")
    tmp = target.with_suffix(".md.tmp")
    tmp.write_text(doc, encoding="utf-8")
    tmp.replace(target)
    print(target.resolve())
