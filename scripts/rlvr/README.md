# 在线 RLVR（V3）

## 目录

| 路径 | 作用 |
|---|---|
| `run.py` | 单次实验协调器：采样 → 训练 → 可选开发集评估，冻结 `config.json` 并校验 checkpoint |
| `options.py` | CLI 默认值、互斥/边界校验与实验配置兼容层 |
| `runtime.py` | GPU/进程启动、torchrun、监控、训练器调用 |
| `compat.py` | 最小公共运行时：环境变量、原子写、锁、严格奖励、GPU 检查 |
| `bank.py` | 冻结题池读取与历史 checkpoint 定位 |
| `sampling/queueing.py` | 题序/队列、动态补采样、逐题锁与答案记录校验 |
| `sampling/scheduler.py` | vLLM 引擎进程生命周期、评估池和资源退化阶梯 |
| `sampling/engine.py` | 每卡一个 vLLM 进程：FP8 KV、紧凑 CUDA Graph、LoRA 重载与抢占反馈 |
| `training/objective.py` | Token-Level 损失、组相对优势、TIS、PPO 裁剪、DDP 全局 Token 归一化 |
| `training/trainer.py` | 每轮一个 torchrun：old_logp 冻结、漂移检查、更新、保存与审计 |
| `evaluation/` | 开发集/探针指标、选模、封存集与 mixed 最终评估 |
| `analysis/` | 离线的训练/评估记录报告与 RLVR 优势/截断机制审计（含 `supplementary_rlvr.py`） |
| `launch/` | 四卡实验启动脚本；Python 通过 `GEMMA_RL_PYTHON` 指定 |

## 运行前必须准备

完整 GPU 流程需要本地冻结资产，它们不随公开仓库分发：

- `GEMMA_RL_BANK`：`train.json` / `dev_256.json` / `probe.json` / `manifest.json` 构成的冻结题池；
- `GEMMA_SFT_ROOT`：S0 `checkpoint-10000`、生成配置和评估目录；
- `GEMMA_RL_RUNS_ROOT`：新 run 的输出目录（默认 `runs/rlvr`，已被 `.gitignore` 排除）；
- `GEMMA_SFT_TRIAL_DIR`：本地 SFT 辅助工具目录（供 `train_full` 加载量化基座与优化器配置）；
- 两个 Python 环境：`GEMMA_RL_PYTHON`（训练）与 `GEMMA_RL_VLLM_PYTHON`（vLLM 0.32.0+cu129）；
- 四个物理 GPU 的 UUID，或 `GEMMA_RL_GPU_UUIDS`（为空时尝试用 `nvidia-smi` 自动读取，CPU 环境回退为占位值）。

```bash
export GEMMA_RL_BANK=/path/to/frozen/bank
export GEMMA_SFT_ROOT=/path/to/local/sft-artifacts
export GEMMA_RL_RUNS_ROOT=/path/to/runs/rlvr
export GEMMA_RL_PYTHON=/path/to/train-env/bin/python
export GEMMA_RL_VLLM_PYTHON=/path/to/vllm-env/bin/python
export GEMMA_RL_GPU_UUIDS=GPU-...,GPU-...,GPU-...,GPU-...
export GEMMA_SFT_TRIAL_DIR=/path/to/local/mixed_trial_100steps
export GEMMA_MODEL_SNAPSHOT=/path/to/local/gemma-4-12b-snapshot

python scripts/rlvr/run.py --help
bash scripts/rlvr/launch/exp4_soft05.sh --help
# 默认由 tmux 托管。若需前台运行，使用下行。
GEMMA_RL_DETACHED=1 bash scripts/rlvr/launch/exp4_soft05.sh
```

`run.py` 会冻结本次 CLI 配置；同一个 `--run` 换参数会被拒绝，必须换 run 名。FP8 TIS 漂移会阻止本次更新，协调器切换到 auto KV 并重新采样。截断率或格式率连续越界、非有限梯度时，训练器写 `halt.json` 并停止，协调器不会自动忽略这些信号。

## CPU 测试

```bash
# 仓库根目录
GLOO_SOCKET_IFNAME=lo CUDA_VISIBLE_DEVICES="" \
python -B -m unittest discover -s tests/rlvr -v

# TCP 受限时可使用 PyTorch 2.6 测试专用的四线程进程组，同样校验所有梯度。
GEMMA_TEST_DDP_BACKEND=threaded CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/rlvr -v
```

测试不访问模型、网络或验证集文件。覆盖：

- 组相对优势、0/1 奖励下的 `filter/none/soft` 目标差异；
- Token-Level TIS 权重、对称/非对称 PPO 裁剪与梯度方向；
- 动态补采样的队列恢复、逐题完成状态和部分组拒绝；
- 截断/格式熔断只基于非截断分母；
- 紧凑 CUDA Graph 的并发档位配置与 `select_best` 并列规则；
- CPU DDP（4 进程 Gloo）与单进程参考梯度的等价性。

## 设计约定

- **固定题序与有效组**：训练组必须同时包含成功和失败回答，才提供非零组相对优势。全对/全错组在奖励塑形前直接排除；协调器按冻结顺序补发下一波，凑不够目标组数就拒绝更新。
- **每轮一个 PPO epoch**：回答按 loss mask 分层拆分到 mini-batch；当前策略每轮重新采样，不保留 replay buffer。
- **TIS 与 PPO clip 是两层修正**：TIS 修正 vLLM 采样端与 PyTorch 训练端的数值差异；PPO clip 约束同一批轨迹被拆成多个 mini-batch 后的新旧策略偏移。
- **回答级 → Token-Level**：每条回答的平均损失不再等权；分母使用全局未过滤 Token 数，反传前乘 `world_size × 本地 Token / 全局 Token` 抵消 DDP 梯度平均。
- **显存策略**：OOM 时按预算 → 并发 → batched tokens → graph → eager → KV dtype 的顺序退化；Sleep Mode 在本实验显存条件下占用过高，采用安全关闭 + Adapter 重载。
- **评估协议**：continuation 使用严格 Thinking/Final Verifier；mixed 使用冻结全文评分。两套口径分列，不互换。

## 运行说明

- CPU 回归测试可直接独立运行，用于验证数值目标、队列恢复、截断熔断、DDP 归一化与调度逻辑；完整 GPU 训练与采样需配置上述本地冻结题池、基座权重及双环境路径。
- `analysis/` 与 `evaluation/final_eval/` 面向离线实验记录与汇总分析，运行前按脚本提示配置对应的本地 run 目录。
- `training/baseline.py` 为历史回放辅助模块；主流程公共运行时已统一收口至 `compat.py`。
