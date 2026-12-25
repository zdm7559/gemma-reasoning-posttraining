# mixed QLoRA SFT 与 mixed 全量评估

## 入口

| 文件 | 作用 |
|---|---|
| `train_full.py` | 单轮 mixed QLoRA 公共逻辑：冻结基座加载、LoRA 校验、优化器/调度器、检查点保存与恢复 |
| `train_ddp.py` | DDP 入口：每卡一个进程，全局有效批量 16，按全局监督 Token 加权 |
| `vllm_support.py` | vLLM worker extension、进程标题和 LoRA Adapter 身份/哈希校验 |
| `evaluate_base.py` | mixed 全量验证的逐题评分、严格协议诊断与报告汇总 |
| `resume_validation_vllm.py` | 跨卡共享 journal 的 vLLM 评估入口，支持按题号恢复与复用 |
| `verifier.py` | 原始 Token-ID Thinking/Final 顺序状态机 Verifier |
| `supplementary_analysis.py` | SFT 分题型拆解、A/B/C 三口径评分复算与反事实配对构造/打分（CPU） |
| `supplementary_infer.py` | 基于 NF4 + PEFT 的可断点续跑贪心推理脚本（用于反事实配对实测） |

训练配置摘要见 [`configs/sft/training.json`](../../configs/sft/training.json)，评估解码摘要见 [`configs/sft/evaluation.json`](../../configs/sft/evaluation.json)。完整运行产物（22 万条数据、权重、逐题预测和日志）不随公开仓库分发。

## 训练目标

- 基座固定为 Gemma 4 12B-IT revision `43c9d014b231474fa7212dbb48a762566c2b255d`，NF4 双重量化 + BF16 计算 + SDPA + 梯度检查点；LoRA `r=32`、`alpha=32`、`dropout=0.05`，注入 328 个模块，共 131,137,536 个可训练参数。
- 220,000 条 mixed train、1 轮、单条微批、跨卡共 16 次反向传播、全局有效批量 16、13,750 个优化步。数据顺序来自 seed 42 的物理行号置换。
- 损失是 assistant 监督 Token 上的因果交叉熵；题面、padding 和被屏蔽位置不计分。多卡时，每个样本的 token 均值先乘以 `world_size × 本地监督 Token / 全局监督 Token` 再反传，抵消 DDP 的梯度平均，保证与单进程的全局 Token 加权等价。
- 保存同时校验 Adapter 配置、张量名称/形状、权重哈希、优化器状态、调度器、RNG 和采样游标；支持 `--check` 做 CPU 梯度等价检查。

## CPU 梯度等价检查

模块导入、帮助查询及 CPU 梯度检查可直接脱离 GPU 与本地数据运行。以下命令构造不等长合成样本，校验 DDP 梯度与单进程全局 Token 加权参考梯度的一致性：

```bash
# 单机 CPU 检查使用回环地址，避免 torchrun 依赖本机主机名解析
PET_LOCAL_ADDR=127.0.0.1 GLOO_SOCKET_IFNAME=lo python scripts/sft/train_ddp.py --check --gpus 0,1
PET_LOCAL_ADDR=127.0.0.1 GLOO_SOCKET_IFNAME=lo python scripts/sft/train_ddp.py --check --gpus 0,1,2,3
```

## 环境与路径

训练侧记录环境：Python 3.12.12、PyTorch 2.6.0+cu124、Transformers 5.18.0、PEFT 0.21.2、bitsandbytes 0.48.2。vLLM 评估使用独立的 vLLM 0.32.0+cu129 环境。安装依赖：

```bash
pip install -e ".[train]"
# 需要 vLLM 评估时再安装
pip install -e ".[infer]"
```

路径全部可通过环境变量覆盖：

```bash
export GEMMA_SFT_ROOT=/path/to/local/sft-artifacts
export GEMMA_SFT_TRIAL_DIR=/path/to/local/mixed_trial_100steps
export GEMMA_SFT_DATA=/path/to/local/outputs/data
export GEMMA_MODEL_SNAPSHOT=/path/to/local/gemma-4-12b-snapshot

python scripts/sft/train_ddp.py --gpus 0,1 --output /path/to/new-run
```

- `GEMMA_SFT_ROOT` 指向 SFT 产物根目录（包含参考 Adapter、tokenizer 与评估目录）；`--output` 指向新运行目录，两者可以不同。
- `GEMMA_SFT_TRIAL_DIR` 指向本地 SFT 辅助工具目录；`GEMMA_SFT_DATA` 指向冻结 mixed 数据。
- `train_ddp.py` 默认使用 `--gpus 0,1,2,3`，启动前执行 GPU 占用、显存、数据哈希与配置一致性检查；`--check` 走 CPU 梯度对照。
