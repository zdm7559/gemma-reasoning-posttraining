# Gemma 4 12B-IT 推理能力后训练：Long-CoT SFT 与在线 RLVR

**Gemma 4 12B-IT 在 1,424 题全量验证集上的准确率从 3.30% 提升到 90.80%。** 项目覆盖六类推理任务的轨迹合成、QLoRA 监督微调和在线 RLVR，四卡整轮采样吞吐达到约 2,363 tok/s。

[实验对照](docs/RESULTS.md) · [补充验证](docs/RESULTS.md#深度补充验证与审计) · [通道协议](docs/PROTOCOL.md) · [CPU 测试](#复现与测试) · [训练代码](scripts/)

## 项目背景与核心问题

这是一个**无外部工具下从少量示例反推隐藏变换规则的结构化推理任务**。模型需要在 8,704 token 的总预算内，从若干输入/输出示例中归纳出隐藏规则或数字映射，完成位操作、方程变换、数字系统、重力物理、文本解密和单位换算六类题目。

项目关注如何在固定生成预算内完成长推理，分别跟踪答案正确率、截断次数和采样吞吐。

实验先用确定性求解器程序化合成可验证的 Long-CoT 轨迹，对 Gemma 4 12B-IT 做 QLoRA 微调；再从 mixed SFT 的 `checkpoint-10000` 出发，面向 continuation 纯符号方程难例开展在线 RLVR 优化。开发集、封存测试集和 mixed 全量验证集分开评估，避免数据泄漏与选模过拟合。

## 实验指标选摘

硬件平台为 **4×RTX 4090（24GB）**，采用**纯 PyTorch DDP + vLLM 显存受限训推协同**（SFT 支持 1/2/4 卡 DDP，在线 RLVR 全程四卡运行）。

| 阶段 | 数据（题数） | 结果 | 说明 |
|---|---|---|---|
| Base | mixed 全量验证集（1,424） | 47/1,424 = **3.30%** | 零样本基座 |
| SFT S0 | mixed 全量验证集（1,424） | 1,293/1,424 = **90.80%** | 6 类确定性求解器合成 220K Long-CoT；NF4 QLoRA `r=32`；全局监督 Token 加权 DDP |
| RLVR 开发集 | continuation `dev_256`（256） | 177→186 题，**69.14% → 72.66%** | 哈希零重叠纯符号方程难例开发集 |
| RLVR 封存集 | continuation sealed（256） | 截断次数 63 → 32（**降 49.2%**），严格准确率 71.09% → 70.31%（McNemar `p=0.754`） | 固定生成预算，独立封存测试集 |
| RLVR mixed | mixed 全量验证集（1,424） | 1,290/1,424 = **90.59%** | 全量验证集抗遗忘校验 |

开发集用于训练阶段选模，封存集用于独立评估截断改善与精度变化，mixed 验证集用于检验跨题型保持；完整 RLVR 消融表（学习率 / 超长策略 / 组大小 / 轮次）与工程测量见 [docs/RESULTS.md](docs/RESULTS.md)。

### 补充验证选摘（[docs/RESULTS.md](docs/RESULTS.md#深度补充验证与审计)）

- **SFT 严格评分与题型拆解**：在 1,424 题上切换至 Token-ID 严格 Final（口径 B）与严格 RLVR 盒（口径 C）后，Base 从 3.30% 降至 **0.63% / 0.00%**，S0 仍稳守 **90.73% / 90.31%**（0 格式错误），SFT 净提升反扩至 **+90.10 / +90.31 pp**；S0 全部 61 题截断 100% 集中于纯符号方程。
- **隐藏规则反事实配对验证**：求解器构造 100 对 / 200 题零歧义同输入反事实题对，S0 配对全对率达 **77.0%**（单位换算 **92.0%**、0 同答；数字方程 **62.0%**），200 题 0 截断、0 协议违规。
- **RLVR 机制与截断审计**：在 Exp4 实际入选组（640 组 / 2,560 回答）上离线同分布复算（与 `steps.jsonl` 误差 `0.000000`），证实 `Soft=0.5` 将前 20 轮优势反转压至 **0.00%**、`filter` 会清空 **50.31%** 题组负反馈、`pstdev` 放大极端组最高 **2.79×**；`dev_256` 8 策略 2,048 条预测中 **100.0%** 截断为 `finish_reason=="length"` 真实触顶。

## 系统架构

```mermaid
flowchart LR
  subgraph SYNTH["数据合成"]
    A["6 类确定性求解器"] --> B["Jinja2 Long-CoT 模板"]
    B --> C["220K mixed / 140K continuation 可验证轨迹"]
  end
  subgraph SFT["离线 SFT"]
    C --> D["NF4 QLoRA r=32"]
    D --> E["全局监督 Token 加权 DDP"]
    E --> F["S0: checkpoint-10000"]
  end
  subgraph RLVR["在线 RLVR"]
    F --> G["vLLM 组采样: 每题 4 条, T=1"]
    G --> H["严格 Thinking/Final Verifier + 动态补采样"]
    H --> I["Token-Level 损失 + TIS + 软超长惩罚"]
    I --> J["LoRA 策略更新"]
    J --> G
  end
  F --> K["mixed 1,424 全量验证"]
  J --> L["continuation dev 256 / sealed 256"]
```

## 关键技术亮点

### 1. 确定性求解器与 Long-CoT 数据合成

- 六类题目分别由独立求解器处理：位操作逐列枚举有限规则；numeric24 在规则目录与优先级配置下做全局模式分配；纯符号方程走 V8 候选表、首层锚点与残差分支搜索；数字系统/单位/重力用 Decimal 展开；替换密码用字符双射与词表约束补全。[生成管线](gemma_reasoning/src/gemma_reasoning/generate/pipeline.py) · [V8 搜索](gemma_reasoning/src/gemma_reasoning/solver/symbol/symbol_search.py) · [numeric24](gemma_reasoning/src/gemma_reasoning/solver/numeric/rule_ranking.py) · [求解器说明](gemma_reasoning/README.md)
- 模板只渲染求解器已经得到的结构化步骤和答案，不在模板里发明目标值；因此 220K 条 mixed 和 140K 条 continuation 轨迹可以逐条对照求解器复核。目标格式包含完整 Thinking、Final、`\boxed{answer}` 与 Turn End。

### 2. QLoRA SFT 与全局监督 Token 加权 DDP

- 冻结 NF4 双重量化基座，LoRA `r=32`、`alpha=32`、`dropout=0.05`，向 328 个模块注入 131,137,536 个可训练参数；BF16 计算、SDPA、梯度检查点，单条微批、全局有效批量 16。[训练配置](configs/sft/training.json) · [SFT 入口](scripts/sft/train_full.py) · [DDP 入口](scripts/sft/train_ddp.py)
- 每个样本的交叉熵是“监督 Token 均值”。多卡时 DDP 会再对梯度求平均，所以反传前乘 `world_size × 本地监督 Token / 全局监督 Token`，等价于在全局 Batch 上按有效 Token 加权，而不是把各卡局部均值简单平均。CPU 双进程合成检查的梯度最大绝对差为 2.22×10⁻¹⁶，第 8,001 步两卡 LoRA 权重哈希一致。
- `vllm_support.py` 负责 LoRA Adapter 身份与文件哈希校验，以及评估 worker 的进程标题；这些检查在加载动态 LoRA 前阻止错配权重。[vllm_support.py](scripts/sft/vllm_support.py)

### 3. 组相对在线 RLVR：Token-Level 损失、动态补采样与 Soft Overlong 惩罚

- 参考 DAPO / Dr.GRPO 的公开思路，但不直接照搬全部技巧：continuation 纯符号题池按源行、题号、输入 SHA-256 与结构指纹排重，`train 36,880 / dev 256 / probe 32 / sealed 256` 四个分区在 ID、输入哈希和结构指纹上零重叠；以同一组 4 条回答的组内相对优势更新，使用 Token-Level 损失；按冻结题序动态补采样，直到凑够 16 个同时含正确与错误的组；对进入末尾 2,048 token 缓冲区的回答（包括正常结束的回答）使用线性 Soft Overlong 惩罚，而不是简单过滤 negative 样本（过滤会改变正负优势 Token 的比例）。[目标函数](scripts/rlvr/training/objective.py) · [训练器](scripts/rlvr/training/trainer.py) · [动态队列](scripts/rlvr/sampling/queueing.py) · [实验配置](configs/rlvr/exp4_soft05_g4_40r.json)
- 每个 token 的损失由 TIS 权重、PPO 非对称裁剪和组内优势共同决定；全局有效 Token 分母先跨 rank all-reduce，再按 `world_size × 本地 Token / 全局 Token` 缩放。配置了截断率、非截断格式率、clip 比例和非有限梯度的熔断门控。

### 4. 跨引擎 TIS 与漂移回退

- vLLM 采样端与 PyTorch 训练端对同一段 token 的 log-probability 不完全一致。训练器在每轮更新前用训练端重算 `old_logp`，与采样时记录的 `lp` 做差，停止梯度后裁剪到 `[0.5, 2.0]` 的 TIS 权重区间。早期逐 Token `|Δlog p|` 均值约 0.001（记录为 0.001235），平均修正权重 0.99986。[TIS 实现](scripts/rlvr/training/objective.py) · [奖励与兼容层](scripts/rlvr/compat.py)
- FP8 KV 需要先用 auto KV 做校准；若 TIS 裁剪比例超过 3%，或绝对偏差均值、P99 超出[校准阈值](scripts/rlvr/evaluation/checks.py)，训练器在优化器更新前返回，协调器自动回退到 auto KV 并重采样。这样不会把跨引擎数值漂移误当成策略更新。

### 5. Thinking / Final 状态机 Verifier

- 直接检查原始 Token ID 的顺序状态机，而不是统计控制标签出现次数：开启 Thinking（`100, 45518, 107`）→ 推理 → 关闭（`101`）→ Final → Turn End（`106`）。RLVR 奖励要求通道 `VALID`、正常结束且 Final 精确匹配标准盒，防止“草稿里写对但未交卷”“重开 Thought”“触顶回退抓数字”等输出拿分。[协议说明](docs/PROTOCOL.md) · [评估集成入口](scripts/sft/evaluate_base.py)
- [状态机 Verifier 实现](scripts/sft/verifier.py) 与 [对抗样例单元测试](tests/rlvr/test_verifier.py) 可脱离 GPU 独立运行验证（设置 `GEMMA_PUBLIC_VERIFIER=1` 即可启用）。

### 6. 显存受限的采样工程

- 两套独立 Python 环境分别承载训练和 vLLM；vLLM 进程按物理 GPU 固定、按 question 级锁写盘，轮次间安全释放引擎、重载 LoRA Adapter 并校验哈希。FP8 KV 降低缓存占用；紧凑 CUDA Graph 只捕获实测用到的 1/8/16/32/48 档，避免为多余 scheduler bucket 预留显存。[引擎](scripts/rlvr/sampling/engine.py) · [调度器](scripts/rlvr/sampling/scheduler.py) · [显存策略](scripts/rlvr/protection.py)
- 四卡整轮端到端采样吞吐由 BF16 KV + Eager 的约 **656 tok/s** 提升至 FP8 KV + 紧凑 CUDA Graph 的约 **2,363 tok/s**（**3.6×**）；稳态 48 路并发峰值吞吐约 3,051 tok/s。

## 仓库结构

```text
.
├── README.md
├── pyproject.toml
├── gemma_reasoning/                  # 6 类确定性求解器、Jinja2 模板、数据合成、测试
│   ├── src/gemma_reasoning/
│   │   ├── solver/{bit,numeric,symbol,quantity,text}
│   │   └── generate/{problem_generator,pipeline,settings}.py
│   ├── templates/                    # 各题型推理模板
│   ├── configs/                      # 生成与 numeric24 优先级配置
│   ├── scripts/assemble_shards.py    # JSONL 分片合并
│   └── tests/test_pipeline.py
├── scripts/
│   ├── sft/                          # train_full / train_ddp / vllm_support / 评估与补充验证入口
│   └── rlvr/                         # runtime、sampling、training、evaluation、analysis
│       ├── compat.py / runtime.py    # 环境、GPU/进程、跨引擎兼容层
│       ├── sampling/                 # vLLM engine / scheduler / queueing
│       ├── training/                 # objective / trainer / baseline
│       ├── evaluation/               # 指标、选模、最终冻结评估
│       ├── analysis/                 # 离线对照、反事实与 RLVR 机制审计
│       └── launch/                   # 四卡启动脚本
├── configs/
│   ├── sft/                          # 训练与评估参数（脱敏摘要）
│   └── rlvr/                         # 各实验冻结配置
├── tests/rlvr/                       # RLVR CPU 数值与队列回归
└── docs/
    ├── RESULTS.md                    # 脱敏结果表、RLVR 消融与 5 项深度补充验证
    └── PROTOCOL.md                   # Thinking/Final 协议与 Verifier 边界
```

本地 `data/`、`reference_eval/`、`outputs/`、模型权重、日志、JSONL、ZIP 和题池文件均通过 [.gitignore](.gitignore) 排除，不在公开 Git 提交中。公开仓库只保留轻量代码、配置、文档和测试。

## 环境安装

验证环境为 Python 3.12.12；训练侧记录为 PyTorch 2.6.0+cu124、Transformers 5.18.0、PEFT 0.21.2、bitsandbytes 0.48.2，采样侧为独立的 vLLM 0.32.0+cu129 环境。依赖分为核心、训练、vLLM 采样和开发可选组：

```bash
python -m venv .venv
source .venv/bin/activate

# 只运行求解器和 CPU 测试
pip install -e .

# 训练侧（QLoRA、Transformers、PEFT、bitsandbytes）
pip install -e ".[train]"

# vLLM 采样/评估侧；建议在独立环境中安装匹配的 CUDA 版本
pip install -e ".[infer]"
```

## 复现与测试

### 1. 求解器 CPU 测试（无需 GPU / 私有数据）

```bash
(cd gemma_reasoning && PYTHONPATH=src:. python -B -m unittest discover -s tests -v)
```

依赖本地 `data/` 的测试会在数据缺失时跳过，而不是伪造 fixture。

### 2. RLVR CPU 测试（无需 GPU / 私有数据）

```bash
# 在仓库根目录
GLOO_SOCKET_IFNAME=lo CUDA_VISIBLE_DEVICES="" \
python -B -m unittest discover -s tests/rlvr -v
```

覆盖 Token-Level 目标、TIS 权重与裁剪、Soft Overlong 惩罚、组相对优势、截断/格式熔断、DDP 全局 Token 归一化、队列恢复、采样并发配置和 `select_best` 规则。

若环境禁止回环套接字，可以用 PyTorch 2.6 的线程进程组运行相同的四 rank 数值断言。常规环境默认使用 Gloo。

```bash
GEMMA_TEST_DDP_BACKEND=threaded CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/rlvr -v
```

### 3. 训练与评估入口

[求解器示例](gemma_reasoning/README.md)、[SFT 入口](scripts/sft/README.md) 与 [RLVR 入口](scripts/rlvr/README.md) 均可独立阅读。以下帮助命令无需下载权重。

```bash
python -m scripts.sft.train_ddp --help
python -m scripts.rlvr.run --help
```

完整训练与在线 RLVR 需准备本地基座模型权重、冻结数据集与历史检查点，通过环境变量指定路径后启动：

```bash
export GEMMA_SFT_ROOT=/path/to/local/sft-artifacts
export GEMMA_SFT_TRIAL_DIR=/path/to/local/mixed_trial_100steps
export GEMMA_SFT_DATA=/path/to/local/outputs/data
export GEMMA_MODEL_SNAPSHOT=/path/to/local/gemma-4-12b-snapshot

python scripts/sft/train_ddp.py --gpus 0,1 --output /path/to/new-run
```

RLVR 还需要冻结题池、SFT/RL 检查点、vLLM Python 与 GPU UUID：

```bash
export GEMMA_RL_BANK=/path/to/frozen/bank
export GEMMA_SFT_ROOT=/path/to/local/sft-artifacts
export GEMMA_RL_RUNS_ROOT=/path/to/runs/rlvr
export GEMMA_RL_PYTHON=/path/to/train-env/bin/python
export GEMMA_RL_VLLM_PYTHON=/path/to/vllm-env/bin/python
export GEMMA_RL_GPU_UUIDS=GPU-...,GPU-...,GPU-...,GPU-...
export GEMMA_MODEL_SNAPSHOT=/path/to/local/gemma-4-12b-snapshot

python scripts/rlvr/run.py --help
# 四卡实验示例（会读取本地冻结配置与题池）
GEMMA_RL_DETACHED=1 bash scripts/rlvr/launch/exp4_soft05.sh
```
