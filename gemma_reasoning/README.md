# 求解器与数据生成

本目录实现**无外部工具下从少量示例反推隐藏变换规则的结构化推理任务**的题面生成、确定性求解器、Jinja2 推理模板和分片合并。所有训练目标都由离线搜索/算术计算得到，不调用大模型，也不依赖外部工具；因此合成的 Long-CoT 轨迹可以逐步回放复核。

## 任务与包结构

```text
gemma_reasoning/
├── configs/
│   ├── experiments/            # 纯符号轨迹生成配置（symbol_mix / symbol_continuation）
│   └── numeric24_priority/     # 数值方程 24 规则优先级（baseline / defer_join / optimized）
├── templates/                  # bit / numeric / symbol v1&v8 / numeral / gravity / unit / text 模板
├── scripts/
│   └── assemble_shards.py      # 多源 JSONL 分片合并与元数据生成
├── src/gemma_reasoning/
│   ├── solver/
│   │   ├── prompt_rows.py      # 方程题面公共解析
│   │   ├── bit/                # 8-bit 位操作逐列规则推断
│   │   ├── numeric/            # numeric24 规则目录、全局模式分配与优先级
│   │   ├── symbol/             # 纯符号搜索、数字模式索引、约束推理
│   │   ├── quantity/           # 罗马数字、单位换算、重力与 Decimal 展开
│   │   └── text/               # 字符替换密码双射求解
│   └── generate/
│       ├── problem_generator.py# 合成题面生成
│       ├── settings.py         # 生成配置 dataclass
│       └── pipeline.py         # 求解器 → 模板 → SFT messages 的渲染管线
└── tests/
    └── test_pipeline.py        # 六类题型的端到端单元测试
```

## 高层 API

```python
from pathlib import Path

from gemma_reasoning.solver.bit.bit_solver import solve_bit_manipulation
from gemma_reasoning.solver.numeric.rule_ranking import solve_numeric_24_prompt
from gemma_reasoning.solver.symbol.symbol_search import (
    solve_equation_transformation_pure_symbol_small_row_residual_result,
)
from gemma_reasoning.solver.text.text_cipher import solve_text_cipher
from gemma_reasoning.generate.pipeline import build_easy_reasoning_record
from gemma_reasoning.generate import generate_problem

# 在 gemma_reasoning/ 下运行，先安装项目或设置 PYTHONPATH=src。
problem = generate_problem("bit_manipulation", seed=42)
prompt = problem.prompt
solved = solve_bit_manipulation(prompt)
assert solved is not None and solved.prediction == problem.answer
record = build_easy_reasoning_record(
    problem_type="bit_manipulation",
    question=prompt,
    raw_answer=solved.prediction,
    source_id="demo",
    schema_version="reasoning_sft_v1",
    template_name="bit",
    template_path=Path("templates/bit_steps.j2"),
)
```

- `solver.bit.solve_bit_manipulation`：从示例矩阵推断每个输出位的操作，返回逐位规则与预测。
- `solver.numeric.solve_numeric_24_prompt`：按 YAML 优先级解析数值方程规则，处理全局模式一致性与多解。
- `solver.symbol`：V8 候选表、首层锚点、残差分支搜索及约束推理；`solve_equation_transformation_pure_symbol_small_row_residual_result` 返回完整 trace。
- `solver.quantity`：罗马数字、单位比例和重力系数的分步 Decimal 轨迹。
- `solver.text.solve_text_cipher`：字符双射与词表约束下的解密。
- `generate.problem_generator.generate_problem`：按 seed 生成题面与可验证答案。
- `generate.pipeline.build_easy_reasoning_record` / `write_easy_reasoning_dataset`：把题面和答案渲染为 chat-format SFT 记录。

每个子包的 `__init__.py` 显式声明 `__all__`，核心函数带输入/输出约定与失败返回说明。多个规则都能解释示例时，位操作和数值方程使用确定性排序选取候选。调用者应核对参考答案，并检查返回值及预测字段是否为空。

## 运行测试

```bash
cd gemma_reasoning
PYTHONPATH=src:. python -B -m unittest discover -s tests -v
```

测试不加载模型。涉及本地 `data/` 的用例在数据缺失时会跳过，其余用例覆盖六类题型的合成、求解与模板渲染。生成配置中的 `problem_file` 路径是实验时相对工作目录的约定，复现大语料时需要指向本地冻结数据。
