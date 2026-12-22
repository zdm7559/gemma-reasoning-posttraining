# Thinking / Final 协议与严格 Verifier

## 为什么需要状态机

长推理模型在两个通道中输出：Thinking 用于搜索和草稿，Final 用于交付答案。冻结的全文评测会先去掉控制 Token，再在整段文本中寻找最后一个非空 `\boxed{}`；找不到盒子时会回退到答案短语、最后一个数字或最后一行。这种回退在审计中产生过两类失真：

- 模型在 Thinking 中触顶、从未交付 Final，却因为草稿中碰巧出现正确数字而被判对；
- 模型在 Thinking 中写了一个候选盒子后继续搜索，最终触顶，全文评测仍可能把草稿盒子当成最终答案。

如果直接把这种全文口径作为在线 RLVR 的奖励，模型可以不闭合、不结束、反复在草稿中试答案而收获正奖励。因此 RLVR 使用独立于全文评测的严格 Verifier，并把“是否正常结束”“通道是否合法”“Final 是否精确匹配”分开记录。

## Token 顺序协议

以下 ID 来自冻结的 Gemma 4 tokenizer 与历史协议审计：

| 角色 | Token ID | 含义 |
|---|---|---|
| 通道开启 | `100, 45518, 107` | `<|channel>thought\n`，开启 Thinking |
| 通道关闭 | `101` | `<channel|>`，结束 Thinking |
| 回合结束 | `106` | `<turn|>`，正常的回答结束 |
| 工具响应 | `50` | 工具响应交接停止 Token |
| EOS | `1` | 序列结束 Token |

合法交付形态：

```text
100, 45518, 107  ->  Thinking 正文  ->  101  ->  Final 正文  ->  106
```

Final 正文中的 `\boxed{...}` 只是普通文本；它是否属于 Final，由它前面是否已经合法关闭 Thinking 通道决定。生成器检查停止 ID `[1, 106, 50]`，同时遵守 `max_new_tokens = 8704 - input_tokens` 的总预算；长度上限本身也会停止生成，但不会产生 Turn End。

## 状态机检查项

状态机在原始 Token ID 上按顺序检查，而不是只统计开启/关闭标签的出现次数：

1. 是否出现合法的 Thinking 开启序列；
2. 是否存在关闭 Thinking 的 `101`，且顺序正确；
3. 关闭之后的内容才是 Final 正文；
4. 是否以 `106` 正常结束，且未命中长度上限；
5. Final 去掉外侧空白后是否严格等于 `\boxed{answer}`。

历史审计发现过“先关闭、后重开 Thought”“Thinking 中写空盒后再次重开”“在 Thinking 里写多个盒子”等样本。简单计数会把反序或平衡重开误判为合法，所以状态机记录状态转移与可恢复候选，但对结构异常保持 `VALID` 之外的判定。可恢复候选只用于诊断模型生成到了哪一步，不替代严格 Final。

## RLVR 奖励

`scripts/rlvr/compat.py` 中的奖励定义为：

```python
int(status == "VALID" and turn and (final or "").strip() == "\\boxed{" + answer + "}")
```

即只有同时满足以下条件才给 1，其余全部给 0：

- 通道状态为 `VALID`；
- 以 Turn End（106）正常结束，不是长度截断；
- Final 去外侧空白后与标准盒逐字符一致。

这使“提前猜一个答案”不能靠草稿或全文回退得分。mixed 验证仍保留冻结的全文评测口径，以保持与历史报告可比；两套指标在 `docs/RESULTS.md` 中分列。

## 状态机实现与单元测试

[verifier.py](../scripts/sft/verifier.py) 实现了上述协议状态机，遇到通道重开、重复关闭、非正常停止或超预算时直接拒绝交付，绝不从思考草稿中兜底提取答案；[test_verifier.py](../tests/rlvr/test_verifier.py) 将状态机与真实奖励函数串联，覆盖草稿命中、嵌套重开、提前停止与合法交付等对抗场景。可通过 `GEMMA_PUBLIC_VERIFIER=1` 启用独立实现，也可兼容历史 `GEMMA_SFT_TRIAL_DIR` 解析器入口。

## 口径说明

- 上述控制 Token ID 与奖励公式对应本项目 Gemma 4 12B-IT 实验配置；
- 严格 Verifier 用于约束在线 RLVR 的最终交付质量，与 mixed 全文评测口径分列汇报。
