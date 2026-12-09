# OPD-RL 基线评测

在固定的 **DeepScaleR-test-285** 测试集上比较学生和教师模型。测试集来自 [DeepScaleR-Preview-Dataset](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset)，由先前配对评测中教师在 8,192 token 内答完的 285 题组成。下表按题号从两组已有预测中汇总。题号、来源版本和校验值见 [测试集清单](evaluation/manifest.json)。

| 角色 | 模型 | 答对题数 | 准确率 |
| --- | --- | ---: | ---: |
| 学生 | Qwen3-4B-Instruct-2507 | 239/285 | 83.86% |
| 教师 | Qwen3-14B | 250/285 | 87.72% |

评测使用 64 并发、greedy 解码，关闭投机解码，每题最多生成 8,192 token。使用归一化匹配或 SymPy 等价检查判分。

服务器上的测试集位于 `/root/autodl-tmp/slime-work/datasets/DeepScaleR-test-285/test.jsonl`。在现有 AutoDL 环境中可运行 [评测脚本](evaluation/run.sh) 重新评估该固定测试集。

```bash
bash evaluation/run.sh Qwen3-4B-Instruct-2507 Qwen3-14B
```

[Top-K 稀疏 OPD + GRPO 训练代码及运行说明](training/README.md)
