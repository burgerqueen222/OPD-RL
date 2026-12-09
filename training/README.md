# Top-K 稀疏 OPD + GRPO

学生使用 Qwen3-4B-Instruct-2507 生成轨迹。教师 Qwen3-14B 对完全相同的 token 序列打分，每个生成位置只返回教师排序前 K 的 token ID 和 log-prob。学生在同一组 token 上计算概率，并将双方剩余概率分别合并到一个尾桶。

对于学生采样的 token，取其所在桶的对数概率差 `d = log P_student(bucket) - log P_teacher(bucket)`。在同一给定前缀下，按学生策略采样时，`d` 的期望是桶分布上的 reverse KL。训练使用 `A = w_grpo × A_GRPO − w_kl × d`，其中 GRPO 来自每题四条回答的组内数学正确性奖励。KL 信号在更新前冻结，和 GRPO 优势一起进入策略损失。默认 K=32、GRPO 权重 1.0、KL 权重 0.1，可通过 `OPD_TOP_K`、`GRPO_COEF`、`OPD_KL_COEF` 调整。

`slime-sparse-opd.patch` 基于 Slime 提交 `e3b669fd1919b12e9c30749cbb11becfd6a271ce`。在独立的 Slime 副本中先执行 `git apply --check /path/to/slime-sparse-opd.patch`，通过后再执行 `git apply /path/to/slime-sparse-opd.patch`。参考配置为单卡学生、独立教师 GPU 或服务，TP/CP 均为 1，两端并发上限 64，关闭投机解码。教师服务可用 `teacher.sh` 启动。

`prepare_data.py` 接收原始 `deepscaler.json` 和新训练 JSONL 路径，排除固定测试集的 285 个题号及归一化后重复的题面。数据准备需要仓库中的 `evaluation/manifest.json`。

`train.sh` 的环境变量校验会列出所需路径。启动时验证两模型的词表一致及教师服务配置。固定种子 42 抽取 500 道不同的题，跑一轮，共 25 个 rollout，每轮 20 道。每题采样 4 条回答。达到生成上限或因上下文限制结束的回答会跳过教师打分，并从 GRPO 组内统计及训练损失中排除。若一道题的 4 条回答都被舍弃，该题没有梯度贡献。默认生成上限 2,048 token，可用 `MAX_RESPONSE_TOKENS` 和 `MAX_CONTEXT_TOKENS` 调整。

单张 A800 上可用 `OPD_WORK_DIR=/absolute/path/to/run bash training/start-single-gpu.sh`。在运行目录放入打过补丁的 `slime/` 和准备好的 `train.jsonl`。教师在 rollout 开始前恢复显存，打分完成后释放显存，学生随后更新参数。此入口在最后一个 rollout 保存模型权重。
