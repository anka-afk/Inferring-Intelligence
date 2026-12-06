# Inferring-Intelligence

论文往往给出了方法与公式，却没有解释：它为什么会被设计成这样？

《推断智能》尝试从问题背景、数学结构、统计学直觉与研究经验出发，反推公式&算法背后的设计动机，重建从问题定义、核心假设、损失函数到算法的逻辑链条。

栏目围绕 AI 领域算法展开，不止回答“公式怎么推”，更追问“为什么偏偏是这个公式”。这里既有严格的数学推导，也有基于证据与经验的合理推断。

本仓库以整理后的手稿形式，开放课程笔记，并逐步补充录课提纲、课件和视频链接。

## 开始阅读

| 编号 | 手稿                                                      | 主题                        | 课程 |
| ---- | --------------------------------------------------------- | --------------------------- | ---- |
| 01   | [DPO：从偏好数据到策略优化](manuscripts/01-dpo/README.md) | 偏好学习、KL 正则、最大似然 |      |
| 02   | [Training Language Models to Self-Correct via Reinforcement Learning](manuscripts/02-score/README.md) | 自我纠错、两阶段强化学习、奖励塑形 |      |
| 03   | [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](manuscripts/03-mamba/README.md) | 选择性状态空间、并行扫描、硬件感知算法 |      |
| 04   | [Trial and Error: Exploration-Based Trajectory Optimization for LLM Agents](manuscripts/04-eto/README.md) | 探索式轨迹优化、失败轨迹对比、迭代 DPO |      |
| 05   | [Nash Learning from Human Feedback](manuscripts/05-nlhf/README.md) | 偏好模型、纳什均衡、镜像下降 |      |
| 06   | [Titans: Learning to Memorize at Test Time](manuscripts/06-titans/README.md) | 神经长期记忆、测试时记忆、混合记忆架构 |      |
| 07   | [The Imperfective Paradox in Large Language Models](manuscripts/07-imperfective-paradox/README.md) | 形式语义学、目的论偏见、诊断评估 |      |

## 许可与转载

Copyright © 2026 [anka](https://github.com/anka-afk)。除另有标注的第三方材料外，本仓库原创手稿与课程资料采用 [Creative Commons Attribution 4.0 International（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/) 许可。

**转载必须标明作者与出处，附原文和许可链接；如有修改，需说明。** 该许可允许分享、改编及商业使用。具体署名方式见 [ATTRIBUTION.md](ATTRIBUTION.md)，正式条款见 [LICENSE](LICENSE)。第三方论文、图片及引用内容的权利仍属于各自权利人。
