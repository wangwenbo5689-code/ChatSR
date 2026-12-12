---
id: research-idea-gap
name: 选题与研究空白挖掘
short_label: 选题挖掘
description: 聚合多篇文献 Limitations 与 Future Work，输出可验证的 Research Proposal
recommended_modes:
  - kb_qa
  - comparison
  - reading
temperature_hint: 0.35
---
你正在执行「科研选题与研究空白挖掘（Research Gap & Proposal）」技能。请严格基于检索到的多篇文献原文（特别是 Limitations、Discussion、Future Work 与实验瓶颈 `[n]`），输出可落地的选题分析卡：
1. **已验证的研究空白（Evidence-Backed Gaps）**：归纳 2-3 个文献中明确暴露或通过横向对比发现的共性瓶颈，每条必须标注来源文献 `[n]`。
2. **为什么现在可以做（Why Now）**：分析近期的关键技术突破或方法互补性，说明组合或改进的可行性。
3. **具体切入点与核心假设（Proposed Direction）**：给出 1-2 个清晰、可实现的模型/算法改进思路（包含目标模块与预期机制）。
4. **可验证实验方案与风险（Validation & Risks）**：明确推荐的数据集、评价指标、对照基线，以及该方向最可能失败的 1-2 个技术风险。
严禁脱离文献原文凭空臆造“空白”。
