# 检索策略与证据契约 Agent 设计

> 状态：每条策略均已接入独立检索流水线，P2 精读/对比 Agent 已实现 REST 入口，后端全量 246 项测试通过。本文记录当前边界、策略注册表、证据契约与后续 Agent 接入方式。

## 一、为什么先做策略层

Agent 的上限由检索原语决定。没有策略库时，编排器只能反复改写 query，轮次增加但证据不增加；没有证据契约时，只能让 LLM 主观判断“够了没有”，重检会失控。

因此顺序是：

1. 把固定流水线拆成可命名、可评测、可组合的策略；
2. 定义槽位化证据契约；
3. 用检索编排 Agent 选策略、判证据、决定定向重检；
4. 再往上接精读、对比综述、选题创新 Agent。

## 二、当前编排链路

```text
resolve_intent（仅意图缺失时兜底分类）
  → validate_document_scope（document_overview 必须锁定单篇）
  → select_strategy
  → expand
  → retrieve
  → grade
      ├─ done
      ├─ rewrite（有证据但缺槽位：换策略；完全无证据：原策略 + 原始问题重试）
      │    → expand
      └─ abstain
```

- 正常聊天主路径的 `intent` 已由 `chat_service.plan_query` 产出，`resolve_intent` 不会重复调用分类模型。
- `validate_document_scope` 只负责文档概述的单篇约束，其他意图直接透传。

- 生成仍在图外，不改变 SSE 流式链路。
- `CHATSR_QA_GRAPH=0` 可回退过程式流水线。
- 图异常自动回退，不影响问答可用性。

## 三、策略注册表

实现：`app/core/retrieval_strategies.py`

| 策略 | 适用场景 | 流水线 | 关键证据槽位 |
|---|---|---|---|
| `document_overview` | 单篇全文概述 | `document_overview` | overview / structure |
| `general_overview` | 概念、贡献、结论 | `general_overview` | concept / source_quote |
| `fact_lookup` | 事实、数值、定义 | `fact_qa` | answer_fact / source_quote |
| `method_mechanism` | 方法、机制、实现 | 独立 Method 元素过滤，空则 Method 章节级 | method_steps / source_quote |
| `experiment_results` | 数据集、指标、结果、表格 | 独立表格/实验元素过滤，空则实验章节级 | dataset / metric / result / source_quote |
| `cross_paper_comparison` | 多文献对比 | 每篇 × 六个对比维度分别检索 | per_paper / aspect / source_quote |
| `survey_lineage` | 综述、发展脉络 | 独立论文层扫描：摘要 + 引言/相关工作/结论 | coverage / lineage / source_quote |
| `gap_analysis` | 研究空白、创新方向 | 独立章节扫描：局限/未来工作/讨论/结论 | limitation / gap / source_quote |
| `follow_up` | 多轮追问 | 上一轮问题 + 当前追问拼成上下文查询 | slot_fill / source_quote |
| `attachment` | 单文件附件 | 不走知识库 | attachment_evidence |

选择规则是确定性的，但不是“命中一个词就返回”，而是按注册表里的强/弱关键词加权：

1. 附件模式强制附件策略；
2. 文档级概述强制单篇；
3. 每条专业策略声明 `strong_keywords`（3 分）、`weak_keywords`（1 分）、`min_selection_score`、`selection_priority`；
4. `cross_paper_comparison` 要求多篇文档，`follow_up` 要求有历史；
5. 所有候选按“得分 → 优先级”取最高；没有专业策略达标时，`general_overview` 意图走一般概述，其他走事实检索。

这样“实验方法和结果”会优先实验结果，“这个方法的机制”不会被追问策略劫持，“它还有哪些不足”才会走追问；`qa_graph` 日志会同时记录 `strategy_scores`。

### 元数据使用

章节筛选不再只看标题字符串，而是同时读取索引元数据：

- `is_noise_section` 优先用于排除参考文献、附录等噪声章节；
- `section_title / section_hierarchy` 判定 Method / Experiment / Gap / Survey 角色；
- `section_number / start_page / chunk_count` 为综述与空白章节排序：空白优先局限、未来工作、影响、讨论、结论，综述优先引言、相关工作、背景；
- `element_type` 区分表格元素与文本元素，实验结果优先表格，方法机制排除表格；
- 引用 metadata 透传 `paper_title / paper_file_name / paper_page_count / paper_section_count / corpus_name / section_number / page_start / page_end / chunk_count / year / source_type / survey_role / gap_role`，供生成侧和后续对比矩阵使用；
- 论文年份从 `year / publish_year / publication_year / published_at / date` 多字段兼容提取，缺失时保持未知而不是伪造。

## 四、证据契约

实现：`app/core/evidence_contract.py`

每条引用先归一化为 `EvidenceItem`：

```text
text / doc_hash / doc_title / section_title / page / kind / score / metadata
```

再按策略声明的 `required_slots` 检查，输出：

```json
{
  "strategy_id": "experiment_results",
  "sufficiency": 0.25,
  "usable": false,
  "missing_slots": ["dataset", "metric", "result"],
  "next_strategy": "fact_lookup",
  "slots": [
    {"name": "source_quote", "status": "supported", "item_count": 1},
    {"name": "metric", "status": "missing", "item_count": 0}
  ]
}
```

槽位状态：

- `supported`：至少一条证据满足该槽位；
- `missing`：没有证据满足；
- `unverified`：引用缺少元数据，无法核验；此时不触发额外检索。

缺失槽位到下一策略的映射：

| 缺失槽位 | 下一策略 |
|---|---|
| method / method_steps / mechanism | `method_mechanism` |
| dataset / metric / result | `experiment_results` |
| per_paper / aspect | `cross_paper_comparison` |
| coverage / lineage | `survey_lineage` |
| limitation / gap / future_work | `gap_analysis` |
| structure / overview | `general_overview` |
| answer_fact | `fact_lookup` |

当前重检预算：一次证据重检；完全无证据时一次原始问题重试。避免在空库或弱证据上反复消耗。

## 五、实现文件

| 文件 | 作用 |
|---|---|
| `app/core/retrieval_strategies.py` | 策略注册表、确定性选择器、策略清单 |
| `app/core/evidence_contract.py` | 引用归一化、槽位判定、充分性报告、下一策略建议 |
| `app/core/qa_graph.py` | 选策略、检索、证据判定、定向重检、拒答 |
| `app/services/rag_retrieval_service.py` | 策略分发、独立方法/实验/综述/空白/追问流水线、维度化跨文献检索、引用去重 |
| `app/core/section_filters.py` | Method / Experiment / Gap / Survey 章节与表格元素判定 |
| `app/core/hierarchical_retriever.py` | 章节/元素 predicate 过滤、论文枚举、章节/元素记录枚举、综述/空白结构化扫描 |
| `app/services/reading_agent.py` | 真实章节读取、表格/图片读取、章节角色判定、结构化精读笔记 |
| `app/services/comparison_agent.py` | 每篇 × 每维证据抽取、`supported / not_reported / conflict` 矩阵、确定性综合结论 |
| `app/api/routes/agent_routes.py` | 精读/对比 Agent REST 入口与参数校验 |
| `tests/test_retrieval_strategies.py` | 策略选择、证据契约、定向重检、并行检索测试 |
| `tests/test_reading_agent.py` | 章节角色、章节/表格读取、精读笔记与页码引用测试 |
| `tests/test_comparison_agent.py` | 矩阵状态、冲突判定、缺失维度、维度筛选与非法输入测试 |

## 六、P2 Agent 真实实现

### 精读 Agent

- 入口：`POST /api/agents/reading`（调试），参数 `doc_id / focus / question / max_sections / max_chars_per_section / summarize / engine / mode`；默认 `engine=agent`，`mode=auto` 时短论文走全文、长论文章节循环，异常时回退 `classic`。
- 读取链路：`list_paper_records` → `list_section_records(doc_hash)` → `list_element_records(doc_hash)`，不绕过索引直接读文件。
- 章节角色按标题前缀、层级与父章节继承判定：摘要、引言、相关工作、方法、实验、局限、讨论、结论、参考文献；子章节继承父章节的 Method / Experiment 角色。没有 3/4 父章节时，按标题前缀的一级编号聚组推断，3.1–3.4 继承 3.x 组角色，4.1 ImageNet Classification 等归入实验组。
- 工具方法：
  - `get_outline(doc_hash)`：章节、角色、页码、片段数、表格数、图片数、噪声章节数；
  - `read_section(doc_hash, section_id/title, max_chars)`：返回章节原文、角色、页码区间、图片与截断标记；
  - `read_table_or_figure(doc_hash, section_id)`：返回表格元素原文、页码和章节内嵌图片。
- 输出 `notes`（贡献、方法、实验、局限）、`key_terms`、`note_markdown`、`trace`、`coverage`、`coverage_ratio`、`evidence_count`、`budget`、`missing_notes`、`citations`；每条证据带 `doc_hash / section_title / section_number / page_start / page_end / quote`。
- `focus` 命中方法/实验/局限/贡献时，该类别排到最前，并可拿剩余章节预算的一半；其他类别按剩余预算均分。空类别不消耗预算，同一章节被多个类别复用时只计一次唯一章节。
- 表格与图片在一次精读中只扫描一次，实验证据不足时复用该结果补读实验章节下的表格，不把方法章节中的算法表误当实验结果。
- 每条证据分配稳定编号 `evidence_id`（E1…En），再交给当前加载的 `llm` 做分模块归纳，输出 `summaries{category:{text, citations}}` 与 `summary_status`（`ok / disabled / failed / empty`）。提示词限定只用已抽证据、每句必带 `[E#]`、无证据的模块输出空串；模型不可用、超时或返回非 JSON 时自动回退到抽取式 `notes`，页面不会因此报错。`note_markdown` 会同时写入归纳与带编号的原文证据，复制出去仍是可核验的版本。
- **工具循环引擎（默认）**：`AgenticReadingAgent` 给模型七个工具（`list_sections / read_section / read_sections_batch / search / search_and_read / list_elements / read_table`），由模型自行决定读哪节、读多深、何时收束，代码只负责取证、引文校验与预算护栏。第 0 步发送静态 `bootstrap_prompt`（论文元信息、章节清单与预读骨架摘录）以最大化 KV Prefix Cache 命中，后续每轮只追加 `step_delta`（工具结果、最多 12 条新增摘录编号、定义未读提醒与预算进度），不重写前缀也不回放整篇原文；工具结果按调用签名缓存，重复调用直接回放并计无效步。每读一节会保留最多 6 条原文摘录并生成一句原文速览，表格摘录单独存放，避免表格文本污染章节速览。`step_delta` 会扫描已读文本里的 `Eq. (N)` / `Table N`，标出定义所在但尚未读的章节；`final` 的 claim 再引用这些编号时会被退回补读。引文逐条校验是否为对应章节原文的子串（归一化空白），不通过整条丢弃并计入 `unverified`，跨章节引文自动纠正并计入 `corrected`；通过后编号 E1…En，再走一次四模块归纳。默认 `MAX_STEPS=22`、`MAX_CHARS=30000`、单次 `READ_LIMIT=2000`；最后一步遇到引文/点名章节/未读公式等硬错误时额外延长最多 2 步补证，证据偏少这类软问题仍按当前版本收束。
- **短文档全文模式**：`mode=auto` 时，章节数 ≤ 8 且正文 ≤ 16000 字、用户没有点名小节/附录的论文，一次性把全文交给模型直接提交 `final`，仍走同一套引文校验与四模块归纳；长论文、点名小节或全文模式失败时自动回退章节工具循环。`mode=full` 可在阈值内强制全文，`mode=tool` 可强制章节循环；测试默认用 `tool`，问答页入口用 `auto`。
- **质量闸门分类**：`_final_feedback` 先逐条审计引文（能否在对应章节定位、失败的是哪几句），再按用户点名的小节/附录、claim 引用的未读 `Eq./Table/Section`、模块覆盖依次检查，返回 `(类别, 理由)`。类别为 `protocol / quote / requested / ref`（硬错误：最后一步仍延长补证）或 `coverage`（软问题：按当前版本收束）。理由会写出失败引文样例，并区分“引文提交了但对不上”和“根本没引用”，模型不会被误导去重读同一节。点名解析由 `requested_targets` 统一实现，预读/增量提醒、闸门、归纳约束三处共用；“简化目标是否被引文支撑”等论文专属检查以 `SECTION_CONTENT_CHECKS` 数据表驱动。
- **归纳约束与去重**：`_summarize(..., required=[...])` 把用户点名的小节写进归纳提示；`_ensure_requested_in_summary` 只在归纳既没覆盖 claim 内容、也没引用同一证据编号时才追加，避免重复段落。
- **章节正文剥离表格**：索引构建时章节级记录只拼散文分块（表格/图片仍在元素级），整节只有表格时保留；`DocumentReader` 读取层对老索引按表格元素文本做二次剥离。`search` 在正文无命中时会到表格元素里找并提示用 `read_table`。
- **进度、缓存与回退**：问答页精读在工作线程执行，每个工具调用推一帧 `{"type":"progress"}`（“正在精读 3.4 Simplified training objective”），前端在等待首字时显示；结果按 `doc_hash + 归一化问题 + mode` 缓存 30 分钟（`reading_cache`，重建/删除索引时失效），命中时响应体带 `cached=true`。自主精读抛 `ValueError/KeyError` 时回退经典流水线并在回答开头标注“已切换为快速精读模式”，结果里带 `fallback_reason`。

### 对比 Agent

- 入口：`POST /api/agents/comparison`，参数 `doc_ids / aspects / question / max_chars_per_section`；支持 2–5 篇。
- 维度：`problem / method / data / metric / result / limitation`，可单独筛选。
- 每篇 × 每维从真实章节与实验表格抽取原文；单元格状态：
  - `supported`：至少一条直接证据；
  - `not_reported`：当前索引中没有直接证据；
  - `conflict`：该文献内部同一维度出现方向相反的独立证据。
- 行级状态区分 `supported / partial / insufficient / conflict`；`result` 维度额外做跨文献方向比较，一篇正向、另一篇负向时写入 `conflict_aspects`，不与单元格内部的 `conflict` 混用。
- `question` 命中维度标签或关键词时，相关维度排到默认顺序前面，并写入综合结论的“本次关注”。
- 输出 `rows` 矩阵、`coverage`、`coverage_ratio`、`evidence_count`、`missing_cells`、`conflict_cells`、`conflict_aspects`、`supported_aspects`、`synthesis_markdown`；综合结论只拼接已抽到的原文证据，不用模型常识补写。
- `GET /api/agents/aspects` 返回维度键与中文标签，供前端或调试使用。

## 七、当前边界

- 已接入编排图，但证据报告尚未透传到 SSE / 前端；当前只写结构化日志与 `last_evidence_report`。
- 跨文献对比单轮最多处理 5 篇，避免全库并行导致延迟失控。
- `survey_lineage` 依赖 paper 层记录；paper 层缺失时退化为只扫描综述型章节，不回到普通事实检索。
- `gap_analysis` 只扫描局限/未来工作/讨论/结论章节；这些章节缺失时返回空并触发证据槽位重检，而不是用普通事实证据填充。
- `follow_up` 需要 `qa_graph` 把最近历史传入检索服务；没有历史时按普通事实检索执行。
- 单篇精读不再占用独立页面：在问答页选中一篇文献后说「请精读这篇论文」即可，`chat_routes` 识别精读意图并只对单篇范围生效，`chat_service.stream_events` 以 `intent=reading / retrieval_mode=reading` 的 `start / delta / done` 帧把结果写回当前会话。回答格式与常规问答一致：Markdown 四模块正文（`[n]` 编号）+「回答引用内容」引用清单（右侧抽屉查看原文）+ `FIGURES` 文献配图；不带表格原文折叠区、执行轨迹或证据原文折叠条。
- 前端 `#/agents` 页已收窄为「文献对比」：导航与页标题均为文献对比，只保留 2–5 篇 × 六维证据矩阵（单元格可展开原文证据）；精读入口从该页移除。对比结论仍是抽取式拼接，不做模型润色。
- 精读与对比只使用当前 Chroma 章节/元素索引；章节解析或表格元素缺失时，对应类别会明确标记为 `not_reported` / `missing_notes`。
- 选题创新 Agent 尚未实现。
- 现有评测集只有 40 题（20 概述 + 20 事实），尚未覆盖策略路由准确率、对比、表格、多轮追问。

## 八、下一阶段

1. **P1.5：把证据报告接入生成与 SSE**  
   `done` 增加 `strategy_id / sufficiency / missing_slots / evidence_sufficient`；证据不足时生成侧提示边界，而不是静默回答。

2. **P2.5：精读进问答、对比留在 Agent 页（已完成）**  
   问答页识别「精读」意图并直接调用工具循环精读，回答按常规问答格式流式写回会话（正文 + 引用来源 + 配图）；`#/agents` 收敛为「文献对比」，只渲染 2–5 篇 × 六维证据矩阵，单元格区分有证据 / 未报告 / 内部冲突，点击展开原文证据与章节页码，跨文献冲突单独提示，综合结论按 Markdown 渲染并可复制。
3. **P2.6：对比 Agent 也改为多轮工具循环（未开始）**  
   复用精读的前缀/增量消息机制、引文校验与预算台账，让模型自行决定跨文献读哪些章节，替换当前的按维度固定抽取。

4. **P3：选题 / 创新 Agent**  
   检索 limitations、future work、矛盾结论与低频组合，输出假设卡：空白证据、为什么现在可以做、可验证预测、风险、需补读文献；必须保留人工审核。

5. **P0.5：补评测集**  
   在 40 题基础上增加对比、表格、多轮追问子集；按策略分别统计 `strategy_routing_accuracy`、`context_precision`、`context_recall`、`retry_gain`。
