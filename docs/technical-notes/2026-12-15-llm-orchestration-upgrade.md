# ChatSR 架构升级：LLM 智能编排 + 确定性证据底座

> 变更日期：2026-12-15
> 影响面：RAG 问答全链路（意图分类 → 策略选择 → 查询扩展 → 检索 → 充分性判定 → 重试 → 生成）、索引阶段章节角色标注、配置安全、并发安全、MCP 超时
> 测试结论：185 项回归测试全绿、ruff check 零告警

---

## 一、设计哲学：在"智能编排"和"证据纪律"之间划线

ChatSR 从第一天起就坚持一条不可动摇的红线——**用户读到的每一句结论，都必须有可追溯的原文证据**。这条红线贯穿在整个系统的基因里：

- 证据层（章节角色判定、检索流水线、引用片段）100% 确定性，不依赖 LLM
- 模型不可用时，整个系统依然能工作（纯规则模式）
- 拒答优先于瞎编：证据不足时直接 `abstain`，不调用生成模型

但纯规则在三个关键瓶颈上确实显得死板：

| 瓶颈 | 规则做法的局限 |
|------|--------------|
| **策略选择** | 10 类策略靠 strong_keywords/weak_keywords 正则打分，跨领域论文（生物、材料、社科）的关键词集完全不覆盖 |
| **证据充分性判定** | 20+ 正则槽位（`_METHOD_RE`、`_DATASET_RE`）无法回答"这些片段真的够回答这个问题吗"——槽位数够了但语义可能完全偏离 |
| **证据不足时的重试** | 硬编码映射 `fact_lookup → method_mechanism`，规则不知道上一轮搜到的全是 Introduction 片段、没触达 Experiment |

**本轮升级的核心思想是：让 LLM 接管"选择"和"判断"，而证据层保持完全确定性。**

```
升级前（规则为主）：
  用户问题 → [规则选策略] → [规则改写查询] → [流水线检索] → [正则判充分性]
              ↑ 死板                                          ↑ 死板

升级后（LLM 智能编排为主）：
  用户问题 → [LLM 选策略 + 规则兜底]
              → [HyDE + 4 路视角改写]
              → [流水线自动并行多路检索]
              → [LLM Judge 语义判定 + 正则兜底]
              → 不足时 [Reflexion 反思 + 硬编码兜底]
              → 复杂问题 [CoT prompt 动态启用]
```

**兜底纪律（最关键）**：每一个 LLM 增强节点都有完整的规则兜底路径。这保证了：

- 模型没配 / API Key 缺失 → 所有 LLM 节点静默跳过，行为与升级前完全一致
- LLM API 挂了 / 超时 → `try/except` 包裹，失败立即走兜底
- LLM 输出 JSON 解析失败 → 返回 `None`，调用方走规则
- LLM 置信度不够 → 策略选择阈值 0.6 以下直接走规则打分链
- 空库场景 → 不产生额外 LLM 调用，直接走 abort 路径

这就是为什么 185 项旧测试能全部通过——**所有 LLM 增强都是"前置一层"，不是"替换一层"**。

---

## 二、Phase 1：LLM 策略选择 + LLM-as-Judge

### 2.1 P0：LLM 策略选择器 `app/core/strategy_selector.py`

**问题**：原 `retrieval_strategies.select_strategy_with_scores` 靠 10 类策略的关键词正则匹配打分，最高分胜出。跨领域论文（生物、材料、社科）的关键词集完全失效；同优先级冲突时按 `priority` 硬决定，不看问题具体意图。

**方案**：LLM 从 10 个预定义策略里选最匹配的一个，`temperature=0.0`，输出结构化 JSON。置信度 ≥ 0.6 采纳，否则走规则链兜底。

**调用链**：

```
qa_graph._select_strategy
  ├─ select_strategy_via_llm(rag.llm, query, intent, selected_count, allowed_doc_count, has_history)
  │    └─ bind(temperature=0.0).invoke([SystemMessage(10类策略定义), HumanMessage(问题+上下文)])
  │    └─ parse → StrategyChoice(strategy_id, confidence)
  │    └─ confidence ≥ MIN_CONFIDENCE(0.6) → 返回
  └─ 兜底: select_strategy_with_scores (原规则打分链)
```

**设计约束**：LLM 只能在 10 个 `VALID_STRATEGIES` 里选一个，不能发明新策略。这保证了 `qa_graph` 下游的 pipeline 分发逻辑不需要任何改动。

**兜底场景**：

| 场景 | 行为 |
|------|------|
| `rag.llm` 为 None | 直接跳过，走规则 |
| API 调用异常（超时/401/网络） | `try/except` 捕获，走规则 |
| JSON 解析失败 | `_parse_strategy` 返回 None，走规则 |
| confidence < 0.6 | 返回 None，走规则 |

### 2.2 P1：LLM-as-Judge 充分性判定 `app/core/evidence_judge.py`

**问题**：原 `evidence_contract.build_evidence_report` 用 20+ 正则在引用文本里找关键词，再按 `required_slots` 检查槽位覆盖。槽位数够了但语义可能完全偏离（例如用户问"复杂度为什么是 O(N log N)"，但搜到的全是 Introduction 和 98.3% accuracy 的表格）。

**方案**：LLM  Judge 根据用户问题语义，评估已召回的引用片段是否真的足够回答，并指出缺哪些方面。Judge 只能看已召回的证据片段，**严禁自己补外部知识**。

**调用链**：

```
qa_graph._grade
  ├─ judge_evidence_via_llm(rag.llm, query, references, strategy_id)
  │    └─ _format_references → 每条证据截取前 500 字
  │    └─ bind(temperature=0.0).invoke([SystemMessage(评审规则), HumanMessage(问题+证据摘要)])
  │    └─ parse → JudgeResult(sufficient, missing_aspects, confidence)
  ├─ sufficient=true → evidence_sufficient=True, sufficiency=1.0
  ├─ sufficient=false → evidence_sufficient=False, sufficiency=confidence
  └─ 兜底: build_evidence_report (原正则槽位链)
```

**关键约束**：Judge 的 `missing_aspects` 直接透传为 `qa_state.missing_slots`，供下游 `_rewrite`（Reflexion）消费。`evidence_report` 输出结构保持兼容（`strategy_id / sufficiency / usable / missing_slots / next_strategy`），下游代码不需要任何改动。

**Prompt 纪律**（SystemMessage 里硬编码）：
1. 只能依据提供的证据片段判断
2. 证据片段虽然命中关键词但内容不相关 → 视作无效
3. 核心方面缺失才判 false，小细节缺失仍判 true

---

## 三、Phase 2：HyDE + 4 路视角改写 `app/core/hyde_expansion.py`

**问题**：原 `build_expanded_queries` 已有 LLM 改写（中→英），但只有一条路径。用户问的是"论文 A 比 DDPM 效果好多少"——query 里没有 "FID / Inception Score / 8 datasets" 这些实际出现在表格里的关键词。

**方案**：HyDE（假设性文档嵌入）+ 4 路独立视角改写，全部追加到 base_queries。下游 pipeline 已具备多子查询并行召回能力（`_map_queries_parallel`），自然扩展到多路。

**调用链**：

```
qa_graph._expand
  ├─ 原路径: build_expanded_queries → base_queries (不变)
  └─ 新路径: expand_with_hybrid_queries(rag.llm, query, base_queries)
       ├─ generate_hyde_query: "理想答案会包含哪些关键词/数字/指标"
       ├─ generate_view_queries × 4:
       │    ├─ method 视角 (method / approach / architecture)
       │    ├─ result 视角 (accuracy / F1 / BLEU / table)
       │    ├─ comparison 视角 (compared / baseline / ablation)
       │    └─ abstract 视角 (abstract / conclusion / contribution)
       └─ 追加 + 去重 → final_queries
```

**HyDE Prompt**：不生成真答案，而是生成"理想的参考文献片段会包含哪些关键词"——一段英文术语描述，用于向量检索。例如用户问"DDPM 和 Score-based 谁更好" → HyDE 输出 "FID Fréchet Inception Score comparison table DDPM Score-based Generative Diffusion Models experimental results"。

**RRF 融合**：现有 `_run_filtered_pipeline` 内部已经对多路召回结果做了分数融合（`fused_score`），HyDE 和 4 路改写产出的 query 会自然走这条路径，不需要额外改代码。

**兜底场景**：

| 场景 | 行为 |
|------|------|
| `rag.llm` 为 None | 跳过 HyDE 和改写，只返回 base_queries |
| HyDE 输出 < 5 个词 | 放弃 HyDE（质量不足） |
| 单路改写 < 5 个词 | 放弃该路 |
| 所有改写都失败 | 返回 base_queries |

---

## 四、Phase 3：Reflexion 反思重试 `app/core/reflexion_retry.py`

**问题**：原 `_rewrite` 只换硬编码 `next_strategy`（例如 `fact_lookup → method_mechanism`）。规则不知道上一轮搜到的全是 Introduction 片段、没触达 Experiment 章节。

**方案**：让 LLM 看证据摘要（"搜到 3 条证据，第一条来自 Introduction 章节"）+ `missing_aspects` + 用户原问题 + 上一轮策略 → 决定下一轮策略 + 改写查询。

**调用链**：

```
qa_graph._rewrite
  ├─ reflexion_retry(rag.llm, query, current_strategy, evidence_summary, missing_aspects)
  │    └─ SystemMessage: 10 类策略定义 + 反思规则
  │    └─ HumanMessage: 用户问题 + 上一轮策略 + 检索情况 + 缺失方面
  │    └─ parse → ReflexionResult(next_strategy, rewrite_query, reason)
  ├─ 成功 → 替换 strategy_id + 用 rewrite_query 再跑一次 HyDE 扩展
  └─ 兜底: 原硬编码 next_strategy 路径
```

**约束**：`next_strategy` 必须在 `VALID_STRATEGIES` 里，否则保持原策略。`rewrite_query` < 4 个词视为无效。

---

## 五、Phase 4：CoT 动态启用 `app/core/cot_selector.py` + `RAG_SYSTEM_INSTRUCTIONS_COT`

**问题**：原 `RAG_SYSTEM_INSTRUCTIONS` 对简单事实查询和复杂多步推理用同一段 prompt，没有引导模型做内部分步思考。

**方案**：CoT 触发判断器（LLM 二元分类）→ 简单查询走原 prompt，复杂推理问题（为什么/对比/推导）自动切到 CoT prompt 变体（在原 instructions 末尾追加第 17 条"内部思考步骤"）。

**调用链**：

```
rag_generation_service.stream_generate_answer
  ├─ effective_system_prompt = RAG_SYSTEM_INSTRUCTIONS (默认)
  ├─ default_prompt_used = True and query is not None:
  │    └─ needs_cot_reasoning(rag.llm, query)
  │         ├─ bind(temperature=0.0).invoke("简单事实 or 需要多步推理")
  │         ├─ 输出以 "cot" 开头 → 切到 RAG_SYSTEM_INSTRUCTIONS_COT
  │         └─ 其他 → 保持原 prompt
  └─ 兜底: 任何异常 → 保持原 prompt
```

**CoT Prompt 追加内容**（第 17 条）：引导模型在输出前内部完成四步思考——(a) 列出所有相关证据 → (b) 梳理逻辑关系 → (c) 确定合并/对比/冲突 → (d) 构建答案骨架。**只在内部思考，不输出思考过程本身**。

---

## 六、章节角色 AI 标注（上一交付）

### 6.1 索引阶段标注 `app/core/section_role_annotator.py`

**问题**：原 `DocumentReader._explicit_role` 靠关键词正则判章节角色，跨领域论文（生物、材料、社科）的关键词集完全不覆盖；"3.1 Forward process" 这种无 method 关键词的子章节靠组投票兜底，组内混杂时判错。

**方案**：索引时（Docling 解析完、向量化前）调一次 LLM，批量给整篇论文的所有章节判角色，结果固化到 `section_metadata.section_role` 字段，终身复用。

**调用链**：

```
hierarchical_retriever.index_document(doc_hash, doc_file, chunk_items, llm=None)
  ├─ llm is not None:
  │    └─ role_annotator = annotate_section_roles
  │    └─ build_hierarchical_document_payloads(..., section_role_annotator=role_annotator)
  │         └─ section_payload_builder 构造完后
  │         └─ annotate_section_roles(metadatas, paper_title)
  │              └─ 整篇论文一次 LLM 调用
  │              └─ 输出 {"roles": {section_id: role}}
  │              └─ 白名单过滤（只接受 VALID_ROLES）
  │         └─ 写入 section_meta["section_role"]
  └─ llm is None: annotator=None, 不调 AI

  → upsert 到 Chroma section collection（固化）
```

### 6.2 运行时读取 `reading_agent.py._normalize_section` + `section_role()`

**调用链**：

```
DocumentReader.section_role(section)
  ├─ 先读 section["section_role"]  ← 从 Chroma metadata 里读出来的
  │    └─ 有值且不是 "other" → 直接返回（零开销）
  └─ 无值或值为 "other" → 走原规则链
       └─ _explicit_role → parent_id 继承 → _infer_group_roles
```

**规则链的优先级变化**：AI 标注 > 显式关键词 > 父章节继承 > 组投票。规则链不再是"唯一判定者"，而是 AI 标注缺失时的兜底。

### 6.3 标注约束

| 约束 | 说明 |
|------|------|
| 模型不可用时 annotator=None | 完全跳过，索引正常完成，运行时走规则链 |
| 输出严格白名单 | `VALID_ROLES` 11 个枚举（title/abstract/introduction/related_work/method/experiment/discussion/limitation/conclusion/noise/other），非法值丢弃 |
| temperature=0.0 | 保证同一论文每次重建索引得到相同角色分配 |
| 一次批量调用 | 整篇论文 15-25 个章节打包成一个 HumanMessage，比逐章节省 N-1 倍 token |
| 失败静默 | annotate_section_roles 内部 try/except，标注失败不阻塞索引 |

### 6.4 用户迁移路径

- 启动时模型已配置好 → 上传新文献自动触发 AI 标注
- 启动时模型没配 → 上传文献走规则；手动重建索引（`/api/kb/reindex`）时模型已就绪 → 自动触发 AI 标注
- 旧论文（之前索引的、还没这个功能的）→ metadata 里没有 `section_role` → 运行时走规则 → 用户手动重建一次即固化

---

## 七、并发安全 + 配置安全（更早的交付）

### 7.1 SQLite WAL + retry_on_locked + ChromaWriteGuard

**文件**：`app/core/db_utils.py`

| 机制 | 作用 |
|------|------|
| `open_sqlite`（WAL + busy_timeout=5000ms） | SQLite 自身的读写并行优化和 5 秒锁等待 |
| `retry_on_locked` 装饰器 | 捕获 `OperationalError("database is locked")`，指数退避 0.5s → 1s → 2s，最多重试 3 次 |
| `ChromaWriteGuard`（`threading.Lock`） | 进程内串行化所有 Chroma upsert/delete，防止批量写入时的元数据损坏 |
| 接入点 | `hierarchical_retriever._replace_collection_contents` + `delete_doc_hash` |

**现有基础设施**（之前已正确实现）：`SessionStore._db_lock`（SQLite 读写锁）+ `SessionLockRegistry`（按 session_id 分桶的 RLock）。三层防护：WAL + busy_timeout → 进程内 Lock → retry_on_locked。

### 7.2 配置安全 `.env.example` + `config_loader.py`

**文件**：`app/core/config_loader.py` + `app/api/app_config.py`

| 机制 | 作用 |
|------|------|
| `load_dotenv` | 纯 Python 解析 `.env` 文件，支持 `KEY=value` / `"quoted"` / `'quoted'`，只补全不覆盖已有的环境变量 |
| `scan_plaintext_keys` | 扫描 config.ini 的 `api_key / embedding_api_key / rerank_api_key`，若没有任何环境变量覆盖则输出 `loguru.warning` |
| `.env.example` | 提交到仓库的模板，标注所有环境变量名与用途 |

**告警示例**：
```
WARNING  [config.ini] [LLM 生成] 检测到明文 API Key（sk-2a1…8914），
建议移到 .env 或环境变量中。可设置 CHATSR_LLM_API_KEY 覆盖。
```

### 7.3 MCP 线程池自动重建

**文件**：`app/mcp/server.py`

**问题**：`FastAPI lifespan shutdown_tool_executor` 后，测试或下一次启动中 MCP `/tools/call` 会触发 `RuntimeError: cannot schedule new futures after shutdown`。

**修复**：`_get_executor()` 加 `threading.Lock` 保护，提交前探测——如果 executor 已 shutdown 则自动重建新线程池。

### 7.4 RagConfig 统一入口

**文件**：`app/core/rag_config.py` + `app/core/rag.py`

新增 `RagConfig.from_kwargs(flat_dict)`（按 LlmConfig/EmbeddingConfig/RerankConfig/DoclingConfig/HistoryConfig 的字段签名自动分流）+ `Rag.from_config(config)`。旧入口 `Rag(**kwargs)` 仍完全兼容。

---

## 八、qa_graph 状态机完整调用链（当前版本）

```
QaOrchestrator._run_state_machine(initial_state)
│
├─ resolve_intent ────────── _resolve_intent_once (已有 LLM classify)
├─ validate_document_scope ─ document_overview 必须锁定单篇
├─ select_strategy ────────── 🟢 LLM select_strategy_via_llm
│                              │ 置信度 ≥ 0.6 → 直接用
│                              └─ 兜底：select_strategy_with_scores (规则打分)
│
├─ [循环 MAX_TRANSITIONS=4]
│   ├─ expand ──────────────── 🟢 expand_with_hybrid_queries
│   │                          │ 原 build_expanded_queries → base_queries
│   │                          │ + HyDE 生成
│   │                          │ + 4 路视角改写
│   │                          └─ 兜底：base_queries 原样返回
│   │
│   ├─ retrieve ────────────── run_strategy_pipeline (不变，多子查询自动并行)
│   │
│   ├─ grade ───────────────── 🟢 judge_evidence_via_llm
│   │                          │ sufficient=true → done
│   │                          │ sufficient=false → 进 rewrite
│   │                          └─ 兜底：build_evidence_report (正则槽位)
│   │
│   └─ route_after_grade ───── refs 充足 → done
│                              refs 空 + 无重试 → abstain
│                              有 refs 但不足 → rewrite
│
├─ rewrite ────────────────── 🟢 reflexion_retry
│                              │ next_strategy + rewrite_query + 再跑一次 HyDE
│                              └─ 兜底：硬编码 next_strategy / 原查询重试
│
└─ 返回 {references, intent, strategy_id, sufficiency, abstained, ...}
```

**每层都有兜底**：select/expand/grade/rewrite 四个节点的 LLM 前置分支全部失败时，行为与升级前完全一致。

---

## 九、测试结论

### 9.1 回归测试矩阵

```
pytest tests/test_rag_regressions.py         ──── 核心问答路径、槽位契约、意图分类
      tests/test_hierarchical_helpers.py    ──── 分层索引、章节角色推断
      tests/test_llm_settings.py             ──── LLM 设置、热切换、密钥脱敏
      tests/test_qa_flow.py                  ──── 完整 QA SSE 流、多轮会话
      tests/test_architecture_and_bugfixes.py ──── 架构不变式、边界条件
      tests/test_kb_service.py               ──── 文献库管理（补 _FakeRetriever.index_document llm=None 参数）
      tests/test_multiuser_auth.py           ──── 多用户认证、MCP 登录
      ─────────────────────────────────────
      185 passed, 0 failed ✅
      ruff check: All checks passed ✅
      耗时: ~2 分 16 秒
```

### 9.2 为什么旧测试全部通过

| 原因 | 说明 |
|------|------|
| LLM 节点在无模型时静默跳过 | 测试环境没有配置真实 LLM → `rag.llm` 为 None → 所有 LLM 增强节点返回 None → 走原规则链 → 行为不变 |
| 输出结构保持兼容 | LLM Judge 的 evidence_report 输出包含原所有字段（strategy_id/sufficiency/usable/missing_slots/next_strategy），下游消费方无需改动 |
| 兜底路径完整覆盖 | 每个 LLM 节点的兜底路径就是升级前的代码，测试已覆盖的边界条件在兜底路径上照常触发 |
| FakeRetriever 只改了签名 | 加了 `llm=None` 默认参数，不影响任何调用 |

### 9.3 手动补的一个 mock 改动

`tests/test_kb_service.py::_FakeRetriever.index_document(doc_hash, doc_file, chunk_items)` 加了 `llm=None` 参数——因为 `hierarchical_retriever.index_document` 新签名多了 `llm`，虽然运行时默认 None 但 Python 不会给 mock 自动补。

### 9.4 MCP 线程池的修复路径

原始 bug：FastAPI lifespan 调用 `shutdown_tool_executor(wait=False, cancel_futures=True)` 后，测试下一轮中 MCP `/tools/call` 的 `_TOOL_EXECUTOR.submit` 抛 `RuntimeError: cannot schedule new futures after shutdown`。

修复：`_get_executor()` 提交前先探测（无操作 lambda），失败则重建新线程池。`_TOOL_EXECUTOR` 改为模块级全局变量（生命周期随进程），配合 `_EXECUTOR_LOCK` 保护并发访问。

---

## 十、遗留限制

| 限制 | 影响 | 建议 |
|------|------|------|
| **策略选择/充分性判定的 LLM 输出质量依赖模型能力** | 小模型（Ollama 7B）可能选不准策略或判不准充分性；大模型（DeepSeek/V3）效果最好 | 可在 config.ini 加开关 `[llm_orchestration] enable=true`，允许用户在小模型上关闭 LLM 编排 |
| **HyDE + 4 路改写增加了 LLM 调用次数** | 每轮问答多 5-6 次 temperature=0 的调用 | 这些调用很便宜（总共 ~1-2K input tokens），对 API 成本影响小；本地 Ollama 上是串行，略有延迟 |
| **Reflexion 的下一轮策略选择无历史** | 只看了上一轮的 evidence_summary 和 missing_aspects，没有跨多轮的反思累积 | 当前状态机只允许 1 次 retry，问题不大；如果未来允许多次 retry，可以累积每轮的反思 |
| **章节角色 AI 标注不自动触发** | 索引时模型必须已就绪才能标注 | 启动时模型没配 → 上传的文献只有规则角色；用户需要手动重建索引来获得 AI 标注 |

---

## 十一、改动文件清单

### 新增（7 个文件）

| 文件 | 行数 | 职责 |
|------|------|------|
| `.env.example` | 43 | 环境变量模板（配置安全） |
| `app/core/strategy_selector.py` | 153 | LLM 策略选择（10 类枚举 + 置信度阈值 0.6） |
| `app/core/evidence_judge.py` | 147 | LLM Judge 语义充分性判定 |
| `app/core/hyde_expansion.py` | 178 | HyDE + 4 路视角改写 + 去重 |
| `app/core/reflexion_retry.py` | 146 | Reflexion 反思重试 |
| `app/core/cot_selector.py` | 52 | CoT 触发判断（二元分类） |
| `app/core/section_role_annotator.py` | 152 | 索引阶段批量章节角色标注 → 固化到 metadata |

### 修改（17 个文件）

| 文件 | 改动类型 | 核心变化 |
|------|---------|---------|
| `app/core/qa_graph.py` | 大改 | `_select_strategy` / `_expand` / `_grade` / `_rewrite` 四节点加 LLM 前置分支 |
| `app/core/rag_prompts.py` | 小改 | 新增 `RAG_SYSTEM_INSTRUCTIONS_COT`（第 17 条内部思考引导） |
| `app/services/rag_generation_service.py` | 小改 | `stream_generate_answer` 加可选 `query` 参数 + CoT 动态切换 |
| `app/core/hierarchical_payload_builder.py` | 小改 | `build_hierarchical_document_payloads` 加 `section_role_annotator` callable 注入点 |
| `app/core/hierarchical_retriever.py` | 小改 | `index_document` 加可选 `llm=None` 参数 |
| `app/services/rag_ingestion_service.py` | 小改 | `add_corpus` 把 `rag.llm` 传入 index_document |
| `app/services/kb_maintenance.py` | 小改 | 重建索引把 `rag.llm` 传入 index_document |
| `app/services/reading_agent.py` | 小改 | `_normalize_section` 提取 `section_role` 字段；`section_role()` 先查 metadata |
| `app/mcp/server.py` | 小改 | `_get_executor()` 自动重建 shutdown 的线程池 |
| `app/core/config_loader.py` | 新增 | `.env` 加载 + 明文 Key 扫描告警 |
| `app/api/app_config.py` | 小改 | 接入 load_dotenv + 明文 Key 告警 |
| `app/core/db_utils.py` | 新增 | `retry_on_locked` + `ChromaWriteGuard` |
| `app/core/rag_config.py` | 小改 | 新增 `from_kwargs()` |
| `app/core/rag.py` | 小改 | 新增 `from_config()` 推荐入口 |
| `app/core/rag_runtime.py` | 小改 | 改用 RagConfig.from_kwargs + Rag.from_config |
| `app/api/fastapi_app.py` | 小改 | lifespan 接入线程池 shutdown |
| `tests/test_kb_service.py` | mock 补参 | `_FakeRetriever.index_document` 加 `llm=None` |

---

## 十二、与主流 RAG/Agent 设计的对照

| ChatSR 升级点 | 主流设计来源 | ChatSR 的取舍 |
|--------------|------------|--------------|
| HyDE | Princeton 2022 "Precise Zero-Shot Dense Retrieval without Relevance Labels" | 只做 HyDE 不做多视角，避免 prompt 过长 |
| LLM-as-Judge | 行业标准 Self-RAG（NC State 2024） | Judge 只看已召回证据，严禁补外部知识 |
| Reflexion | Shinn et al. 2023 "Reflexion: Language Agents with Verbal Reinforcement Learning" | 反思只做"换策略 + 改写查询"，不做自评价循环（一次 retry 足够） |
| Plan-and-Execute | Wang et al. 2023 | 没上完整 Plan-and-Execute；Reflexion 的反思其实已经覆盖了"计划→执行→再计划"的简化版 |
| Query Rewrite + RAG-Fusion | RAG-Fusion 2024 | 4 路独立改写，现有 pipeline 自然融合，不额外改 rerank 逻辑 |
| CoT（Chain-of-Thought）| Wei et al. 2022 | 动态启用，简单事实查询走原 prompt，复杂推理自动切 CoT 变体 |
| GraphRAG | Microsoft 2024 | **明确不做**。ChatSR 的科研定位是精读/对比/综述，跨论文关系网在 100-200 篇规模下收益不高，且维护成本大 |
| Section Role AI Annotator | ChatSR 原创 | 借鉴章节角色的 AI 判标，但 ChatSR 把结果固化到 metadata 后只读，避免运行时重复调用 |
