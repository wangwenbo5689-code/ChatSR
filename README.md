# ChatSR

ChatSR 是一个基于 FastAPI + Vue 3 的本地科研文献与个人知识库智能工作台，支持 Ollama / DeepSeek / OpenAI 兼容 / Anthropic 模型热切换。核心能力包括：

- **科研文献库**：Docling 分层解析与学术分块、Chroma + FTS5 + 重排混合检索、证据不足拒答、章节/页码溯源、PDF 原文高亮与选区追问、同步/异步批量上传进度、文献批量本地删除与元数据去重回填。
- **独立个人知识库**：与文献库完全隔离的 SQLite + FTS5 + 独立 Chroma 向量库，支持 Markdown 标题面包屑分块、代码/表格原子保护、问答一键「存入个人库」与双库联合检索。
- **科研 Agent 与 CCF-A 技能**：自主精读 Agent、六维多文献对比矩阵、思维与取证轨迹（Trajectory）折叠面板、综述起草 / 顶会审稿 / 学术润色 / 选题挖掘技能。
- **学术导出与 MCP 接入**：基于 Pandoc (`pypandoc-binary`) + `python-docx` 的 Markdown / Word（`.docx`，含原生 OMML 可编辑公式与 A4 学术排版）导出；内置 Streamable HTTP & Stdio MCP Server，供 Claude Code / Cursor / Codex 直接检索、精读、对比与写入个人笔记。
- **课题组多人协作（可选）**：`--auth-enabled` 开启后由首位管理员初始化，成员凭邀请码自助注册；会话、个人知识库、对话附件按账号隔离，文献库全组共享，删文献/改模型/管成员仅管理员可做；`/mcp` 与网页共用登录态，个人库工具只操作当前账号的文档。

## 目录结构

- `app/api`：HTTP 接口入口，负责应用装配、运行时配置和路由拆分
  - `app_config.py`：CLI 参数解析与运行时配置构建
  - `app_context.py`：应用共享上下文
  - `fastapi_app.py`：FastAPI 应用创建与依赖注入
  - `routes/`：路由拆分
    - `system_routes.py`：健康检查、系统配置与 LLM API 设置读写/测试
    - `embedding_routes.py`：embedding 状态、保存、加载
    - `corpus_routes.py`：文件上传与导入
    - `session_routes.py`：会话列表、详情、重命名、删除、会话检索范围更新
    - `chat_routes.py`：流式问答
    - `kb_routes.py`：科研文献知识库管理（概览、列表、详情、元数据、单篇/批量删除、重建索引、一致性扫描/修复、去重回填、导出）
    - `personal_kb_routes.py`：独立个人知识库管理与混合检索
    - `export_routes.py`：Markdown 与 Word (`.docx`) 文档及会话导出
    - `mcp_routes.py`：MCP Server（Streamable HTTP 端点）
    - `agent_routes.py`：科研 Agent（单篇精读、多文献对比、对比维度清单）
- `app/core`：RAG 核心能力
  - `rag.py`：统一编排检索、生成和索引操作
  - `rag_common.py`：共享常量、默认配置与工具函数（避免循环导入）
  - `rag_history_manager.py`：对话历史压缩管理
  - `session_memory.py`：单会话结构化记忆（主题/范围/引用/已答要点/未决问题）
  - `rag_query_expander.py`：查询扩展（子查询生成、意图分类）
  - `rag_prompts.py`：提示词模板
  - `hierarchical_retriever.py`：分层检索器
  - `qa_graph.py`：问答编排图（LangGraph 状态图，编排检索阶段的分类/扩展/召回/充分性判定）
  - `hierarchical_context_builder.py`：分层上下文构建
  - `hierarchical_ranking.py`：分层排序
  - `hierarchical_payload_builder.py`：分层载荷构建
  - `docling_academic_chunker.py`：学术文档分块
  - `docling_extractor.py`：Docling 文档提取
  - `chroma_similarity.py`：Chroma 相似度计算
  - `config_loader.py`：读取 `config.ini` 配置文件（带类型转换与路径解析）
  - `llm_settings_store.py`：持久化多条 LLM 配置档案与最后应用快照（`data/settings/llm.json`）
  - `llm_factory.py`：统一创建 Ollama / OpenAI 兼容 / Anthropic / 本地 HF 模型
- `app/services`：面向业务流程的服务层
  - `chat_service.py`：聊天服务（含后台历史压缩）
  - `rag_generation_service.py`：RAG 生成服务
  - `rag_retrieval_service.py`：RAG 检索服务
  - `corpus_service.py`：语料服务
  - `embedding_lifecycle_service.py`：Embedding 生命周期服务
  - `rag_document_service.py`：RAG 文档服务
  - `rag_index_service.py`：RAG 索引服务
  - `rag_ingestion_service.py`：RAG 摄取服务
  - `rag_persistence_service.py`：RAG 持久化服务
  - `session_store.py`：会话存储
  - `llm_settings_service.py`：LLM 配置档案的校验、脱敏读取、应用/删除与应用后的运行时热替换
  - `kb_service.py`：科研文献知识库管理（元数据登记、状态校验、一致性扫描/修复、去重回填、删除/重建/导出）
  - `document_metadata.py`：PDF 首屏作者/年份/会议轻量抽取
  - `reading_agent.py`：单篇精读 Agent（真实章节/表格/图片读取、角色判定、结构化笔记）
  - `comparison_agent.py`：多文献对比 Agent（六维证据抽取、状态矩阵、确定性综合结论）
- `frontend`：Vue 3 + Vite + Naive UI 前端源码与构建产物
  - `src/api/`：接口封装（chat 的 SSE 解析、sessions、corpus、kb、system）
  - `src/pages/`：问答、检索配置、LLM API 设置、文献库四个页面
  - `src/components/`：会话栏（含每会话齿轮入口）、消息气泡（引用/配图/复制）、检索范围 chips
  - `dist/`：`npm run build` 产物，由 FastAPI 在 `/` 托管
- `tests`：关键回归测试
  - `test_rag_regressions.py`：RAG 回归、引用去重/净化、图片元数据、会话来源持久化、结构化记忆
  - `test_kb_service.py`：文献库元数据、删除/重建/导出、索引一致性扫描/修复、去重回填与 REST 契约
  - `test_document_title.py`：Docling 首页标题、PDF / DOCX 首屏标题提取与标题规范化
  - `test_document_metadata.py`：PDF 首屏作者、年份、会议抽取规则
  - `test_reading_agent.py`：章节角色、章节/表格读取、精读笔记与页码引用
  - `test_comparison_agent.py`：六维矩阵状态、冲突判定、缺失维度与非法输入
  - `test_chat_attachment_service.py`：对话附件解析、分块、引用构造与检索短路
  - `test_qa_flow.py`：SSE 问答流、拒答透传、检索范围过滤
  - `test_hierarchical_helpers.py`：分层检索辅助
  - `test_rag_helpers.py`：历史压缩、查询扩展辅助
  - `test_llm_settings.py`：LLM 配置档案独立保存、应用/删除、脱敏、校验、热替换与密钥保留
- `data`：本地语料和会话数据
  - `local_corpus/`：本地语料
  - `sessions/`：会话数据
  - `chat_uploads/`：对话临时附件解析结果，默认保留 48 小时
  - `settings/llm.json`：页面保存的多条 LLM 配置档案与最后应用快照（含 API Key，勿提交）
  - `kb/library.json`：文献元数据登记表（标签、作者、备注等，与向量库分离）
- `corpus_embs`：embedding 与 Chroma 持久化目录；`figures/{doc_hash}/` 保存从 PDF 提取的图片
- `models`：本地模型（embedding、rerank 等）

## 功能总览

- **文献导入与解析**：知识库入库支持 PDF / DOCX；Docling 负责版面、表格与内嵌图片，扫描件可选 OCR，模型缺失时降级为 `pypdfium2` 纯文本解析；DOCX 按段落与表格顺序抽取。
- **对话附件**：问答输入框可临时上传 PDF / DOCX / Markdown / TXT，解析后的内容只作为本轮对话背景，不写入知识库、不参与检索；附件默认保留 48 小时，可随时移除。
- **分层检索**：paper / section / element 三层索引，父子章节联动；查询扩展生成子查询、意图分类，LangGraph 编排 `resolve_intent → validate_document_scope → select_strategy → expand → retrieve → grade`，按策略选择检索路径、检查证据槽位，证据不足先定向换策略重试，仍不足则拒答。
- **证据纪律**：回答只依据检索到的“背景知识”；没有证据不调用生成模型；引用来源按章节/页去重；引用归因失败时标注“仅供参考”。
- **引用与原文**：回答末尾自动拆分「引用来源」；点击任意一条在右侧抽屉展示文献名、章节、页码和命中原文段，不含检索上下文与内部元信息；引用来源随会话持久化，重新进入会话后仍可点击。
- **PDF 配图**：Docling 提取论文内嵌图片并按页映射到文本 chunk；命中时随回答末尾展示原图与图注，图片不进入提示词、不参与模型推理；图片随会话持久化。
- **会话记忆**：每个会话独立保存研究主题、已答要点和未决问题；检索范围单独保存在 `scope` 中供前端恢复配置，不注入提示词。固定「会话记忆」块只复用已确认结论和未决问题，不作为事实依据。
- **单轮删除**：每条助手回答的工具栏提供「删除本轮」；二次确认后删除该轮用户问题与助手回答，同时移除对应 `meta.turns` 和会话记忆中与该问题关联的已答/未决条目，不影响同会话其他问答。
- **会话批量管理**：历史会话栏「管理」进入多选态，逐条勾选后一次删除多个会话；原有「更多」菜单保留重命名当前会话、删除当前会话和清空全部会话。
- **每会话检索配置**：会话列表每行提供齿轮入口，打开该会话专属配置页；文献、标签、年份、收藏范围互不影响，修改自动保存；新建会话默认全库检索。
- **LLM API 页面配置**：顶部「LLM 设置」进入独立页面，可填写配置名称、模型类型、协议、Base URL、模型名、API Key、超时和 API 版本；支持 DeepSeek / OpenAI / Anthropic 预设与连接测试。每条配置独立保存到 `data/settings/llm.json`，右侧列表提供编辑 / 应用 / 删除；只有点击「应用」才热替换当前进程的生成模型与 Chains，API Key 查询接口只返回掩码。
- **文献库管理**：元数据与向量库分离，支持状态校验、标签/年份/收藏筛选、详情与章节结构、元数据编辑、删除、重建索引、批量补齐、全库一致性扫描与修复、标题去重与元数据回填（含 PDF 首屏作者/年份/会议抽取）、CSV/JSON 导出。
- **前端**：Vue 3 + Naive UI 单页应用，包含问答页、检索配置页、LLM API 设置页、文献库页、个人知识库页；Markdown 渲染、复制回答、删除单轮、流式停止、会话搜索/重命名/删除、范围 chips、引用抽屉、配图展示、文献库详情与左栏底部对齐。
- **个人知识库**：与科研文献库物理隔离的一套笔记/文稿库（SQLite + FTS5 + 独立 Chroma 集合），支持 md / txt / pdf / docx / tex / py / json / yaml / csv；检索走 FTS5 BM25 + 稠密向量 RRF 融合，可按分类与指定文档限定范围；问答页可切换只查个人库或双库联合。
- **MCP 服务端**：`/mcp` 以 JSON-RPC 2.0 暴露 10 个工具（文献列表、检索、大纲、章节、表格、精读、对比、BibTeX、个人库列表与检索），外部 Agent 可直接调用；`scripts/chatsr_mcp_stdio.py` 供仅支持 stdio 的客户端接入。
- **科研技能与模式**：`skills/*/SKILL.md` 声明式加载润色、CCF 审稿、相关工作、选题缺口四类技能，选中后追加到静态 system prompt；附件/对比/精读/直答/知识库五类执行模式集中声明在 `app/core/mode_registry.py`。
- **离线部署**：Docling / RapidOCR / embedding / rerank 模型可预下载到本地目录，完全离线解析与检索。

## 核心接口

| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/api/health` | GET | 服务、模型、语料、索引与会话存储健康状态 |
| `/api/system/llm` | GET | 读取当前 LLM API 设置、配置档案与运行状态；API Key 仅返回掩码 |
| `/api/system/llm` | PATCH | 新建或更新一条配置；`apply=true` 时同时热应用，`false` 时仅保存 |
| `/api/system/llm/profiles/{id}/apply` | POST | 将指定配置档案应用到当前运行时 |
| `/api/system/llm/profiles/{id}` | DELETE | 删除指定配置档案，不强行切换当前运行时 |
| `/api/system/llm/test` | POST | 用提交的配置发起一次短请求，测试模型连通性；不保存 |
| `/api/chat/stream` | POST | SSE 流式问答；`done` 携带 `sources`、`images`、`abstained`、`attachment_mode` |
| `/api/chat/attachments` | POST | 上传对话临时附件（PDF / DOCX / Markdown / TXT），只解析不写入知识库 |
| `/api/chat/attachments/{attachment_id}` | DELETE | 删除对话临时附件 |
| `/api/sessions` | GET/POST | 会话列表 / 新建会话 |
| `/api/sessions/batch-delete` | POST | 批量删除指定会话，`session_ids` 去重后逐条校验 |
| `/api/sessions/{id}` | GET | 会话详情：消息、每回合来源/图片、结构化 `memory` |
| `/api/sessions/{id}` | PATCH/DELETE | 重命名 / 删除会话 |
| `/api/sessions/{id}/turns/{turn_index}` | DELETE | 删除指定整轮问答，并同步清理该轮来源与记忆条目 |
| `/api/sessions/{id}/scope` | PATCH | 保存该会话的检索范围（文献、标签、年份、收藏） |
| `/api/corpus/files` | GET | 本地语料目录 |
| `/api/kb/figures/{doc_hash}/{filename}` | GET | 读取 PDF 内嵌图片（PNG 白名单校验） |

文献库接口见下方「科研文献知识库管理」。个人知识库接口、MCP 工具清单与安全边界见 [docs/mcp-and-personal-kb.md](docs/mcp-and-personal-kb.md)。

## 离线模型（Docling / RapidOCR）

Docling 首次解析需要版面/表格模型，扫描件还需要 OCR 模型。`models/` 已加入 `.gitignore`，部署时建议预下载后整目录拷贝：

```powershell
# 预下载版面 / TableFormer / 中文 PP-OCRv6 模型，默认落到 models\docling
.\.venv\Scripts\python.exe scripts\prefetch_models.py

# 可选：显式指定模型目录（不设置时自动使用项目内 models\docling）
$env:DOCLING_ARTIFACTS_PATH = "E:\chatsr\models\docling"
```

- 检测到本地目录同时具备版面模型与 `RapidOcr` 模型时，`DoclingExtractor` 自动设置 `artifacts_path`，可完全离线解析；未就绪时快速失败并转 `pypdfium2` 纯文本兜底，不会阻塞重建索引
- OCR 语言必须使用 PP-OCR 原生代码：`zh-CN/zh-Hans → ch`、`zh-Hant → chinese_cht`、`ja → japan`、`ko → korean`；传 BCP-47 写法会触发 `OcrLanguageNotSupportedError`
- OCR 模型缺失时，转换会自动重建 converter 并以“无 OCR”模式重试，文本型 PDF 不受影响

## 请求链路

1. `app/api/fastapi_app.py` 创建应用并注入共享上下文
2. `app/api/routes` 负责按领域拆分接口
3. `app/services` 负责衔接接口与核心能力
4. `app/core/rag.py` 统一编排检索、生成和索引操作

## 当前架构重点

- 入口层已拆分为配置、上下文、限流和路由模块，降低单文件耦合
- 路由层只处理协议与参数校验，核心业务交由服务层完成
- 应用共享资源统一收敛到 `AppContext`，避免 `app.state` 分散膨胀
- 运行时配置统一收敛到 `ApiRuntimeConfig`，减少路径与参数散落
- 支持 Ollama、OpenAI 兼容 API、Anthropic API 与本地 HF 模型；生成模型可在 `#/llm` 页面配置并热切换
- LLM API 设置保存在 `data/settings/llm.json`，启动时覆盖 `config.ini`、低于环境变量；查询接口只返回密钥掩码
- 支持查询扩展（子查询生成、意图分类、历史压缩）
- 会话数据统一由 `SessionStore` 管理：`history/summary/meta` 一起落 SQLite，引用来源、配图和结构化记忆按回合对齐
- 检索范围按会话隔离，`scope` 通过会话 API 独立保存；提示词中的「会话记忆」块只复用已确认结论和未决问题，不注入检索范围，也不作为事实依据
- 前端拆分为问答、检索配置、LLM API 设置、文献库四页，引用抽屉、配图、复制 Markdown、会话齿轮配置均直接消费后端接口
- SSE `done` 统一携带 `sources/images/abstained`，图片与上下文不进入 LLM prompt

## Section 层规则

- `section` collection 保留所有有内容的章节（含父章节和子章节）
- 每个 chunk 保留其原始章节归属（`section_hierarchy` 与 `section_title` 直接来自原始章节）
- `element` collection 中的 `section_id` 和 `parent_id` 与 section 层保持一致，用于 parent-child 检索提升
- `paper` 层中的 `section_count` 与 `section_titles` 按全部章节统计

## 科研文献知识库管理

除“上传 + 检索问答”外，文献库还提供服务化的管理能力，前端入口为 `#/kb` 文献库页。

- 元数据与向量库分离：标注信息写入 `data/kb/library.json`，改标签不会触发重新向量化
- 三态模型：`indexed`（已索引）/ `pending`（有文件未索引）/ `file_missing`（有索引缺文件）
- 删除按 `doc_hash` 清理 paper/section/element 三级记录，并重建运行时索引；删除源文件仅限本地语料目录内
- 重建索引支持源文件变更后的元数据迁移；重建采用「先解析分块、后替换索引」的原子流程：解析失败时优先复用已入库分块重新向量化（`mode=reembed`），Docling 模型不可用时降级为 `pypdfium2` 纯文本分块，两条路径都失败才返回错误且旧索引保持不变；索引被清空的文献可按 `doc_id` 反查源文件直接恢复
- 索引一致性扫描覆盖：本地待索引文件、章节/元素层缺失或与论文层计数不一致、同名源文件哈希变化、源文件缺失、论文层已不存在的孤立向量、重名本地副本；修复会补齐待索引文件、重建半残索引、迁移哈希并清理孤立向量，源文件缺失只报告不删除
- 去重按规范化标题分组，合并作者/年份/期刊/标签/备注等缺失字段；只有“文件名相同且主条目哈希与当前源文件一致”的重复索引才会物理删除，无法证明同文的重复只合并元数据并报告冲突
- 元数据回填优先使用论文层索引字段，缺失的作者/年份/会议从 PDF 首屏轻量抽取（`app/core/document_metadata.py`），人工标注始终优先，不覆盖已有值；缺失或元数据已变化的自动标签由 LLM 批量生成，人工标签不会被覆盖

| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/api/kb/overview` | GET | 库规模、状态分布、磁盘占用、标签分布 |
| `/api/kb/tags` | GET | 标签及其文献数 |
| `/api/kb/documents` | GET | 列表（`keyword`/`tag`/`status`/`favorite`/`sort`/`page`/`page_size`） |
| `/api/kb/documents/{doc_id}` | GET | 文献详情（元数据 + 章节结构 + 摘要） |
| `/api/kb/documents/{doc_id}` | PATCH | 更新元数据（标题/作者/年份/期刊/标签/备注/收藏） |
| `/api/kb/documents/{doc_id}` | DELETE | 删除文献（`delete_file=true` 同时删源文件） |
| `/api/kb/documents/{doc_id}/reindex` | POST | 单篇重建索引 |
| `/api/kb/index-pending` | POST | 批量补齐未索引文献 |
| `/api/kb/index-report` | GET | 全库索引一致性扫描（只读） |
| `/api/kb/repair-index` | POST | 全库修复缺失索引（`dry_run=true` 只扫描） |
| `/api/kb/dedupe-enrich` | POST | 去重、回填元数据并由 LLM 生成/刷新主题标签（`delete_duplicates=false` 只合并不删索引） |
| `/api/kb/export` | GET | 导出清单（`format=csv/json`） |

接口与服务的对应实现见 `app/api/routes/kb_routes.py`、`app/services/kb_service.py`，研究内容梳理见 `主要研究内容.md`。

## 会话、记忆与检索配置

会话数据存放在 SQLite 的 `sessions` 表：`id / title / created_at / updated_at / history / summary / meta`。`meta` 为 JSON，保存每回合的来源/图片和结构化记忆。旧数据库启动时自动执行 `ALTER TABLE ... ADD COLUMN meta`，无需手工迁移。

```json
{
  "turns": [
    {
      "sources": [{"index": 1, "doc_title": "…", "section_title": "…", "page": 3, "text": "…"}],
      "images": [{"url": "/api/kb/figures/…/p003_01.png", "caption": "Figure 1", "page": 3}]
    }
  ],
  "memory": {
    "schema": "chatsr.session_memory.v1",
    "topic": "本会话的研究主题",
    "scope": {
      "selected_doc_paths": ["…"],
      "doc_titles": ["…"],
      "tags": ["RAG"],
      "year_from": 2024,
      "year_to": null,
      "favorite_only": false
    },
    "answered_points": [{"question": "…", "summary": "…", "citations": ["…"]}],
    "open_questions": [{"question": "…", "reason": "…"}]
  }
}
```

- **每回合持久化**：`sources` 与 `images` 按问答对写入 `meta.turns`；重新加载会话时只对确有来源/图片的回答附加字段，旧数据结构保持不变。
- **删除单轮**：`DELETE /api/sessions/{id}/turns/{turn_index}` 以整轮问答为单位删除，`history` 与 `meta.turns` 同步弹出同一索引；同时清理 `memory.answered_points/open_questions` 中问题前缀匹配的条目，若删除的是首轮则把 `topic` 顺延到剩余首轮问题。前端在助手气泡工具栏提供「删除本轮」，删除成功后只刷新当前会话消息与记忆。
- **批量删除会话**：`POST /api/sessions/batch-delete` 接收 `session_ids`，去重并逐个校验 UUID 后统一删除；前端「管理」按钮切换多选态，勾选会话后在会话栏内一次删除选中项，若当前会话被删除则自动新建空会话。
- **结构化记忆**：每轮结束后更新主题、已答要点和未决问题；检索范围单独保存到 `scope`；无证据、拒答或明确“背景知识不足”的回答进入未决问题，绝不记为已答结论；已答要点只在当前回合有来源且回答未声明证据不足时记录。同一问题重复出现时只保留最新结论；问题一旦有结论就从“未决”中移除；已确认问题再次遇到拒答时仍保留原结论，不制造“已答/未决”冲突。
- **记忆注入**：回答、检索门控和查询规划前渲染固定块「会话记忆」，只包含研究主题、已确认结论和未决问题；已确认结论不带引用台账，未决问题不带失败原因，只保留下一轮理解指代所需的信息；检索范围、旧引用编号、文献清单不进入模型上下文。
- **上下文分工**：结构化记忆负责主题、结论和未决问题；后台摘要只负责“对话脉络 / 关键术语与指代 / 用户偏好与约束”，不再重复主题、检索范围、已确认结论和未决问题，避免同一内容在提示词中出现两遍。
- **摘要标准化**：后台历史压缩按固定字段生成「对话脉络 / 关键术语与指代 / 用户偏好与约束」，摘要定位为承接上下文，不作为事实依据。
- **每会话检索范围**：`scope` 独立保存，互不影响；打开会话时恢复该会话的文献/标签/年份/收藏范围；旧会话没有 `memory.scope` 时回到全库检索，不沿用上一个会话；新建会话默认全库。
- **配置入口**：会话行右侧齿轮按钮进入该会话专属配置页，会话栏底部的「检索配置」入口作用于当前会话；范围修改 500ms 防抖自动保存，点击“返回问答”立即保存。
- **生成参数**：`max_length / context_len / temperature` 仍是浏览器全局偏好（localStorage），不属于单个会话的检索范围。

## 问答编排与证据纪律

检索阶段由 `app/core/qa_graph.py` 用 LangGraph 状态图编排，节点显式对应各阶段：
`resolve_intent → validate_document_scope → select_strategy → expand → retrieve → grade`，证据不足时 `rewrite`（按缺失槽位换策略，或使用原始提问重试一次）→ 仍不足则 `abstain`。
图只负责编排，生成仍是独立的流式链路，因此不影响 SSE 输出；设置 `CHATSR_QA_GRAPH=0` 可回退到原有过程式流水线，图执行异常也会自动回退。

### 检索策略注册表与证据契约

- **策略注册表**：`app/core/retrieval_strategies.py` 定义文档概述、一般概述、事实检索、方法机制、实验结果、跨文献对比、综述脉络、空白分析、追问、附件十类策略；每条策略声明流水线、查询增强词、所需证据槽位、最小证据数和失败回退策略。
- **确定性选择**：策略由意图 + 强/弱关键词加权分数 + 文档数 + 会话历史选出，模型不能自由发明策略；每条策略声明 `min_selection_score` 与 `selection_priority`，多意图冲突按得分和优先级消解，`qa_graph` 日志记录 `strategy_scores`。
- **独立检索流水线**：方法机制只召回 Method 章节元素（空时回退 Method 章节级）；实验结果只召回表格或 Experiment/Results 章节元素；综述脉络按论文枚举，读取摘要与引言/相关工作/结论章节；空白分析只扫描局限/未来工作/讨论/结论章节；追问把上一轮用户问题拼入检索查询；不再让这些策略共用同一条 fact/overview 流水线。
- **元数据驱动**：章节过滤同时使用 `is_noise_section`、`section_title`、`section_hierarchy`；综述/空白排序使用 `section_number`、`start_page`、`chunk_count`；实验用 `element_type` 识别表格；引用透传 `paper_title`、`paper_file_name`、`paper_page_count`、`section_number`、`page_start`、`page_end`、`year`、`source_type` 等字段。论文年份从 `year / publish_year / publication_year / published_at / date` 兼容提取，缺失时保持未知。
- **证据契约**：`app/core/evidence_contract.py` 把引用映射为槽位报告（槽位状态、充分性、缺失槽位、下一策略），而不是只用一个 rerank 分数或 LLM 的“够了没有”；对比的 `aspect` 槽位要求至少两个不同维度标签，`lineage` 识别年份/综述章节角色，`gap` 识别局限/未来工作角色。
- **定向重检**：有证据但槽位缺失时，`rewrite` 按缺失槽位换策略再检一次；完全无证据时保持原策略并用原始提问重试，仍为空才拒答。当前上限为一次证据重检，避免在空库或弱证据上反复消耗。
- **跨文献对比**：`RagRetrievalService._run_per_document_fact` 按“每篇文献 × 问题/方法/数据/指标/结果/局限”六个维度分别走事实检索，引用带 `comparison_aspect` 与 `comparison_doc_hash` 标签后去重合并；单轮最多处理 5 篇，避免全库并行导致延迟失控。

### P2 精读与对比 Agent

- **精读 Agent**：`POST /api/agents/reading`，传入 `doc_id`，按论文/章节/元素三层真实索引读取；输出大纲、贡献/方法/实验/局限笔记、表格与图片、关键术语、执行 trace 和章节页码引用。`focus` 命中方法/实验/局限/贡献时优先分配章节预算，并把剩余预算的一半留给重点类别；输出 `focus_category`、`budget`、`coverage_ratio` 与 `evidence_count`。证据缺失时标 `missing_notes`，不用模型补写。
- **章节角色**：按标题前缀、层级与父章节继承判定 Abstract / Introduction / Related Work / Method / Experiment / Limitation / Discussion / Conclusion / References；没有 3/4 父章节时，3.1–3.4 这类子章节按一级编号推断角色，避免把 4.1 ImageNet Classification 误判为 other；子章节自动继承 Method / Experiment 角色，解决“3.1 Forward process”这类无 method 关键词的方法章节。
- **对比 Agent**：`POST /api/agents/comparison`，对 2–5 篇论文逐篇 × 六维抽取原文，输出 `rows` 矩阵；单元格状态为 `supported / not_reported / conflict`，行级再区分 `supported / partial / insufficient / conflict`。`result` 维度会跨文献比较证据方向，单独输出 `conflict_aspects`；`question` 命中维度词时优先排列相关维度，并写入综合结论。`status` 在所有单元格均无证据时为 `insufficient`。
- **辅助接口**：`GET /api/agents/aspects` 返回六个对比维度及中文标签；所有证据都带 `doc_hash / section_title / section_number / page_start / page_end / quote`。

- **证据优先与拒答**：检索不到任何证据时不再调用生成模型，直接返回可操作的拒答说明（换问法 / 勾选文献 / 放宽检索范围 / 补齐索引），SSE `done` 事件携带 `abstained` 与 `abstain_reason`；设置 `CHATSR_ABSTAIN=0` 可退回“无证据也生成”的旧行为
- **引用一致性**：来源归属优先由模型判定，失败则退回回答中的 `[n]` 标记；两者都不可用时列出全部来源并显式标注“仅供参考”，不再把全部来源伪装成已引用；回答中出现超出本轮来源数量的编号会记录告警
- **检索范围过滤**：文献库中维护的标签 / 年份 / 收藏可作为检索范围，`KbService.resolve_scope_hashes()` 把标注解析为 `doc_hash` 集合，与“用户勾选文档”取交集后传给检索层；范围为空时直接判为空证据
- 相关接口参数：`/api/chat/stream` 新增 `scope_tags_json`、`scope_year_from`、`scope_year_to`、`scope_favorite_only`

## 启动方式

安装依赖：

```bash
# Windows (cmd)
.venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS / Linux
.venv/bin/pip install -r requirements.txt
```

启动服务（默认 DeepSeek API 模式）：

```bash
# Windows (cmd)，先设置密钥
set DEEPSEEK_API_KEY=sk-你的密钥
.venv\Scripts\python.exe -m app.api.fastapi_app        # host/port 等读 config.ini
# 或显式指定 host/port（默认只监听本机；需要局域网访问再改 0.0.0.0）
.venv\Scripts\python.exe -m uvicorn app.api.fastapi_app:app --host 127.0.0.1 --port 8000
# macOS / Linux
export DEEPSEEK_API_KEY=sk-你的密钥
uvicorn app.api.fastapi_app:app --host 127.0.0.1 --port 8000
```

### 配置文件 config.ini

项目根目录的 `config.ini` 集中管理重要参数，改配置无需改代码。优先级：
**命令行参数 > 环境变量 > 页面保存的 `data/settings/llm.json` > config.ini > 代码内置默认值**。可用 `CHATSR_CONFIG` 指向其他配置文件。

| section | 关键项 |
|-----|-------|
| `[server]` | `host`, `port` |
| `[llm]` | `gen_model_type`(deepseek/ollama), `gen_model_name`, `api_protocol`, `api_base_url`, `api_key`, `api_timeout`, `ollama_host` |
| `[rerank]` | `rerank_model_name` |
| `[chunking]` | `chunk_size`, `chunk_overlap` |
| `[history]` | `history_max_turns`, `history_keep_last_turns` |
| `[retrieval]` | `query_expansion` |
| `[docling]` | `docling_use_ocr`, `docling_table_structure` |
| `[storage]` | `chroma_persist_directory` |

默认 `host=127.0.0.1`，只允许本机访问。若改成 `0.0.0.0` 暴露到局域网，请注意当前只有 LLM 设置类接口做了本机来源校验，文献删除/重建索引等写接口没有额外鉴权，建议配合防火墙、反向代理或访问令牌使用。

### LLM API 页面配置

顶部导航「LLM 设置」（`#/llm`）提供独立的生成模型配置页，不用再手改 `config.ini` 或环境变量：

- **可配置项**：配置名称、模型类型（DeepSeek / OpenAI 兼容 / Anthropic）、接口协议、Base URL、模型名、API Key、超时（5–600 秒）、API 版本。
- **独立保存**：每条配置作为独立档案保存在 `data/settings/llm.json`，可保存多条；左侧「保存配置」只落盘，不切换运行时，「保存并应用」才会立即生效。
- **配置列表**：右侧「已保存的配置」逐条展示名称、类型、模型、Base URL、密钥掩码与超时，每条提供「编辑 / 应用 / 删除」；编辑只回填表单，应用才热切换，删除不会强行改动当前运行模型。
- **预设与测试**：提供 DeepSeek / OpenAI / Anthropic 常用预设；「测试连接」按当前表单或正在编辑的档案发起一次极短真实请求，失败信息经过密钥脱敏后返回。
- **持久化**：文件同时保存 `profiles`（全部档案）、`active`（最后一次应用快照）和 `active_id`；启动时只把 `active` 合并到配置，未应用的档案不影响启动模型。
- **热切换**：应用配置后同时替换运行时 `rag.llm`、`rag.chains` 和 `rag.query_expander.chains`，无需重建 embedding / 检索索引，也无需重启进程。
- **脱敏**：`GET /api/system/llm` 里的当前配置和档案列表都只返回 `api_key_masked`（如 `sk-…8914`），API Key 明文不会回传前端或写入日志；编辑时留空表示沿用该档案密钥。
- **本机限制**：保存、应用、删除与连接测试只接受来自 `127.0.0.1` / `::1` 的请求，避免局域网其他机器在无认证情况下改写密钥或触发外部请求。
- **文件结构**：`{"version": 2, "active_id": "llm-…", "active": {…}, "profiles": [{"id": "llm-…", "name": "DeepSeek 主力", …}]}`；`active` 仅保存最后一次应用的完整配置，供启动时覆盖 `config.ini`。
- **环境变量优先级**：页面配置在启动时低于环境变量；页面会提示当前哪些环境变量覆盖了 API Key / Base URL / 模型名，避免误以为页面配置在重启后一定生效。
- **兼容旧配置**：旧版单配置扁平 `llm.json` 会迁移为一条档案；没有保存档案时，当前 `config.ini` / 环境变量配置仍正常显示。

### 主要 CLI 参数

| 参数 | 默认值 | 说明 |
|-----|-------|------|
| `--gen_model_type` | `deepseek` | 生成模型类型（`deepseek` / `ollama` / 其他 API 兼容类型） |
| `--gen_model_name` | `qwen2.5:3b` | 模型名称；API 模式下为服务商模型名 |
| `--ollama_host` | `http://127.0.0.1:11434` | Ollama 服务地址 |
| `--rerank_model_name` | `models/bge-reranker-base` | Rerank 模型名称或路径 |
| `--chunk_size` | `256` | 分块大小 |
| `--chunk_overlap` | `30` | 分块重叠 |
| `--query_expansion` | `True` | 启用查询扩展 |
| `--docling_use_ocr` | `True` | 启用 OCR |
| `--docling_table_structure` | `True` | 启用表格结构提取 |

## 界面（Vue 3 前端）

根路径 `/` 提供 Vue 3 + Vite + Naive UI 单页应用，源码在 `frontend/`，构建产物 `frontend/dist` 由 FastAPI 直接托管（见 `app/api/fastapi_app.py`）。项目不再挂载 Gradio；若 `frontend/dist/index.html` 不存在，根路径返回 503 并提示执行 `npm run build`。

```bash
# 构建产物（FastAPI 的 "/" 会直接读取 dist）
cd frontend
npm install
npm run typecheck
npm run build

# 开发模式：Vite 5173 端口，/api 代理到 127.0.0.1:8000
npm run dev
```

- **页面拆分**：`#/chat` 问答、`#/settings` 检索配置、`#/llm` LLM API 设置、`#/kb` 文献库；hash 路由，服务端不需要 rewrite 规则；所有页面按浏览器视口满宽铺开，不做居中限宽
- **问答页**：左侧会话栏（宽 430px，窗口 901–1180px 时 350px；搜索、新建、管理下拉：重命名/删除/清空；标题最多显示 3 行、超长悬停看全文；「检索配置」入口固定在会话栏底部，显示当前已选文献数，点击进入配置页）；每条会话记录右侧悬停出现「齿轮」和「×」：齿轮打开该会话独立的检索配置页，× 点击直接删除该会话（二次确认，回答生成中会提示先停止）；主区是单列对话流；用户与模型两侧的气泡都按 Markdown 渲染（标题、多层列表、表格、代码块、引用块、链接、图片，`html:false` 防注入，表格超出宽度时气泡内横向滚动），回答末尾的「回答引用内容」自动拆成独立的「引用来源」区块（编号 + 文献名 + 章节 + 页码），并提供「复制 Markdown」按钮复制原文；命中文献内嵌图片时，回答最末尾额外展示「相关图片」：原图 + 图注（无图注时回退为「第 N 页配图」），图片随 SSE `done` 事件的 `images` 字段下发、不进入 LLM 上下文；顶部一行检索范围 chips（文档 N 篇 / 标签 / 年份 / 仅收藏）随配置实时联动；输入条固定在底部，Enter 发送、Shift + Enter 换行，流式过程中提供「停止」；输入条左侧提供「上传文件」，支持 PDF / DOCX / Markdown / TXT，上传后进入附件模式：隐藏检索范围、跳过知识库检索，只以该文件内容为背景回答，可随时移除或更换。点击「引用来源」中的任一条，会在右侧抽屉展开该来源的原文段、文献名、章节与页码（只展示命中的引用原文段，不含检索上下文与内部元信息；原文随 SSE `done` 事件的 `sources` 字段下发，按来源去重并与展示编号一一对应，单条最多 4000 字符，超长截断；`sources` 与配图按回合写入会话存储，重新进入或切回该会话后仍可点击展开）
- **检索配置页**：左栏为检索范围（标签 / 年份区间 / 仅收藏，标签输入框与年份起止均与标签同一行，卡片右上角「清空筛选 / 筛选」，提示语「只在这些文献上做检索与引用」紧贴标题右侧，点筛选会把命中的文献直接勾选到「参与检索的文档」）与参与检索的文档（标题右侧实时提示当前范围：全库检索 / 未勾选 = 检索全部 / 仅检索勾选 N 篇；表格沿用文献库列结构，只保留「文献 / 文件 / 年份 / 标签」四列并带分页条，首列为勾选框，点击整行即可勾选/取消，选中行高亮），右栏为上传文献（点击选择或拖拽入库，支持 PDF / DOCX）与生成参数（max_length / context_len / temperature，带上下限约束）；窄屏按该顺序堆叠。检索范围按会话独立保存：从会话齿轮进入时只读写该会话的 `memory.scope`，修改后 500ms 防抖自动保存到会话存储，不再写入全局 localStorage；新建会话默认全库检索。生成参数（max_length / context_len / temperature）是全局偏好，保存在 localStorage，不随会话切换。
- **LLM API 设置页**：`#/llm` 独立页面，左栏为配置表单（配置名称 / 模型类型 / 协议 / Base URL / 模型名 / API Key / 超时 / API 版本）、常用服务预设、测试连接、保存配置与保存并应用；右栏为「已保存的配置」列表，每条独立展示并带编辑 / 应用 / 删除按钮，下方是当前运行状态（模型类型、模型名、协议、Base URL、密钥掩码、超时、当前应用配置、已保存数量与更新时间）。保存配置只落盘，点击「应用」才热切换；API Key 输入框留空表示沿用该配置已保存的密钥。
- **文献库页**：六项指标（已索引 / 章节 / 片段 / 待索引 / 文件缺失 / 存储占用）、筛选（关键词 / 标签 / 状态 / 排序 / 仅收藏）、分页表格（「操作」列固定在最右）；列表展示文献、文件、作者、期刊/会议、年份、页数、摘要标识、标签、状态、章节/片段数、大小、文件更新时间与元数据更新时间；顶部提供刷新、补齐索引、修复索引（扫描后确认并回显剩余问题）、去重并补元数据（回填元数据并由 LLM 生成/刷新主题标签）、CSV/JSON 导出；点击行在右侧展开详情与元数据编辑（宽 440–620px 自适应，卡片高度与左侧文献列表底部对齐、正文独立滚动条，表头与底部操作常驻），并展示章节结构（节标题 / 页码范围 / 片段数）；可保存、重建索引（使用接口返回的最新 `doc_id` 刷新详情，解析/复用已入库分块分别提示）、删除（可选同时删除源文件）
- **状态**：顶部一行圆点表示模型加载、索引落盘、语料篇数，每 20 秒刷新一次 `/api/health` 与 `/api/embeddings/status`
- **流式协议**：前端直接消费 `/api/chat/stream` 的 SSE 帧（`start` / `delta` / `done` / `error`），`done` 事件带 `abstained` 时按拒答呈现；带 `images` 时渲染回答末尾配图，带 `sources` 时供引用来源抽屉读取原文段；带 `attachment_mode` 时表示本轮为附件问答，未走知识库检索
- **会话记忆**：每个会话独立保存结构化的 `memory`（`schema/topic/scope/answered_points/open_questions`），随会话写入 SQLite `meta`；检索前把记忆渲染成固定「会话记忆」块，只提供研究主题、已确认结论和未决问题，不作为事实依据；检索范围按会话独立保存，切换会话时恢复该会话的文献/标签/年份/收藏范围，旧会话无记忆时回到全库检索；后台压缩摘要按「对话脉络 / 关键术语与指代 / 用户偏好与约束」生成，不再重复结构化记忆里的主题、范围、结论与未决问题

## 文献内嵌图片

- **解析**：`PdfPipelineOptions.generate_picture_images=True`（`images_scale=2.0`），图片保存为 `corpus_embs/figures/{doc_hash}/p{页码}_{序号}.png`；宽度 < 80、高度 < 60 或宽高比过大的装饰性细条会被跳过
- **映射**：图片的 `url / caption / page` 以 JSON 字符串写入同页文本 chunk 的 `images` 元数据；该页没有 chunk 时挂到相距 1 页以内的最近 chunk，不单独建图级索引
- **下发**：检索命中带图 chunk 时，引用 citation 透传 `images`，SSE `done` 事件携带 `images` 列表；图片只用于前端展示，不写入 prompt、不进入模型上下文
- **访问**：`GET /api/kb/figures/{doc_hash}/{filename}`，只读返回 PNG，并对 `doc_hash` 与文件名做白名单校验，防止路径穿越
- **生效条件**：功能上线前已入库的文献需要执行一次重建索引，才会生成图片并写入 chunk 元数据

## 代码规范

- `pyproject.toml` 统一 Ruff 配置：行宽 100、目标 Python 3.10、默认检查 `E4 / E7 / E9 / F / I`、格式化使用双引号。
- 提交前执行：

```bash
.venv\Scripts\python.exe -m ruff format app tests
.venv\Scripts\python.exe -m ruff check app tests
```

- `app/api/gradio_app.py`、`app/utils` 的历史 React 静态资源与 Gradio 依赖已删除；根路径只托管 `frontend/dist`，未构建时返回 503。

## 测试

运行关键回归测试：

```bash
# Windows (cmd)
.venv\Scripts\python.exe -m unittest tests.test_rag_regressions
.venv\Scripts\python.exe -m unittest tests.test_kb_service
.venv\Scripts\python.exe -m unittest tests.test_document_title
.venv\Scripts\python.exe -m unittest tests.test_qa_flow
.venv\Scripts\python.exe -m unittest tests.test_hierarchical_helpers
.venv\Scripts\python.exe -m unittest tests.test_rag_helpers
.venv\Scripts\python.exe -m unittest tests.test_llm_settings
# macOS / Linux
.venv/bin/python -m unittest tests.test_rag_regressions
.venv/bin/python -m unittest tests.test_kb_service
.venv/bin/python -m unittest tests.test_document_title
.venv/bin/python -m unittest tests.test_qa_flow
.venv/bin/python -m unittest tests.test_hierarchical_helpers
.venv/bin/python -m unittest tests.test_rag_helpers
.venv/bin/python -m unittest tests.test_llm_settings
```

当前全量回归 246 项通过（截至本次更新），覆盖：

- 会话存储：每回合 `sources/images` 落盘、重载后恢复、结构化 `memory`、同问题结论合并与未决问题清理、记忆块剔除引用台账/失败原因、检索范围单独保存且不新增回合、压缩后元数据按问答对重新对齐、删除首/中/末轮后 `history` 与 `meta.turns` 仍对齐并清理对应记忆、删除单轮 REST 接口、批量删除选中会话；
- LLM 设置：多条配置独立保存/编辑/应用/删除、API Key 掩码不泄露明文、URL/协议/超时校验、留空沿用档案密钥、应用后同步替换 `llm/chains/query_expander.chains`；
- 引用链路：来源去重、原文段净化（去除内部元信息与上下文）、`MAX_SOURCE_DETAIL_CHARS=4000` 截断；
- 图片链路：Docling 图片过滤、按页挂载、`/api/kb/figures` 白名单路由、SSE `images` 下发；
- 检索与问答：分层检索辅助、查询扩展、历史压缩、`resolve_intent → validate_document_scope → select_strategy → expand → retrieve → grade` 编排图的正常/定向重检/拒答/回退、策略注册表与证据契约、检索范围过滤与 SSE 拒答透传；
- 对话附件：Markdown / TXT / DOCX（段落+表格）/ PDF 解析、字符分块与预算选择、附件引用构造、删除落盘记录，以及附件模式短路知识库检索；
- 文献库：元数据登记、状态校验、删除/重建/导出；Docling 首页标题优先、PDF / DOCX 首屏标题兜底、全大写标题规范化与作者行截断，并将真实标题写入 `paper / section / element` 三层向量 metadata；
- 文献库维护：索引一致性扫描与修复（待索引、半残索引、哈希变化、源文件缺失、孤立向量）、重复标题合并与元数据回填、PDF 首屏作者/年份/会议抽取、LLM 主题标签生成与元数据变化刷新、人工标签保护、列表维护接口契约。
