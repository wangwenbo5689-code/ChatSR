# MCP 服务端与个人知识库

> 状态：MCP 服务端已挂载在 `/mcp`（10 个工具 + 3 个 resource），个人知识库与科研文献库物理隔离；后端 400 项测试通过。本文记录两者的数据落点、接口、检索口径与外部接入方式。

## 一、能力与代码位置

| 能力 | 入口 | 主要代码 |
| --- | --- | --- |
| 个人知识库（笔记 / 文稿 / 资料） | `/api/personal-kb/*`、前端「个人知识库」页 | `app/services/personal_kb_service.py`、`app/services/personal_kb_chunker.py`、`app/api/routes/personal_kb_routes.py` |
| 外部 Agent 调用（MCP） | `POST /mcp`、`GET /mcp/info` | `app/mcp/server.py`、`app/api/routes/mcp_routes.py`、`scripts/chatsr_mcp_stdio.py` |
| 科研技能 | `GET /api/skills`、聊天表单 `skill_id` | `app/core/skill_registry.py`、`skills/*/SKILL.md` |
| 执行模式路由 | 聊天入口内部 | `app/core/mode_registry.py` |
| SQLite 公共工具 | 被上面两套库复用 | `app/core/db_utils.py`（`open_sqlite` + `normalize_tags`） |

## 二、个人知识库

### 2.1 数据落点

全部落在 `data/personal_kb/`（已被 `.gitignore` 覆盖）：

```text
data/personal_kb/
├── personal_kb.db   # SQLite：personal_documents / personal_chunks / personal_chunks_fts(FTS5)
└── files/           # 上传原件
```

向量写入同一个 Chroma 目录（`corpus_embs/chroma_bgem3`）下的独立集合 `personal_kb_chunks`，与文献库集合互不干扰；复用全局 embedding 函数，不额外加载模型。

### 2.2 支持格式与分块

支持 `.md / .markdown / .txt / .pdf / .docx / .tex / .py / .json / .yaml / .yml / .csv`，单文件受 `config.ini` 的 `max_file_size_mb` 限制。

分块按 Markdown 标题（`#`~`####`）切块并维护 `heading_path`，长段落在 `target_chars=520 / overlap_chars=80` 下按句切分并保留重叠，同标题下的碎块会合并到上限以内。表格与代码块按整块保留，不参与句子切分。

### 2.3 REST 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/personal-kb/overview` | 文档数、分块数、向量数、分类统计、支持格式 |
| GET | `/api/personal-kb/documents` | 列表，支持 `keyword / category / tag / page / page_size` |
| GET | `/api/personal-kb/documents/{doc_id}` | 单篇详情（含全文） |
| POST | `/api/personal-kb/notes` | 新建笔记，body：`{title, content, category, tags}` |
| POST | `/api/personal-kb/upload` | 多文件上传，form：`files`、`category`、`tags_json` |
| PATCH | `/api/personal-kb/documents/{doc_id}` | 改标题 / 正文 / 分类 / 标签，改正文会重建索引 |
| DELETE | `/api/personal-kb/documents/{doc_id}` | 删除文档与对应向量 |
| POST | `/api/personal-kb/documents/{doc_id}/reindex` | 单篇重建分块与向量 |
| POST | `/api/personal-kb/search` | 检索，body：`{query, top_k, category, doc_ids}` |

### 2.4 检索口径

1. **召回**：FTS5 BM25 词法召回 + Chroma 稠密向量召回，两路各取 `max(top_k*3, 18)` 候选；
2. **融合**：RRF（`k=60`）；
3. **精排**：命中的前 12 条交给 rerank 模型，失败则保留 RRF 顺序（只告警、不中断）。

`category` 与 `doc_ids` 过滤**下推到召回阶段**（FTS 的 SQL `AND doc_id IN (...)`、Chroma 的 `$and` 条件），不是在融合后再筛。原因是融合后再过滤会把候选池挤满别的文档，导致"限定单篇检索返空"。

### 2.5 接入聊天

聊天表单（`POST /api/chat`）新增 `kb_source`：

- `literature`（默认）：只查科研文献库；
- `personal`：只查个人知识库，模式直接落 `personal_kb`，`deep_mode` / `compare_mode` 在该模式下自动失效；
- `both`：文献库走完整检索链路，个人库取 top3 作为"补充参考"拼进上下文，不替换文献引用。

生成模型不可用时会推送 `MODEL_UNAVAILABLE` 错误事件，而不是提交一条空回答。

## 三、MCP 服务端

### 3.1 传输与自检

- 端点：`POST /mcp`，JSON-RPC 2.0，协议版本 `2024-11-05`；
- 自检：`GET /mcp/info` 返回端点、stdio 桥命令与工具名清单；
- 支持方法：`initialize` / `notifications/initialized`（返回 204）/ `ping` / `tools/list` / `tools/call` / `resources/list` / `resources/read`。

服务端与 Web 服务同进程挂载，**不需要额外起进程**；好处是避免多进程同时打开同一个 Chroma 目录造成文件锁冲突。

两点实现约束值得记住：

- 工具内部跑的是精读、对比、向量检索这类秒级到分钟级的阻塞调用，所以路由层用 `run_in_threadpool` 执行。否则会冻结事件循环，把同进程所有 SSE 问答流和健康检查一起卡住。
- 坏 JSON 返回 JSON-RPC `-32700 Parse error`，而不是 HTTP 500。

### 3.2 工具清单

| 工具 | 主要参数 | 说明 |
| --- | --- | --- |
| `list_papers` | `tag / year_from / year_to / favorite_only / limit` | 已索引文献清单，返回 `doc_hash` |
| `search_papers` | `query`、`doc_hashes`、`top_k` | 混合检索，返回带页码与章节的可溯源证据 |
| `get_paper_outline` | `doc_hash` | 章节目录（`section_id`、页码、字数）与表格清单（`element_id`） |
| `read_paper_section` | `doc_hash`、`section_id`、`offset`、`limit` | 按窗口读章节原文，默认 2000 字符，上限 6000 |
| `read_paper_table` | `doc_hash`、`element_id`、`limit` | 读单个表格元素的完整 Markdown |
| `deep_read_paper` | `doc_hash`、`question` | 自主精读 Agent，返回四模块笔记 |
| `compare_papers` | `doc_hashes`（2–5 篇）、`aspects` | 六维对比矩阵 + 综合归纳 |
| `export_bibtex` | `doc_hashes`（省略则全库） | 导出 BibTeX，便于外部写作 Agent 生成 `\cite{}` |
| `list_personal_docs` | `keyword / category / limit` | 个人知识库清单 |
| `search_personal_kb` | `query`、`top_k`、`category` | 个人知识库混合检索 |

Resource：`chatsr://papers`、`chatsr://skills`、`chatsr://personal-kb`。

典型调用序列是 `list_papers → get_paper_outline → read_paper_section × N`。为避免同一篇论文被重复装配 N 次，三个读工具共用按 `doc_hash` 复用的 `DocumentReader` 缓存（TTL 300 秒、最多 4 篇、读操作按文档加锁串行，因为角色推断带内部状态）。文献重建索引后缓存自然过期。

注意 `list_papers` 返回的 `doc_hash` 来自知识库列表项的 `doc_id` 字段，两者是同一个值。

### 3.3 stdio 桥与客户端配置

只支持 stdio 的客户端（Claude Code / Cursor / Codex）用 `scripts/chatsr_mcp_stdio.py` 转发：从 stdin 读换行分隔的 JSON-RPC，POST 到 `CHATSR_MCP_URL`（默认 `http://127.0.0.1:8000/mcp`），把响应写回 stdout。

```json
{
  "mcpServers": {
    "chatsr": {
      "command": "E:\\chatSR\\projects\\ChatSR\\ChatSR-main\\.venv\\Scripts\\python.exe",
      "args": ["E:\\chatSR\\projects\\ChatSR\\ChatSR-main\\scripts\\chatsr_mcp_stdio.py"],
      "env": { "CHATSR_MCP_URL": "http://127.0.0.1:8000/mcp" }
    }
  }
}
```

前提是 ChatSR 服务已启动；服务未启动时桥会返回 `-32000` 并提示端点不可达，而不是静默超时。

### 3.4 安全边界

- 默认未开启 `--auth-enabled` 时，`/mcp` 与本机 Web 界面同信，仅监听 `127.0.0.1`；请勿直接将服务暴露到公网。
- 开启 `--auth-enabled` 多人协作后，`/mcp` 与网页共用登录态（Bearer Token / Session Cookie），且个人知识库相关工具只操作当前登录账号的文档，文献库删除/模型修改仅管理员可操作。

## 四、科研技能与执行模式

### 4.1 技能

`GET /api/skills` 与 `GET /api/system/skills` 返回已注册技能；聊天表单传 `skill_id` 时，技能正文会追加到静态 system prompt 的 `【当前激活科研技能】` 段之后，对常规问答、精读、对比与统一研究 Agent 都生效。前端左下角「设置 → 技能管理」与 `POST/PUT/DELETE /api/system/skills` 支持在线新增、编辑和删除自定义技能并**即时热生效**，无需重启服务。

现有四个：`academic-polish`（学术润色）、`ccf-paper-reviewer`（CCF 审稿意见）、`related-work-writer`（相关工作）、`research-idea-gap`（选题缺口）。

新增技能只需在 `skills/<目录>/SKILL.md` 写 frontmatter + 正文，无需改代码：

```markdown
---
id: my-skill
name: 我的技能
short_label: 技能简称
description: 一句话说明适用场景
recommended_modes:
  - kb_qa
  - reading
temperature_hint: 0.2
---

（这里写要追加到 system prompt 的正文指令）
```

注册表在进程启动时扫描 `skills/*/SKILL.md` 初始化，之后通过技能管理接口所做的增删改会实时同步更新到内存与磁盘。

### 4.2 执行模式

`app/core/mode_registry.py` 把路由条件集中声明，按 `priority` 升序取第一个命中项：

| 模式 | 优先级 | 命中条件 | 轨迹 |
| --- | --- | --- | --- |
| `attachment` | 10 | 带附件（与知识库检索互斥） | 不展示 |
| `comparison` | 20 | 选中 2–5 篇 + 对比开关或对比意图（单篇指代词追问不触发） | 展示 |
| `reading` | 30 | `deep_mode`，或选中 1 篇 + 精读意图 | 展示 |
| `direct` | 40 | 关闭知识库检索 | 不展示 |
| `kb_qa` | 50 | 兜底（常规知识库问答，或在开启自主研究时进入 `research`） | 展示 |

`kb_source=personal` 时在路由结果之上覆盖为 `personal_kb`；当模型发生致命失效（如 401/402/429/断连/`LLM_FATAL`）时直接向前端返回明确错误并终止，不再回退到其他同样依赖 LLM 的链路。