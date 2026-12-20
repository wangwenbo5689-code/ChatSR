# ============================================================
# 上下文管理：asynccontextmanager 用于处理 FastAPI 的 lifespan 事件
# 应用启动时加载模型，关闭时执行清理（yield 之后的代码）
# ============================================================
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path

# FastAPI 核心
from fastapi import FastAPI, HTTPException, Request, Response

# CORS 中间件：允许跨域请求
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# 静态文件服务：挂载前端页面
from fastapi.staticfiles import StaticFiles

# 日志
from loguru import logger

# ============================================================
# 内部模块导入
# - app_config: CLI 参数解析和运行时配置构建
# - app_context: 应用共享上下文
# - routes: 7 个路由模块（agent, chat, corpus, embedding, kb, session, system）
# - rag_runtime: RAG 运行时引导（模型加载）
# ============================================================
from app.api.app_config import build_runtime_config, parse_runtime_args
from app.api.app_context import build_app_context
from app.api.routes import (
    agent_router,
    auth_router,
    chat_router,
    corpus_router,
    embedding_router,
    export_router,
    kb_router,
    mcp_router,
    online_search_router,
    personal_kb_router,
    session_router,
    system_router,
)
from app.core.rag_defaults import (
    API_GENERATE_MODEL_TYPES,
    API_KEY_ENV_NAMES,
    DEFAULT_OLLAMA_HOST,
    EMBEDDING_MODEL_NAME,
)
from app.core.rag_runtime import RagBootstrap

# Windows 注册表常缺少 .mjs 或将 .js/.css 映射错误，提前显式修正确保 pdf.js worker 等 ES 模块正常加载
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")


def create_app(config=None):
    """
    创建并配置 FastAPI 应用的工厂函数。

    参数:
        config: 可选的 ApiRuntimeConfig 实例。
               如果为 None，则从 CLI 参数解析。
    返回:
        配置好的 FastAPI 应用实例。
    """
    # --------------------------------------------------------
    # 1. 运行时配置
    #    - 如果未传入 config，通过 parse_runtime_args() 解析 CLI 参数
    #    - 再通过 build_runtime_config() 构建不可变的 ApiRuntimeConfig
    # --------------------------------------------------------
    runtime_config = config
    if runtime_config is None:
        args, _ = parse_runtime_args()
        runtime_config = build_runtime_config(args)

    # --------------------------------------------------------
    # 1.5. Preflight 环境检查
    #    在加载模型前验证关键依赖是否可用，失败则提前报错
    # --------------------------------------------------------
    def _run_preflight_checks(context, rt_config):
        """启动前的环境检查，任一失败将阻止启动"""
        import os
        import urllib.request

        model_kwargs = rt_config.model_init_kwargs
        errors = []

        generate_model_type = str(model_kwargs.get("generate_model_type") or "").strip().lower()
        if generate_model_type == "ollama":
            ollama_host = model_kwargs.get("ollama_host") or os.getenv(
                "OLLAMA_HOST", DEFAULT_OLLAMA_HOST
            )
            try:
                req = urllib.request.Request(f"{ollama_host.rstrip('/')}/api/tags", method="GET")
                urllib.request.urlopen(req, timeout=5)
                logger.info(f"Ollama 服务可达: {ollama_host}")
            except Exception:
                errors.append(f"Ollama 服务不可达 ({ollama_host})，请确认 ollama serve 已启动")

        elif generate_model_type in API_GENERATE_MODEL_TYPES:
            api_key = model_kwargs.get("api_key") or next(
                (os.getenv(env_name) for env_name in API_KEY_ENV_NAMES if os.getenv(env_name)),
                "",
            )
            api_base_url = str(model_kwargs.get("api_base_url") or "").strip()
            if not api_key:
                errors.append(
                    f"LLM API key is not configured. Set one of: {', '.join(API_KEY_ENV_NAMES)}"
                )
            if not api_base_url.startswith(("http://", "https://")):
                errors.append(f"Invalid LLM API base URL: {api_base_url}")

        embedding_provider = (
            str(model_kwargs.get("embedding_provider") or "local").strip().lower()
        )
        if embedding_provider in {
            "api",
            "openai",
            "openai_compatible",
            "siliconflow",
            "bailian",
            "jina",
        }:
            from app.core.chroma_similarity import (
                _same_embedding_model_family,
                resolve_embedding_api_key,
            )

            emb_base = str(model_kwargs.get("embedding_api_base_url") or "").strip()
            emb_key = resolve_embedding_api_key(model_kwargs.get("embedding_api_key"))
            emb_model = str(model_kwargs.get("embedding_model_name_or_path") or "BAAI/bge-m3")
            fallback_dir = str(model_kwargs.get("embedding_local_fallback_path") or "").strip()
            has_same_local_fallback = bool(
                fallback_dir
                and os.path.isdir(fallback_dir)
                and _same_embedding_model_family(emb_model, fallback_dir)
            )
            if not emb_base.startswith(("http://", "https://")):
                errors.append(f"Invalid Embedding API base URL: {emb_base}")
            if not emb_key and not has_same_local_fallback:
                errors.append(
                    "Embedding API key is not configured (set embedding_api_key or "
                    "SILICONFLOW_API_KEY / CHATSR_EMBEDDING_API_KEY / DASHSCOPE_API_KEY / JINA_API_KEY, "
                    "or prefetch local models/bge-m3 via scripts/prefetch_models.py)"
                )
        else:
            embedding_model_dir = str(
                model_kwargs.get("embedding_model_name_or_path") or EMBEDDING_MODEL_NAME
            )
            if not os.path.isdir(embedding_model_dir):
                errors.append(f"Embedding 模型目录不存在: {embedding_model_dir}")

        chroma_dir = rt_config.model_init_kwargs.get(
            "chroma_persist_directory", "./corpus_embs/chroma"
        )
        try:
            os.makedirs(chroma_dir, exist_ok=True)
            test_file = os.path.join(chroma_dir, ".write_test")
            with open(test_file, "w") as f:
                f.write("test")
            os.remove(test_file)
        except OSError:
            errors.append(f"Chroma 持久化目录不可写: {chroma_dir}")

        data_dir = rt_config.data_dir
        try:
            os.makedirs(data_dir, exist_ok=True)
        except OSError:
            errors.append(f"数据目录不可写: {data_dir}")

        if errors:
            error_summary = "\n  • ".join(errors)
            raise RuntimeError(f"启动预检失败:\n  • {error_summary}")

        logger.info("启动预检通过")

    # --------------------------------------------------------
    # 2. Lifespan 事件管理器
    #    - on_startup → preflight 检查 → 加载 LLM 模型 + 初始化本地语料
    #    - on_shutdown → yield 后的代码（当前为空）
    # --------------------------------------------------------
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        context = app.state.context

        # preflight 检查：在加载模型前验证环境
        _run_preflight_checks(context, runtime_config)

        # 模型加载需要持有 rag_lock，防止并发加载
        with context.rag_lock:
            context.model = RagBootstrap.create_runtime(runtime_config.model_init_kwargs)
        logger.info(f"model loaded: {context.model}")

        # 引导本地语料：已有持久化索引时秒级加载；首次建库放后台线程，不阻塞端口开放
        context.embedding_service.bootstrap_local_corpus(
            context.model, context.rag_lock, background=True
        )
        yield

        logger.info("应用关闭中，执行清理...")
        context.embedding_service.shutdown()
        if context.model is not None:
            try:
                del context.model
            except Exception:
                pass
            context.model = None
        # 关闭 MCP 工具线程池
        try:
            from app.mcp.server import shutdown_tool_executor
            shutdown_tool_executor(wait=False)
        except Exception:
            pass
        logger.info("应用清理完成")

    # --------------------------------------------------------
    # 3. 创建 FastAPI 实例
    #    - title: API 文档中的标题
    #    - lifespan: 替代 deprecated 的 on_event("startup"/"shutdown")
    # --------------------------------------------------------
    app = FastAPI(title="ChatSR API", lifespan=lifespan)

    # --------------------------------------------------------
    # 4. 全局异常处理器
    #    统一 JSON 错误响应格式，避免异常泄漏内部细节
    # --------------------------------------------------------
    @app.exception_handler(HTTPException)
    async def _http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "status_code": exc.status_code},
            # 保留 Retry-After 等业务必需的响应头（如登录节流 429）。
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def _generic_exception_handler(request: Request, exc: Exception):
        logger.exception(f"未处理的异常: {exc}")
        return JSONResponse(
            status_code=500,
            content={"detail": "服务器内部错误", "status_code": 500},
        )

    # --------------------------------------------------------
    # 5. 注册 CORS 中间件
    #    - allow_origins: 允许的来源列表（从配置读取）
    #    - allow_credentials: 允许携带 cookie / Authorization
    #    - allow_methods/headers: 允许的 HTTP 方法和请求头
    # --------------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(runtime_config.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
        allow_headers=["Content-Type", "Authorization"],
    )

    # --------------------------------------------------------
    # 6. 注入应用级状态
    #    - app.state.context: 共享的 AppContext（含服务实例、锁等）
    # --------------------------------------------------------
    app.state.context = build_app_context(runtime_config)

    # --------------------------------------------------------
    # 7. 注册路由（按领域拆分）
    #    - system_router: 健康检查、系统配置
    #    - embedding_router: embedding 状态/保存/加载
    #    - corpus_router: 文件上传与语料管理
    #    - kb_router: 科研文献知识库管理（元数据、检索、删除、重建索引）
    #    - agent_router: P2 科研 Agent（单篇精读、多文献对比）
    #    - session_router: 会话 CRUD 与检索范围
    #    - chat_router: 流式问答（核心端点）
    # --------------------------------------------------------
    app.include_router(system_router)
    app.include_router(auth_router)
    app.include_router(embedding_router)
    app.include_router(corpus_router)
    app.include_router(kb_router)
    app.include_router(agent_router)
    app.include_router(session_router)
    app.include_router(export_router)
    app.include_router(chat_router)
    app.include_router(mcp_router)
    app.include_router(online_search_router)
    app.include_router(personal_kb_router)

    # --------------------------------------------------------
    # 8. 前端托管
    #    - 仅托管 Vue 3 + Vite 构建产物（frontend/dist）
    #    - 未构建时根路径返回 503，并提示执行构建命令
    # --------------------------------------------------------
    frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    vue_index = frontend_dist / "index.html"

    if vue_index.is_file():
        app.mount(
            "/assets",
            StaticFiles(directory=str(frontend_dist / "assets")),
            name="vue-assets",
        )
        logger.info(f"Vue 前端已挂载到 /，产物目录: {frontend_dist}")
    else:
        logger.error(
            f"未找到 Vue 构建产物 {vue_index}；请在 frontend/ 下执行 npm install && npm run build"
        )

    @app.get("/", include_in_schema=False)
    def spa_home():
        if not vue_index.is_file():
            return JSONResponse(
                status_code=503,
                content={"detail": "前端尚未构建，请在 frontend/ 下执行 npm run build"},
            )
        return FileResponse(
            str(vue_index),
            media_type="text/html",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.get("/favicon.png", include_in_schema=False)
    def favicon_png():
        return Response(status_code=204)

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon_svg():
        return Response(status_code=204)

    return app


# ============================================================
# 模块级实例：当作为入口直接运行（如 uvicorn app.api.fastapi_app:app）
# 时，创建默认应用。
# ============================================================
app = create_app()


# ============================================================
# 直接运行入口：`python -m app.api.fastapi_app`
# host / port 取自 config.ini（或环境变量 / --host --port）。
# ============================================================
if __name__ == "__main__":
    import uvicorn

    _runtime_args, _ = parse_runtime_args()
    _runtime_config = build_runtime_config(_runtime_args)
    uvicorn.run(
        app,
        host=_runtime_config.server_host,
        port=_runtime_config.server_port,
    )
