"""MCP Streamable HTTP 路由：挂载在 /mcp 供外部 Agent 调用。"""

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool

from app.api.app_context import get_app_context
from app.mcp.server import ChatSRMcpServer

router = APIRouter(tags=["mcp"])


@router.get("/mcp/info")
def mcp_info(request: Request):
    base = str(request.base_url).rstrip("/")
    return {
        "name": "chatsr-mcp",
        "transport": "streamable-http",
        "endpoint": f"{base}/mcp",
        "stdio_bridge": "python scripts/chatsr_mcp_stdio.py",
        "tools": [
            "list_papers",
            "search_papers",
            "get_paper_outline",
            "read_paper_section",
            "read_paper_table",
            "deep_read_paper",
            "compare_papers",
            "export_bibtex",
            "list_personal_docs",
            "search_personal_kb",
        ],
    }


@router.post("/mcp")
async def mcp_endpoint(request: Request):
    context = get_app_context(request)
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001
        # 坏 JSON 按 JSON-RPC 解析错误返回，避免抛 500 让客户端拿不到错误码。
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32700, "message": "Parse error"},
        }
    server = ChatSRMcpServer(context)
    # 工具里跑的是精读、对比、向量检索等秒级到分钟级的阻塞调用，
    # 必须丢进线程池；在协程里同步执行会冻结事件循环，
    # 连带把同进程所有 SSE 问答流和健康检查一起卡住。
    reply = await run_in_threadpool(server.handle_payload, payload)
    if reply is None:
        return Response(status_code=204)
    return reply