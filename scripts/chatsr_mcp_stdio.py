"""ChatSR MCP stdio 桥接脚本。

供仅支持 stdio 的外部 MCP 客户端（如 Claude Code / Cursor / Codex）使用：
从 stdin 读取换行分隔的 JSON-RPC 请求，转发到运行中的 ChatSR `/mcp` HTTP 端点，
并将响应写回 stdout。
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


def main() -> int:
    endpoint = os.getenv("CHATSR_MCP_URL", "http://127.0.0.1:8000/mcp").strip()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = urllib.request.Request(
            endpoint,
            data=line.encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                if resp.status == 204:
                    continue
                body = resp.read().decode("utf-8").strip()
                if body:
                    sys.stdout.write(body + "\n")
                    sys.stdout.flush()
        except urllib.error.URLError as exc:
            try:
                parsed = json.loads(line)
                req_id = parsed.get("id")
            except Exception:
                req_id = None
            err = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": f"ChatSR MCP HTTP endpoint unreachable: {exc}"},
            }
            sys.stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
