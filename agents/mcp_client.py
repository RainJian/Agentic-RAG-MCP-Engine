"""FastMCP client wrapper supporting both HTTP MCP endpoints and in-process fallback."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from fastmcp import Client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings


def _unwrap_tool_result(result: Any) -> dict[str, Any]:
    """Extract dict payload from FastMCP CallToolResult across FastMCP versions."""
    if isinstance(result, dict):
        return result
    data = getattr(result, "data", None)
    if isinstance(data, dict):
        return data
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(result, "content", None)
    if isinstance(content, list) and content:
        first = content[0]
        txt = getattr(first, "text", None)
        if isinstance(txt, str):
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    return parsed
                return {"result": parsed}
            except json.JSONDecodeError:
                return {"text": txt}
    return {"raw": str(result)}


class MultiServerMCPClient:
    """Unified async client for rag-retriever-mcp, code-sandbox-mcp, and sql-analytics-mcp."""

    def __init__(self, prefer_http: bool = True) -> None:
        settings = load_settings()
        ports = settings["mcp"]
        self.prefer_http = prefer_http
        self.urls = {
            "rag": f"http://127.0.0.1:{int(ports['rag_port'])}/mcp",
            "sandbox": f"http://127.0.0.1:{int(ports['sandbox_port'])}/mcp",
            "sql": f"http://127.0.0.1:{int(ports['sql_port'])}/mcp",
        }
        self._inproc_servers: dict[str, Any] = {}

    def _get_inproc_server(self, server_key: str) -> Any:
        if server_key not in self._inproc_servers:
            if server_key == "rag":
                from mcp_servers.rag_mcp import mcp as rag_server

                self._inproc_servers["rag"] = rag_server
            elif server_key == "sandbox":
                from mcp_servers.sandbox_mcp import mcp as sandbox_server

                self._inproc_servers["sandbox"] = sandbox_server
            elif server_key == "sql":
                from mcp_servers.sql_mcp import mcp as sql_server

                self._inproc_servers["sql"] = sql_server
            else:
                raise ValueError(f"Unknown MCP server key: {server_key}")
        return self._inproc_servers[server_key]

    async def call_tool(
        self, server_key: str, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Invoke an MCP tool and return (parsed_payload, execution_log)."""
        args = arguments or {}
        t0 = time.perf_counter()
        transport_used = "inproc"

        if self.prefer_http:
            url = self.urls[server_key]
            try:
                async with Client(url, timeout=30.0) as client:
                    res = await client.call_tool(tool_name, args)
                    transport_used = url
                    payload = _unwrap_tool_result(res)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return payload, {
                        "server": server_key,
                        "tool": tool_name,
                        "args": args,
                        "transport": transport_used,
                        "latency_ms": elapsed_ms,
                        "ok": True,
                    }
            except Exception:
                # Fallback to in-process FastMCP server when standalone HTTP daemon isn't running
                pass

        server = self._get_inproc_server(server_key)
        async with Client(server) as client:
            res = await client.call_tool(tool_name, args)
            payload = _unwrap_tool_result(res)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return payload, {
                "server": server_key,
                "tool": tool_name,
                "args": args,
                "transport": "inproc-fastmcp",
                "latency_ms": elapsed_ms,
                "ok": True,
            }
