"""FastMCP Server 2: Isolated Docker Python Code Sandbox (no network, CPU/RAM/timeout capped)."""

from __future__ import annotations

import argparse
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

import docker
from fastmcp import FastMCP

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings

mcp = FastMCP("code-sandbox-mcp")


def _select_image(client: docker.DockerClient) -> str:
    for candidate in ("agentic-sandbox:py311", "python:3.11-slim"):
        try:
            client.images.get(candidate)
            return candidate
        except docker.errors.ImageNotFound:
            continue
    raise RuntimeError(
        "Neither 'agentic-sandbox:py311' nor 'python:3.11-slim' image is available in Docker."
    )


@mcp.tool()
def execute_python(code: str, timeout_sec: int = 10) -> dict[str, Any]:
    """Execute Python analysis/plotting code inside an isolated Docker sandbox.

    Security constraints: network disabled, 512 MiB RAM, 1 CPU core, 64 PIDs, timeout capped.
    Any files saved under /workspace (e.g., chart.png) are preserved on D-drive.

    Args:
        code: Python source code to execute.
        timeout_sec: Execution timeout in seconds (1-30).
    """
    timeout_sec = max(1, min(int(timeout_sec), 30))
    settings = load_settings()
    root = Path(settings["project"]["root_dir"])
    run_id = uuid.uuid4().hex[:10]
    work_dir = root / "data" / "sandbox_runs" / run_id
    work_dir.mkdir(parents=True, exist_ok=True)

    script_path = work_dir / "main.py"
    script_path.write_text(code, encoding="utf-8")

    client = docker.from_env()
    image = _select_image(client)
    container = None
    timed_out = False

    try:
        container = client.containers.run(
            image=image,
            command=["python", "/workspace/main.py"],
            working_dir="/workspace",
            volumes={str(work_dir): {"bind": "/workspace", "mode": "rw"}},
            network_disabled=True,
            mem_limit="512m",
            memswap_limit="512m",
            nano_cpus=1_000_000_000,
            pids_limit=64,
            environment={"MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"},
            detach=True,
        )
        try:
            result = container.wait(timeout=timeout_sec)
            exit_code = int(result.get("StatusCode", -1))
        except Exception:
            timed_out = True
            exit_code = -1
            try:
                container.kill()
            except Exception:
                pass

        stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
        stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")
    finally:
        if container is not None:
            try:
                container.remove(force=True)
            except Exception:
                pass

    artifacts = [
        str(p)
        for p in sorted(work_dir.iterdir())
        if p.is_file() and p.name != "main.py"
    ]
    if not artifacts:
        # Clean empty workdir when no output files were produced
        shutil.rmtree(work_dir, ignore_errors=True)

    return {
        "image": image,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "stdout": stdout[:4000],
        "stderr": stderr[:2000],
        "artifacts": artifacts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run code-sandbox-mcp FastMCP server.")
    parser.add_argument(
        "--transport",
        default="streamable-http",
        choices=["stdio", "streamable-http", "sse"],
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8102)
    args = parser.parse_args()

    if args.transport != "stdio":
        mcp.run(transport=args.transport, host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
