"""Run the saved map tool through the local ok-ap instance chosen for this checkout."""

import asyncio
import json
import sys
from pathlib import Path

from .__main__ import ROOT, parser


def connection():
    from ok.core.mcp_server import discover_mcp_servers

    return next((s for s in discover_mcp_servers([str(ROOT)])
                 if Path(s["project_directory"]).resolve() == ROOT), None)


def _relay_progress(path, offset):
    # The framework combines tool output and its own diagnostics. Relay the
    # capture messages to the launcher and leave full tracebacks in run.log.
    prefixes = ("本次输出", "从游戏筛选", "在格", "从红线端点", "寻找红线", "追踪红线", "补拍", "已采集", "已确认", "已完成",
                "起始红线", "矩形", "正在", "续扫", "局部补拍", "当前帧已通过", "游戏采集阶段", "标注状态", "地图已保存")
    try:
        with path.open("rb") as log:
            log.seek(offset)
            for raw in log:
                if not raw.endswith(b"\n"):
                    break
                offset += len(raw)
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith(prefixes):
                    print(line, flush=True)
    except OSError:
        pass
    return offset


async def submit(server, argv, *, refresh=False):
    import httpx2
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    parser().parse_args(argv)
    headers = {"Authorization": f"Bearer {server['token']}"}
    async with (
        httpx2.AsyncClient(headers=headers, trust_env=False, timeout=30) as http,
        streamable_http_client(server["url"], http_client=http) as streams,
        ClientSession(*streams) as session,
    ):
        await session.initialize()

        async def call(name, args):
            result = await session.call_tool(name, args)
            content = result.content[0].text
            if result.is_error:
                raise RuntimeError(content)
            return json.loads(content)

        source = ("import runpy\n"
                  "entry = runpy.run_module('tools.world_map.__main__', run_name='world_map_entry')\n"
                  f"entry['run'](entry['parser']().parse_args({argv!r}))")
        if refresh:
            modules = ("mask", "zoom", "capture", "stitch", "markers", "legend", "teleport", "probe",
                       "node_filter", "landmark_filter", "pan", "scan", "boundary", "red_registration",
                       "terrain_scan", "boundary_scan", "resume", "recovery", "rectangle_scan",
                       "repair_files", "repair_scan")
            source = ("import sys, importlib\n"
                      f"for name in {modules!r}:\n"
                      "    module = sys.modules.get('tools.world_map.' + name)\n"
                      "    if module is not None: importlib.reload(module)\n" + source)
        job = await call("run_code", {"source": source})
        run_id = job["run_id"]
        print(f"ok-ap MCP {run_id}", flush=True)
        offset = 0
        while True:
            job = await call("get_run_status", {"run_id": run_id})
            if job.get("log_path"):
                offset = _relay_progress(Path(job["log_path"]), offset)
            if job["state"] in {"succeeded", "failed", "cancelled"}:
                print(json.dumps({k: job.get(k) for k in ("state", "error", "result", "log_path")},
                                 ensure_ascii=False), flush=True)
                return 0 if job["state"] == "succeeded" else 1
            await asyncio.sleep(1)


def main():
    server = connection()
    if not server:
        raise SystemExit("当前仓库没有已开启的 ok-ap MCP。")
    argv = sys.argv[1:]
    refresh = argv[:1] == ["--fresh"]
    return asyncio.run(submit(server, argv[1:] if refresh else argv, refresh=refresh))


if __name__ == "__main__":
    raise SystemExit(main())
