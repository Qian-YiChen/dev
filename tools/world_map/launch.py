"""One-click capture launcher using the game's Windows integrity level."""

import codecs
import os
import subprocess
import sys
import uuid

import cv2
import pywintypes
import win32con
import win32event
import win32process
from win32com.shell import shell, shellcon

from .__main__ import ROOT, parser, run

LOGS = ROOT / "cache" / "world_map"


def _map_args(args):
    return list(args) if args[:1] == ["repair"] else ["capture", *args]


def _needs_elevation():
    from src.config import config
    from src.core.game_window import find_game_hwnd

    from .capture import _integrity_level

    hwnd = find_game_hwnd(config["windows"], timeout=0)
    if not hwnd:
        return False
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        return _integrity_level(pid) > _integrity_level(os.getpid())
    except pywintypes.error:
        # Leave unknown tokens at the caller's integrity. The capture code will
        # report an actual input error if Windows refuses foreground interaction.
        return False


def _capture_child(session, args):
    # A session selects one file in the fixed cache directory, never an arbitrary path.
    if uuid.UUID(hex=session).hex != session:
        raise ValueError("地图采集日志编号无效")
    path = LOGS / f"capture-{session}.log"
    with path.open("ab", buffering=0) as output:
        try:
            completed = subprocess.run(
                [sys.executable, "-X", "utf8", "-u", "-m", "tools.world_map", *_map_args(args)],
                cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW, check=False,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            return completed.returncode
        except OSError as exc:
            output.write(f"地图工具：{exc}\n".encode())
            return 1


def _relay_output(process, path):
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    with path.open("rb") as log:
        while True:
            status = win32event.WaitForSingleObject(process, 200)
            done = status == win32event.WAIT_OBJECT_0
            print(decoder.decode(log.read(), final=done), end="", flush=True)
            if done:
                return win32process.GetExitCodeProcess(process)
            if status != win32event.WAIT_TIMEOUT:
                raise OSError(f"无法等待地图采集子进程，Windows 状态码 {status}")


def _run_elevated(args):
    session = uuid.uuid4().hex
    LOGS.mkdir(parents=True, exist_ok=True)
    path = LOGS / f"capture-{session}.log"
    path.touch(exist_ok=False)
    arguments = subprocess.list2cmdline(["-u", "-m", "tools.world_map.launch", "--capture-child", session, *args])
    print("游戏使用了更高的 Windows 权限。本次地图采集将向 Windows 请求管理员确认。", flush=True)
    print(f"本次采集日志 {path}", flush=True)
    try:
        result = shell.ShellExecuteEx(fMask=shellcon.SEE_MASK_NOCLOSEPROCESS, lpVerb="runas",
                                     lpFile=sys.executable, lpParameters=arguments,
                                     lpDirectory=str(ROOT), nShow=win32con.SW_HIDE)
    except pywintypes.error as exc:
        if exc.winerror == 1223:  # ERROR_CANCELLED
            print("已取消管理员确认，地图采集未启动。", file=sys.stderr)
            path.write_text("已取消管理员确认，地图采集未启动。\n", encoding="utf-8")
            return 1
        raise
    process = result["hProcess"]
    try:
        code = _relay_output(process, path)
        summary = f"采集进程退出码 {code}，本次日志 {path}"
        print(summary, file=sys.stderr if code else sys.stdout)
        with path.open("a", encoding="utf-8") as log:
            log.write(f"\n{summary}\n")
        return code
    finally:
        process.Close()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    os.chdir(ROOT)
    if len(argv) >= 2 and argv[0] == "--capture-child":
        parser().parse_args(_map_args(argv[2:]))
        return _capture_child(argv[1], argv[2:])
    prefer_mcp = argv[:1] == ["--prefer-mcp"]
    if prefer_mcp:
        argv = argv[1:]
    command = _map_args(argv)
    args = parser().parse_args(command)
    try:
        if prefer_mcp:
            import asyncio

            from .ok_mcp import connection, submit
            server = connection()
            if server is not None:
                return asyncio.run(submit(server, command, refresh=True))
        if _needs_elevation():
            return _run_elevated(argv)
        return run(args)
    except (RuntimeError, ValueError, OSError, pywintypes.error, cv2.error) as exc:
        print(f"地图工具：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
