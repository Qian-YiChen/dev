import io
import subprocess
import sys
import unittest
import uuid
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pywintypes

from tools.world_map import launch


class MapLauncherTests(unittest.TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.enterContext(patch.object(launch, "LOGS", Path(cache.name)))

    @patch("tools.world_map.capture._integrity_level")
    @patch("tools.world_map.launch.win32process.GetWindowThreadProcessId", return_value=(17, 18))
    @patch("src.core.game_window.find_game_hwnd", return_value=19)
    def test_only_a_higher_game_integrity_requests_elevation(self, hwnd, pid, level):
        for game, caller in [(8192, 8192), (8192, 12288), (12288, 8192)]:
            with self.subTest(game=game, caller=caller):
                level.side_effect = [game, caller]
                self.assertEqual(launch._needs_elevation(), game > caller)
        level.side_effect = pywintypes.error(5, "OpenProcessToken", "Access denied")
        self.assertFalse(launch._needs_elevation())
        hwnd.return_value = 0
        level.reset_mock()
        self.assertFalse(launch._needs_elevation())
        level.assert_not_called()

    @patch.object(launch, "run", return_value=0)
    @patch.object(launch, "_run_elevated")
    @patch.object(launch, "_needs_elevation", return_value=False)
    def test_same_level_runs_in_this_process(self, level, elevated, run):
        for args, mode in (([], "boundary"), (["--boundary"], "boundary"), (["--rectangle"], "rectangle")):
            with self.subTest(mode=mode, args=args):
                self.assertEqual(launch.main(args), 0)
                self.assertEqual(run.call_args.args[0].mode, mode)
        elevated.assert_not_called()

    @patch.object(launch, "_needs_elevation")
    def test_capture_parser_rejects_other_commands_before_uac(self, level):
        for args in (["-c", "print(1)"], ["--boundary", "--rectangle"], ["--coverage"],
                     ["--sweep"], ["--terrain"], ["--grid", "2", "1"], ["--keep-zoom"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch.main(args)
        level.assert_not_called()

    @patch.object(launch, "run", return_value=0)
    @patch.object(launch, "_needs_elevation", return_value=False)
    def test_repair_passes_edited_png_through_the_launcher(self, level, run):
        self.assertEqual(launch.main(["repair", "original", "--edited", "erased.png"]), 0)
        args = run.call_args.args[0]
        self.assertEqual((args.command, args.source, args.edited), ("repair", Path("original"), Path("erased.png")))

    @patch.object(launch.win32process, "GetExitCodeProcess", return_value=3)
    @patch.object(launch.win32event, "WaitForSingleObject", return_value=launch.win32event.WAIT_OBJECT_0)
    @patch.object(launch.shell, "ShellExecuteEx")
    def test_uac_runs_fixed_module_and_propagates_exit(self, execute, wait, code):
        process = Mock()
        execute.return_value = {"hProcess": process}
        args = ["--out", "D:\\map files\\世界地图"]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(launch._run_elevated(args), 3)
        call = execute.call_args.kwargs
        self.assertEqual(call["lpVerb"], "runas")
        self.assertEqual(call["lpFile"], sys.executable)
        self.assertEqual(call["lpDirectory"], str(launch.ROOT))
        self.assertEqual(call["nShow"], launch.win32con.SW_HIDE)
        [log] = launch.LOGS.glob("capture-*.log")
        session = log.stem.removeprefix("capture-")
        self.assertIn("退出码 3", log.read_text(encoding="utf-8"))
        self.assertEqual(call["lpParameters"], subprocess.list2cmdline(
            ["-u", "-m", "tools.world_map.launch", "--capture-child", session, *args]))
        wait.assert_called_once_with(process, 200)
        process.Close.assert_called_once()

    @patch.object(launch.shell, "ShellExecuteEx", side_effect=pywintypes.error(1223, "runas", "Cancelled"))
    def test_cancelled_uac_does_not_retry(self, execute):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(launch._run_elevated([]), 1)
        execute.assert_called_once()

    @patch.object(launch.subprocess, "run")
    def test_worker_uses_actual_capture_entry_and_preserves_both_streams(self, run):
        def capture(argv, **kwargs):
            self.assertEqual(argv[:7], [sys.executable, "-X", "utf8", "-u", "-m", "tools.world_map", "capture"])
            self.assertEqual(argv[7:], ["--rectangle"])
            self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
            self.assertEqual(kwargs["cwd"], launch.ROOT)
            self.assertEqual(kwargs["creationflags"], subprocess.CREATE_NO_WINDOW)
            kwargs["stdout"].write("采集出现异常\n".encode())
            return subprocess.CompletedProcess(argv, 1)

        run.side_effect = capture
        session = uuid.uuid4().hex
        code = launch.main(["--capture-child", session, "--rectangle"])
        self.assertEqual(code, 1)
        self.assertIn("采集出现异常", (launch.LOGS / f"capture-{session}.log").read_text(encoding="utf-8"))

    def test_log_path_cannot_escape_cache(self):
        with self.assertRaises(ValueError):
            launch._capture_child("../capture", [])

    def test_live_output_relay_handles_split_utf8(self):
        path = launch.LOGS / "sample.log"
        encoded = "传送点\n".encode()
        path.write_bytes(encoded[:2])

        def wait(process, timeout):
            if wait.call_count == 0:
                wait.call_count = 1
                return launch.win32event.WAIT_TIMEOUT
            with path.open("ab") as log:
                log.write(encoded[2:])
            return launch.win32event.WAIT_OBJECT_0

        wait.call_count = 0
        output = io.StringIO()
        with (patch.object(launch.win32event, "WaitForSingleObject", side_effect=wait),
              patch.object(launch.win32process, "GetExitCodeProcess", return_value=0),
              redirect_stdout(output)):
            self.assertEqual(launch._relay_output(Mock(), path), 0)
        self.assertEqual(output.getvalue(), "传送点\n")
