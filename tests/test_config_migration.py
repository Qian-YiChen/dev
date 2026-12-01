import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import Mock, patch

from ok.util.config import Config

from src.core.config_migration import apply_value_migrations, migrate_config_file_keys, migrate_minigame_config
from src.tasks.trigger.auto_pickup_task import AutoPickupTask


class TestConfigMigration(unittest.TestCase):

    def test_minigame_migrates_switches_and_timing_values(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Config, "config_folder", folder):
            root = Path(folder)
            jenga = root / "AutoJengaTask.json"
            jenga.write_text('{"_enabled": false, "_input_lead_ms": 70, "_fall_time_ms": 470, "_drift_time_ms": 300}', encoding="utf8")
            (root / "AutoJengaTriggerTask.json").write_text('{"_enabled": true, "_input_lead_ms": 12}', encoding="utf8")
            rhythm = root / "AutoRhythmTask.json"
            rhythm.write_text(json.dumps({"输入延迟 (ms)": 80}), encoding="utf8")
            trigger = root / "AutoRhythmTriggerTask.json"
            trigger.write_text(json.dumps({"_enabled": True, "输入延迟 (ms)": 35}), encoding="utf8")
            treasure = {
                "_校准稳定帧数": 7, "_校准位置容差": 4, "_校准超时(秒)": 5.0, "_消失确认时长(秒)": 0.4,
                "_消失确认超时(秒)": 5.0, "_条带存在阈值": 0.18, "_完成确认时长(秒)": 2.0,
                "_点击重试上限": 5, "_钥匙丢失超时(秒)": 4.0, "_单次运行时长上限(秒)": 30.0,
                "_检测间隔(秒)": 0.12, "画调试框": False,
            }
            (root / "TreasureUnlockTask.json").write_text(json.dumps({"画调试框": True}), encoding="utf8")
            (root / "TreasureUnlockTriggerTask.json").write_text(json.dumps(treasure | {"_enabled": True}), encoding="utf8")
            originals = {path: path.read_bytes() for path in root.iterdir()}
            migrate_minigame_config()
            target = root / "AutoMinigameTask.json"
            expected = treasure | {"_enabled": True, "祖赞卡之梯": False, "音游": True, "宝箱开锁": True,
                                   "_input_lead_ms": 70, "_fall_time_ms": 470,
                                   "_drift_time_ms": 300, "输入延迟 (ms)": 35}
            self.assertEqual(json.loads(target.read_text(encoding="utf8")), expected)
            self.assertTrue(all(path.read_bytes() == old for path, old in originals.items()))
            changed = expected | {"_enabled": False, "祖赞卡之梯": True, "音游": False, "输入延迟 (ms)": 0}
            target.write_text(json.dumps(changed), encoding="utf8")
            migrate_minigame_config()
            self.assertEqual(json.loads(target.read_text(encoding="utf8")), changed)

    def test_minigame_clean_install_and_partial_legacy_configs(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Config, "config_folder", folder):
            root = Path(folder)
            target = root / "AutoMinigameTask.json"
            migrate_minigame_config()
            self.assertFalse(target.exists())
            (root / "AutoJengaTriggerTask.json").write_text('{"_enabled": true}', encoding="utf8")
            migrate_minigame_config()
            self.assertEqual(json.loads(target.read_text(encoding="utf8")),
                             {"_enabled": True, "祖赞卡之梯": True, "音游": False, "宝箱开锁": False})
            target.write_text(json.dumps({"_enabled": False, "音游": True}), encoding="utf8")
            migrate_minigame_config()
            self.assertEqual(json.loads(target.read_text(encoding="utf8")),
                             {"_enabled": False, "祖赞卡之梯": True, "音游": True, "宝箱开锁": False})

    def test_collection_migrates_old_switches_only_once(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(Config, "config_folder", folder):
            root = Path(folder)
            pickup = root / "AutoPickupTask.json"
            pickup.write_text('{"_enabled":false}', encoding="utf8")
            (root / "AutoMiningTask.json").write_text('{"_enabled":true}', encoding="utf8")
            (root / "AutoLoggingTask.json").write_text('{"_enabled":true}', encoding="utf8")
            task = AutoPickupTask(Mock(), Mock())
            task.load_config()
            self.assertEqual(dict(task.config), task.default_config | {"_enabled": True})
            for key, value in {"_enabled": False, "拾取": False, "挖矿": True, "砍树": True, "拾取黑名单": "低木"}.items():
                task.config[key] = value
            restarted = AutoPickupTask(Mock(), Mock())
            restarted.load_config()
            self.assertEqual(dict(restarted.config), dict(task.config))
            restarted.config.reset_to_default()
            restarted.load_config()
            self.assertEqual(dict(restarted.config), task.default_config)

    def test_migrate_config_file_keys_copies_value(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            for config_dir in ("configs", "custom-configs"):
                with self.subTest(config_dir=config_dir), patch.object(Config, "config_folder", config_dir):
                    config_file = Path(Config("TestTask", {"旧键": "旧值"}).config_file)
                    migrate_config_file_keys("TestTask", {"旧键": "新键"})
                    data = json.loads(config_file.read_text(encoding="utf-8"))
                    self.assertEqual(data, {"旧键": "旧值", "新键": "旧值"})
            self.assertFalse(Path("user_data").exists())

    def test_apply_value_migrations_no_marker(self):
        from src.core.config_migration import _NO_MIGRATION

        def transform(config, new_key):
            return _NO_MIGRATION

        config = {"已存在": True}
        modified_config, modified = apply_value_migrations(config, {"新键": transform})
        self.assertFalse(modified)
        self.assertNotIn("新键", modified_config)


if __name__ == "__main__":
    unittest.main()
