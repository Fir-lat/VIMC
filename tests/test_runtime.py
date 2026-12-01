import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from vimc.donkey.environment_contract import SPEC, verify_simulator
from vimc.storage import run_lock


class RuntimeTests(TestCase):
    def test_cache_replacement_invalidates_receipt(self):
        contents = b"verified"
        files = {"simulator": hashlib.sha256(contents).hexdigest()}
        with (
            TemporaryDirectory() as directory,
            patch.dict("vimc.donkey.environment_contract.CONTRACT", files=files),
        ):
            root = Path(directory)
            path = root / "simulator"
            path.write_bytes(contents)
            receipt = verify_simulator(root, SPEC["renderer"])
            with patch.object(Path, "open", side_effect=AssertionError("reread")):
                self.assertEqual(
                    verify_simulator(root, SPEC["renderer"], receipt), receipt
                )
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(RuntimeError, "differs"):
                verify_simulator(root, SPEC["renderer"], receipt)

    def test_same_run_contention_and_release(self):
        with TemporaryDirectory() as directory:
            with run_lock(directory):
                with self.assertRaisesRegex(RuntimeError, "owns run"):
                    with run_lock(directory):
                        self.fail("second writer acquired lock")
            with run_lock(directory):
                pass

    def test_unresponsive_player_is_killed_and_stage_removed(self):
        import subprocess
        from unittest.mock import Mock
        from vimc.donkey.sim_process import SimulatorProcess

        with TemporaryDirectory() as directory:
            stage = Path(directory) / "lane"
            stage.mkdir()
            player = SimulatorProcess(None, None, stage, 0)
            player.log_path = stage / "unity.log"
            player.log = player.log_path.open("wb")
            (stage / "frames.tar").write_bytes(b"partial")
            player.client, player.process = Mock(), Mock()
            player.process.wait.side_effect = [
                subprocess.TimeoutExpired("player", 10),
                subprocess.TimeoutExpired("player", 15),
                0,
            ]
            player.close()
            player.client.close.assert_called_once()
            player.process.terminate.assert_called_once()
            player.process.kill.assert_called_once()
            self.assertTrue(player.log.closed)
            self.assertFalse(stage.exists())
