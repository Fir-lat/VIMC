"""Connect a training lane to a local, isolated Linux renderer."""

import os
from pathlib import Path
import platform
import socket
import subprocess
import sys

from .sync_client import InfrastructureError, SyncClient


class SimulatorProcess:
    def __init__(
        self, simulator, native, directory, lane, test_mode=False, renderer="llvmpipe"
    ):
        self.directory = Path(directory)
        self.process = self.client = self.log = None

    def start(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        self.log_path = self.directory / "unity.log"
        self.log = self.log_path.open("wb")
        script = Path(__file__).with_name("player.py")
        if platform.system() == "Darwin":
            command = [
                "limactl",
                "shell",
                "--tty=false",
                "--workdir=/tmp",
                os.environ.get("VIMC_LIMA_INSTANCE", "vimc-warren"),
                "python3",
                str(script),
            ]
        else:
            command = [sys.executable, str(script)]
        host, guest = socket.socketpair()
        try:
            with guest:
                self.process = subprocess.Popen(
                    command, stdin=guest, stdout=guest, stderr=self.log
                )
            self.client = SyncClient(None, timeout=120.0, transport=host)
            return self.client
        except BaseException as error:
            host.close()
            self.log.flush()
            with self.log_path.open("rb") as log:
                log.seek(max(0, log.seek(0, 2) - 4096))
                detail = log.read().decode(errors="replace")
            self.close()
            if isinstance(error, (OSError, InfrastructureError)):
                raise InfrastructureError(
                    f"Could not start the Donkey player: {detail}"
                ) from error
            raise

    def _stop_process(self):
        if self.process:
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()

    def close(self):
        try:
            try:
                if self.client:
                    self.client.close()
            finally:
                self._stop_process()
        finally:
            if self.log:
                self.log.close()
                self.log_path.unlink(missing_ok=True)
                (self.directory / "frames.tar").unlink(missing_ok=True)
                if self.directory.exists():
                    self.directory.rmdir()
