"""One client per simulator; every request waits for a matching bounded reply."""

import base64
import json
import select
import socket
import time
from io import BytesIO
from PIL import Image
from .environment_contract import SPEC


class InfrastructureError(RuntimeError):
    pass


class SyncClient:
    def __init__(self, port, timeout=90.0, transport=None):
        self.timeout = timeout
        self.sock = transport or socket.create_connection(
            ("127.0.0.1", port), timeout=timeout
        )
        self.sock.settimeout(None)
        self.buffer = b""
        self.session = None
        self.request_id = 0
        self.episode_id = -1
        self.physics_tick = None
        self.phase = "loading"
        try:
            self._load_scene()
            self.hello = self._exchange(
                "sync_hello", "sync_ready", include_session=False
            )
        except Exception:
            self.sock.close()
            raise
        if self.hello.get("protocol") != SPEC["protocol"]:
            raise InfrastructureError("Unsupported synchronous protocol")
        if self.hello.get("environment_id") != SPEC["id"]:
            raise InfrastructureError("Environment identity mismatch")
        self.session = self.hello["session_id"]
        self.phase = "needs_reset"

    def close(self):
        self.sock.close()

    def _send(self, message):
        self.sock.settimeout(self.timeout)
        try:
            self.sock.sendall(json.dumps(message, separators=(",", ":")).encode())
        finally:
            self.sock.settimeout(None)

    def _receive(self, deadline):
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise InfrastructureError("Timed out waiting for complete response")
            if not select.select([self.sock], [], [], remaining)[0]:
                raise InfrastructureError("Response timeout")
            block = self.sock.recv(2**20)
            if not block:
                raise InfrastructureError("Simulator disconnected")
            self.buffer += block
            if len(self.buffer) > 16 * 1024 * 1024:
                raise InfrastructureError("Oversized response")
        line, self.buffer = self.buffer.split(b"\n", 1)
        message = json.loads(line)
        return message

    def _load_scene(self):
        deadline = time.monotonic() + self.timeout
        while True:
            message = self._receive(deadline)
            kind = message.get("msg_type")
            if kind == "scene_selection_ready":
                self._send(dict(msg_type="get_scene_names"))
            elif kind == "scene_names":
                if "warren" not in message["scene_names"]:
                    raise InfrastructureError("Warren scene absent")
                self._send(dict(msg_type="load_scene", scene_name="warren"))
            elif kind == "car_loaded":
                return

    def _exchange(self, kind, expected, include_session=True, **fields):
        self.request_id += 1
        req = dict(
            msg_type=kind,
            request_id=self.request_id,
            episode_id=self.episode_id,
            **fields,
        )
        if include_session:
            req["session_id"] = self.session
        try:
            return self._request(req, expected, include_session)
        except OSError as error:
            raise InfrastructureError("Donkey connection failed") from error

    def _request(self, req, expected, include_session):
        self._send(req)
        deadline = time.monotonic() + self.timeout
        while True:
            response = self._receive(deadline)
            if not response:
                continue
            if response.get("msg_type") == "collision_with_starting_line":
                # Stock event is unnumbered; only the synchronous reply is authoritative.
                continue
            if response.get("request_id") != self.request_id:
                raise InfrastructureError("Old, duplicate or unrelated response")
            if include_session and response.get("session_id") != self.session:
                raise InfrastructureError("Response from another simulator process")
            if response.get("msg_type") == "sync_error":
                raise InfrastructureError(response["error"])
            if response.get("msg_type") != expected:
                raise InfrastructureError("Unexpected response type")
            if response.get("episode_id") != self.episode_id:
                raise InfrastructureError("Cross-episode response")
            if response.get("environment_id") != SPEC["id"]:
                raise InfrastructureError("Environment changed during episode")
            return response

    @staticmethod
    def _frame(response):
        raw = base64.b64decode(response["image"], validate=True)
        with Image.open(BytesIO(raw)) as im:
            if im.size != (1280, 720):
                raise InfrastructureError("Camera resolution changed")
        return raw

    def reset(self, episode_id, seed, lateral_offset, yaw_degrees):
        self.episode_id = int(episode_id)
        response = self._exchange(
            "sync_reset",
            "reset_complete",
            seed=int(seed),
            lateral_offset=float(lateral_offset),
            yaw_degrees=float(yaw_degrees),
        )
        if response["executed_substeps"] != 0 or response["simulated_seconds"] != 0:
            raise InfrastructureError("Initialization was counted as a decision")
        self.physics_tick = response["physics_tick"]
        if (
            response["observation_physics_tick"] != self.physics_tick
            or not response["paused"]
        ):
            raise InfrastructureError(
                "Reset observation lacks an exact paused boundary"
            )
        if any(
            abs(x) > 1e-8
            for x in response["velocity_native"] + response["angular_velocity"]
        ):
            raise InfrastructureError("Reset did not clear rigidbody velocity")
        self.decision_step = 0
        self.phase = "ready"
        return self._frame(response), response

    def step(self, action):
        if self.phase != "ready":
            raise InfrastructureError("Episode is not ready")
        before = self.physics_tick
        response = self._exchange(
            "sync_step",
            "step_complete",
            action=int(action),
            expected_physics_tick=before,
        )
        if (
            response.get("action") != int(action)
            or response.get("decision_step") != self.decision_step + 1
        ):
            raise InfrastructureError("Action/decision acknowledgement mismatch")
        n = response["executed_substeps"]
        terminal = bool(response["terminated"])
        if not isinstance(n, int) or not 1 <= n <= 5 or (not terminal and n != 5):
            raise InfrastructureError("Wrong substep count")
        if (
            response["physics_tick"] != before + n
            or response["observation_physics_tick"] != before + n
        ):
            raise InfrastructureError("Noncontiguous action or stale frame")
        if (
            abs(response["simulated_seconds"] - 0.02 * n) > 1e-7
            or not response["paused"]
        ):
            raise InfrastructureError("Simulator timing contract violated")
        if len(response["substeps"]) != n or [
            x["physics_tick"] for x in response["substeps"]
        ] != list(range(before + 1, before + n + 1)):
            raise InfrastructureError("Missing substep audit data")
        self.physics_tick = before + n
        self.decision_step += 1
        if terminal or response["truncated"]:
            self.phase = "ended"
        return self._frame(response), response

    def state(self):
        return self._exchange("sync_state", "state_snapshot")

    def track(self):
        return self._exchange("sync_track", "track_geometry")["track"]
