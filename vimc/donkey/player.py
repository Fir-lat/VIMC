"""Linux Unity worker. stdin/stdout carry the original simulator wire protocol."""

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import select
import socket
import subprocess
import sys
import tarfile
import tempfile
import time

ASSETS = Path(__file__).resolve().parents[2] / "assets/donkey"
ARCHIVES = {
    "simulator": "aface93e9525d6f4ee1ba1ea1f7a857c6a0afbba0858118d8ea0b3ed584d485e",
    "native": "7deef0b21396a67d298018c55c142737b475c2dbe8a5abeb3a1c29cafa43c68d",
}


def check_installation(cache: Path) -> None:
    """Reuse verified file revisions across worker processes under the install lock."""
    if __package__:
        from .environment_contract import verify_simulator, SPEC
    else:
        from environment_contract import verify_simulator, SPEC
    receipt = cache.with_suffix(".verified.json")
    try:
        verified = json.loads(receipt.read_text())
    except (FileNotFoundError, ValueError):
        verified = {}
    current = verify_simulator(cache, SPEC["renderer"], verified)
    if current != verified:
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps(current))
        os.replace(temporary, receipt)


def unpack(name):
    digest = ARCHIVES[name]
    cache = Path.home() / ".cache/vimc" / digest
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache.is_dir():
            if name == "simulator":
                check_installation(cache)
            return cache
        with tempfile.TemporaryDirectory(dir=cache.parent) as stage:
            target = Path(stage) / name
            with (ASSETS / f"{name}.tar.gz").open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Invalid {name} archive")
                stream.seek(0)
                with tarfile.open(fileobj=stream) as archive:
                    members = archive.getmembers()
                    for member in members:
                        path = Path(member.name)
                        if (
                            not (member.isdir() or member.isfile())
                            or path.is_absolute()
                            or ".." in path.parts
                        ):
                            raise ValueError(f"Invalid archive member: {member.name}")
                    archive.extractall(target, members=members)
            target.rename(cache)
            if name == "simulator":
                check_installation(cache)
    return cache


@contextlib.contextmanager
def process(args, **kwargs):
    child = subprocess.Popen(args, stdout=sys.stderr, stderr=sys.stderr, **kwargs)
    try:
        yield child
    finally:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def available_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def renderer_environment(work: Path, native: Path) -> tuple[dict, Path]:
    """Prepare a private X server and Mesa environment for one worker."""
    env = os.environ.copy()
    libs = [native / "graphics/lib", native / "sysroot/usr/lib/x86_64-linux-gnu"]
    if platform.machine() != "x86_64":
        raise RuntimeError(
            "The frozen Donkey player requires a Linux x86-64 host or VM"
        )
    env.update(
        LD_LIBRARY_PATH=":".join(map(str, libs)),
        XDG_CONFIG_HOME=str(work),
        XDG_RUNTIME_DIR=str(work),
        LIBGL_ALWAYS_SOFTWARE="1",
        GALLIUM_DRIVER="llvmpipe",
        LIBGL_DRIVERS_PATH=str(native / "graphics/dri"),
        LP_NUM_THREADS="1",
        LP_NATIVE_VECTOR_WIDTH="128",
    )
    env.pop("LD_PRELOAD", None)
    # The archived X server hardcodes an eight-byte compiler directory. Relocate
    # only that string in a private copy so parallel users need no shared /tmp helper.
    xvfb = work / "Xvfb"
    binary = (native / "tools/Xvfb").read_bytes()
    if binary.count(b"/tmp/x29\0") != 1:
        raise ValueError("Unexpected Xvfb compiler path")
    xvfb.write_bytes(binary.replace(b"/tmp/x29\0", b"./xkbdir\0"))
    xvfb.chmod(0o700)
    keyboard = work / "xkbdir"
    keyboard.mkdir()
    compiler = keyboard / "xkbcomp"
    compiler.write_text('#!/bin/sh\nexec "$VIMC_XKBCOMP" "-I$VIMC_XKBROOT" "$@"\n')
    compiler.chmod(0o700)
    env["VIMC_XKBCOMP"] = str(native / "sysroot/usr/bin/xkbcomp")
    env["VIMC_XKBROOT"] = str(native / "sysroot/usr/share/X11/xkb")
    return env, xvfb


def write_preferences(work: Path) -> int:
    port = available_port()
    prefs = {
        "port": port,
        "portPrivateAPI": available_port(),
        "fps": 30,
        "useSeed": 1,
        "manualDriving": 0,
        "paceCar": 0,
        "extendedTelemetry": 1,
        "generateRandomCones": 0,
        "randomLight": 0,
        "raceCameras": 0,
        "overheadCamera": 0,
        "drawLidar": 0,
    }
    for product in ("unknown/unknown", "DonkeyCar/donkey_sim"):
        p = work / "unity3d" / product / "prefs"
        p.parent.mkdir(parents=True)
        p.write_text(
            '<unity_prefs version_major="1" version_minor="1">\n'
            + "".join(
                f'<pref name="{k}" type="int">{v}</pref>\n' for k, v in prefs.items()
            )
            + '<pref name="timeScale" type="float">1</pref>\n</unity_prefs>\n'
        )
    return port


def serve(work: Path) -> None:
    """Relay one Unity session until either end of the connection closes."""
    sim, native = unpack("simulator"), unpack("native")
    (sim / "donkey_sim_Data/StreamingAssets").mkdir(exist_ok=True)
    env, xvfb = renderer_environment(work, native)
    port = write_preferences(work)
    with contextlib.ExitStack() as stack:
        read_fd, write_fd = os.pipe()
        try:
            stack.enter_context(
                process(
                    [
                        xvfb,
                        "-displayfd",
                        str(write_fd),
                        "-screen",
                        "0",
                        "1280x800x24",
                        "-xkbdir",
                        native / "sysroot/usr/share/X11/xkb",
                        "-nolisten",
                        "tcp",
                        "-ac",
                    ],
                    env=env,
                    cwd=work,
                    pass_fds=(write_fd,),
                )
            )
        finally:
            os.close(write_fd)
        with os.fdopen(read_fd, "rb") as ready:
            if not select.select([ready], [], [], 45)[0]:
                raise TimeoutError("Xvfb did not start")
            env["DISPLAY"] = f":{int(ready.readline())}"
        child = stack.enter_context(
            process(
                [
                    sim / "donkey_sim.x86_64",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--donkey-sync",
                    "-batchmode",
                    "-force-glcore33",
                    "-force-clamped",
                    "-screen-fullscreen",
                    "0",
                    "-screen-width",
                    "640",
                    "-screen-height",
                    "480",
                    "-logFile",
                    "/dev/stderr",
                ],
                env=env,
                cwd=work,
            )
        )
        until = time.monotonic() + 90
        while child.poll() is None:
            try:
                sock = socket.create_connection(("127.0.0.1", port), timeout=1)
                break
            except ConnectionRefusedError:
                if time.monotonic() >= until:
                    raise
                time.sleep(0.1)
        else:
            raise RuntimeError(f"Unity exited with {child.returncode}")
        with sock:
            sock.settimeout(None)
            while True:
                ready, _, _ = select.select([sys.stdin.buffer, sock], [], [])
                for source in ready:
                    data = os.read(source.fileno(), 65536)
                    if not data:
                        return
                    if source is sock:
                        sys.stdout.buffer.write(data)
                        sys.stdout.buffer.flush()
                    else:
                        sock.sendall(data)


if __name__ == "__main__":

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    with tempfile.TemporaryDirectory(prefix="vimc-player-") as work:
        serve(Path(work))
