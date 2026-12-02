"""Running the being's own code: isolated process, resource limits, audit-hook guard."""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from ego.config import Config

GUARD = Path(__file__).with_name("_guard.py")

_unshare_ok: bool | None = None


def network_isolation_available() -> bool:
    global _unshare_ok
    if _unshare_ok is None:
        _unshare_ok = False
        if sys.platform.startswith("linux") and shutil.which("unshare"):
            try:
                r = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=5)
                _unshare_ok = r.returncode == 0
            except Exception:
                _unshare_ok = False
    return _unshare_ok


@dataclass
class RunResult:
    ok: bool
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration: float

    def render(self, limit: int) -> str:
        parts = []
        if self.timed_out:
            parts.append("[timed out — the process was stopped]")
        if self.stdout.strip():
            parts.append("stdout:\n" + _clip(self.stdout, limit))
        if self.stderr.strip():
            parts.append("stderr:\n" + _clip(self.stderr, limit // 2))
        if not parts:
            parts.append("(no output)")
        parts.append(f"exit code {self.returncode}, {self.duration:.1f}s")
        return "\n".join(parts)


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit * 2 // 3]
    tail = text[-limit // 3 :]
    return f"{head}\n… [{len(text) - limit} characters omitted] …\n{tail}"


class Sandbox:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.root = cfg.sandbox_dir
        self.runs = self.root / ".runs"

    def _limits(self):  # pragma: no cover - runs in the child
        try:
            import resource

            t = int(self.cfg.sandbox.timeout_seconds) + 2
            resource.setrlimit(resource.RLIMIT_CPU, (t, t))
            mem = self.cfg.sandbox.memory_mb * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            except (ValueError, OSError):
                pass
            resource.setrlimit(resource.RLIMIT_FSIZE, (50 * 1024 * 1024, 50 * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
            except (ValueError, OSError):
                pass
        except Exception:
            pass

    async def run_code(self, code: str, label: str = "run") -> RunResult:
        self.runs.mkdir(parents=True, exist_ok=True)
        script = self.runs / f"{label}_{int(time.time() * 1000)}.py"
        script.write_text(code, encoding="utf-8")
        try:
            return await self.run_file(script)
        finally:
            self._prune()

    async def run_file(self, script: Path) -> RunResult:
        cmd = [sys.executable, "-I", "-X", "utf8", str(GUARD), str(self.root), str(script)]
        if self.cfg.sandbox.isolate_network and network_isolation_available():
            cmd = ["unshare", "-rn", "--"] + cmd
        tmp = self.root / ".tmp"
        tmp.mkdir(exist_ok=True)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self.root),
            "TMPDIR": str(tmp),
            "LANG": "C.UTF-8",
            "PYTHONIOENCODING": "utf-8",
            "MPLBACKEND": "Agg",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
        posix = os.name == "posix"
        started = time.time()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(self.root),
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            preexec_fn=self._limits if posix else None,
            start_new_session=posix,
        )
        timed_out = False
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=self.cfg.sandbox.timeout_seconds)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                if posix:
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            out, err = await proc.communicate()
        limit = self.cfg.sandbox.max_output_chars * 4
        return RunResult(
            ok=(proc.returncode == 0 and not timed_out),
            returncode=proc.returncode,
            stdout=out[:limit].decode("utf-8", "replace"),
            stderr=err[:limit].decode("utf-8", "replace"),
            timed_out=timed_out,
            duration=time.time() - started,
        )

    def _prune(self, keep: int = 30) -> None:
        try:
            files = sorted(self.runs.glob("*"), key=lambda p: p.stat().st_mtime)
            for p in files[:-keep]:
                p.unlink(missing_ok=True)
        except OSError:
            pass
