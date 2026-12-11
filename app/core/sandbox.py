"""Run a short Python snippet for the assistant's run_python tool.

Local and limited, not a security boundary against hostile code:
  * a fresh temp directory as the working dir, removed afterwards;
  * a hard wall-clock timeout (default 10 s) and, where the OS allows,
    CPU-time / memory / file-size / open-file limits (resource.setrlimit);
  * Python's isolated mode (-I: no user site, no PYTHON* env vars) and an
    empty environment;
  * networking disabled by default: socket creation raises inside the
    snippet (SANDBOX_NETWORK=on lifts it). A determined snippet could undo
    that patch; it only stops accidental network use.
The code and its output are shown to the user in the chat.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import List

MAX_OUTPUT = 8000

_PRELUDE = '''
import socket as _s
def _blocked(*a, **k):
    raise OSError("network access is turned off in the sandbox")
class _NoSocket(_s.socket):
    def __init__(self, *a, **k):
        _blocked()
_s.socket = _NoSocket
_s.create_connection = _blocked
_s.getaddrinfo = _blocked
del _s
'''


@dataclass
class RunResult:
    code: str
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool = False
    files: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def summary(self) -> str:
        if self.timed_out:
            return "Timed out."
        out = self.stdout.strip()
        err = self.stderr.strip()
        if self.exit_code != 0:
            return (out + "\n" if out else "") + (err.splitlines()[-1] if err else "exit code {}".format(self.exit_code))
        return out or "(no output)"


def _limits(cpu: int, mem_mb: int):
    def apply():  # pragma: no cover - runs in the child
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
            resource.setrlimit(resource.RLIMIT_FSIZE, (20 * 1024 * 1024, 20 * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 1024 * 1024, mem_mb * 1024 * 1024))
            except (ValueError, OSError):
                pass  # macOS does not enforce RLIMIT_AS
        except Exception:
            pass
    return apply


def run_python(code: str, timeout: float = 10.0, network: bool = False, mem_mb: int = 1024,
               keep_dir: str = "") -> RunResult:
    """Run code in a temp dir; return its output. keep_dir: copy created files there."""
    work = tempfile.mkdtemp(prefix="hsr-run-")
    try:
        path = os.path.join(work, "main.py")
        with open(path, "w", encoding="utf-8") as fh:
            if not network:
                fh.write(_PRELUDE)
            fh.write("\n" + code + "\n")
        env = {"PATH": "/usr/bin:/bin", "HOME": work, "TMPDIR": work, "LANG": "C.UTF-8",
               "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
        kw = {}
        if os.name == "posix":
            kw["preexec_fn"] = _limits(int(timeout) + 1, mem_mb)
        try:
            p = subprocess.run([sys.executable, "-I", path], cwd=work, env=env, capture_output=True,
                               text=True, timeout=timeout, **kw)
            res = RunResult(code, p.stdout[-MAX_OUTPUT:], p.stderr[-MAX_OUTPUT:], p.returncode)
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            res = RunResult(code, out[-MAX_OUTPUT:], "", -9, timed_out=True)
        res.stderr = res.stderr.replace(path, "main.py")
        made = sorted(f for f in os.listdir(work) if f != "main.py")
        res.files = made
        if keep_dir and made:
            os.makedirs(keep_dir, exist_ok=True)
            for f in made:
                src = os.path.join(work, f)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(keep_dir, f))
        return res
    finally:
        shutil.rmtree(work, ignore_errors=True)
