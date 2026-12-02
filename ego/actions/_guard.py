"""Bootstrap for sandboxed code. Runs in a separate Python process.

Usage: python -I _guard.py <sandbox_dir> <script.py>

An audit hook (PEP 578) is installed before any untrusted code runs. Audit hooks cannot
be removed once added. The hook blocks:

* writes, deletions and renames outside the sandbox
* reads outside the sandbox and the Python installation
* network operations, spawning processes, signals and loading native libraries via ctypes

This is a guardrail against accidents and overreach by the being's own code, combined
with OS resource limits and (on Linux, when available) a network namespace. It is not a
hardened security boundary against a determined adversary; for that, run ego inside a
container or VM.
"""

import os
import sys


def _install(sandbox: str) -> None:
    sandbox = os.path.realpath(sandbox)
    read_roots = {sandbox}
    for p in list(sys.path) + [sys.prefix, sys.base_prefix, sys.exec_prefix]:
        if p:
            try:
                read_roots.add(os.path.realpath(p))
            except Exception:
                pass
    read_roots |= {"/dev/null", "/dev/urandom", "/dev/random", "/etc/localtime", "/usr/share/zoneinfo", "/usr/lib/locale", "/etc/mime.types"}
    read_roots = tuple(sorted(read_roots))
    sep = os.sep

    write_flags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
    realpath = os.path.realpath
    fspath = os.fspath

    def resolve(p):
        if isinstance(p, int) or p is None:
            return None
        try:
            p = fspath(p)
            if isinstance(p, bytes):
                p = p.decode("utf-8", "replace")
            return realpath(p)
        except Exception:
            return "<unresolvable>"

    def inside(path, roots):
        if path is None:
            return True
        for r in roots:
            if path == r or path.startswith(r if r.endswith(sep) else r + sep):
                return True
        return False

    def deny(what):
        raise PermissionError(f"sandbox: {what} is not permitted")

    blocked = {
        "socket.connect": "network access",
        "socket.bind": "network access",
        "socket.sendto": "network access",
        "socket.sendmsg": "network access",
        "socket.getaddrinfo": "network access",
        "socket.gethostbyname": "network access",
        "socket.gethostbyaddr": "network access",
        "urllib.Request": "network access",
        "subprocess.Popen": "starting processes",
        "os.system": "starting processes",
        "os.exec": "starting processes",
        "os.posix_spawn": "starting processes",
        "os.spawn": "starting processes",
        "os.fork": "forking",
        "os.forkpty": "forking",
        "os.startfile": "starting processes",
        "pty.spawn": "starting processes",
        "os.kill": "sending signals",
        "os.killpg": "sending signals",
        "signal.pthread_kill": "sending signals",
        "webbrowser.open": "opening a browser",
        "resource.setrlimit": "changing resource limits",
    }
    path_write_events = {
        "os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate", "os.utime",
        "shutil.rmtree", "os.chflags", "os.lchflags", "os.setxattr", "os.removexattr",
    }
    two_path_events = {"os.rename", "os.link", "os.symlink", "shutil.copyfile", "shutil.copytree", "shutil.move", "shutil.copymode", "shutil.copystat"}
    read_dir_events = {"os.listdir", "os.scandir", "glob.glob", "os.listxattr"}

    def hook(event, args):
        if event == "open":
            path = resolve(args[0])
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool((flags or 0) & write_flags)
            if writing and not inside(path, (sandbox,)):
                deny(f"writing to {path}")
            if not writing and not inside(path, read_roots):
                deny(f"reading {path}")
        elif event in blocked:
            deny(blocked[event])
        elif event == "ctypes.dlopen":
            if args and args[0] is not None:
                deny("loading native libraries")
        elif event in path_write_events:
            if args and not inside(resolve(args[0]), (sandbox,)):
                deny(f"{event} outside the sandbox")
        elif event in two_path_events:
            for a in args[:2]:
                if isinstance(a, (str, bytes, os.PathLike)) and not inside(resolve(a), (sandbox,)):
                    deny(f"{event} outside the sandbox")
        elif event in read_dir_events:
            if args and isinstance(args[0], (str, bytes, os.PathLike)) and not inside(resolve(args[0]), read_roots):
                deny(f"listing {resolve(args[0])}")
        elif event == "os.chdir":
            if args and not inside(resolve(args[0]), (sandbox,)):
                deny("leaving the sandbox directory")
        elif event == "sqlite3.connect":
            db = args[0] if args else ""
            if isinstance(db, (str, bytes, os.PathLike)) and fspath(db) not in (":memory:", b":memory:", ""):
                if not inside(resolve(db), (sandbox,)):
                    deny("opening a database outside the sandbox")

    sys.addaudithook(hook)


def main() -> None:
    sandbox, script = sys.argv[1], sys.argv[2]
    os.chdir(sandbox)
    sys.path.insert(0, os.path.realpath(sandbox))
    _install(sandbox)
    sys.argv = [script]
    import runpy
    import traceback

    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit:
        raise
    except BaseException as exc:
        # Show the being only frames from code inside its sandbox, not this guard or runpy.
        root = os.path.realpath(sandbox)
        tb = [f for f in traceback.extract_tb(exc.__traceback__) if os.path.isabs(f.filename) and os.path.realpath(f.filename).startswith(root + os.sep)]
        lines = ["Traceback (most recent call last):\n"] + traceback.format_list(tb) if tb else []
        lines += traceback.format_exception_only(type(exc), exc)
        text = "".join(lines).replace(os.path.realpath(script), "<your code>").replace(script, "<your code>").replace(root + os.sep, "")
        sys.stderr.write(text)
        sys.exit(1)


if __name__ == "__main__":
    main()
