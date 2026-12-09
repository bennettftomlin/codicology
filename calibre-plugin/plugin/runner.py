"""
Run codicology as a subprocess from inside Calibre, and turn its output into
job progress. Imports nothing from calibre, so spike/check_runner.py can use
it without a GUI. The child's environment is scrubbed of Calibre's bundle
variables and given a usable PATH (see child_env).
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time

# Variables that point into Calibre's bundle: inherited, the child looks for
# certificates, libraries and fonts inside Calibre.app and fails obscurely.
SCRUB = (
    "SSL_CERT_DIR", "SSL_CERT_FILE", "OPENSSL_ENGINES", "OPENSSL_MODULES",
    "FONTCONFIG_FILE", "FONTCONFIG_PATH",
    "PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE", "PYTHONEXECUTABLE",
    "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH",
    "QT_PLUGIN_PATH", "QML2_IMPORT_PATH",
    "MAGICK_HOME", "MAGICK_CONFIGURE_PATH", "GS_LIB",
)

# A fallback for a Finder-launched Calibre's near-empty launchd PATH.
_BASE_PATH = {
    "win32": r"C:\Windows\system32;C:\Windows",
}.get(sys.platform, "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin")

# Where Homebrew's tesseract and llama-server live, missing from launchd's
# PATH. Appended, never prepended: anything the user put on PATH wins, and
# path_prepend wins over everything.
_EXTRA_BIN_DIRS = {
    "darwin": ("/opt/homebrew/bin", "/usr/local/bin"),
    "linux": ("/usr/local/bin",),
}.get(sys.platform, ())


class Aborted(Exception):
    """The user cancelled the job."""


class Failed(Exception):
    """The child exited non-zero."""

    def __init__(self, returncode, message=""):
        super().__init__(message or f"exited with status {returncode}")
        self.returncode = returncode
        self.message = message


def child_env(extra=None, path_prepend=()):
    """The environment a codicology subprocess should see: Calibre's own
    variables removed, a usable PATH, and `path_prepend` ahead of it all
    (codicology finds tesseract by bare name, so PATH is the only lever)."""
    env = {k: v for k, v in os.environ.items() if k not in SCRUB}
    env.pop("CALIBRE_WORKER", None)

    parts = [str(p) for p in path_prepend if p]
    existing = env.get("PATH") or _BASE_PATH
    if len(existing.split(os.pathsep)) < 3:
        existing = os.pathsep.join([existing, _BASE_PATH]) if existing else _BASE_PATH
    entries = existing.split(os.pathsep)
    entries += [d for d in _EXTRA_BIN_DIRS
                if d not in entries and os.path.isdir(d)]
    env["PATH"] = os.pathsep.join(parts + entries)

    # or the child block-buffers behind the pipe and progress comes at the end
    env["PYTHONUNBUFFERED"] = "1"
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    return env


def scrubbed(env=None):
    """Which variables child_env would strip. For diagnostics."""
    src = os.environ if env is None else env
    return sorted(k for k in SCRUB if k in src)


# ── the progress protocol ────────────────────────────────────────────────────
#
# --progress-json: one JSON object per line on stderr (see codicology's
# progress.py). Any other stderr line is log text.

def parse_progress(line):
    """A progress event, or None if this line is just log text."""
    line = line.strip()
    if not line or line[0] != "{":
        return None
    try:
        obj = json.loads(line)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) and "event" in obj else None


def _spawn_kwargs():
    """Put the child in its own process group so we can kill its children too."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _terminate(proc, grace=15.0):
    """Kill the child and its process group. The llama-server is in its own
    session and is stopped by the child on exit, which allows it ten
    seconds: `grace` must exceed that. It is a ceiling, not a delay."""
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=grace)
        else:
            import signal
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            if sys.platform != "win32":
                import signal
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except Exception:
            proc.kill()


def run_captured(argv, abort=None, timeout=None, env=None, cwd=None,
                 poll=0.5):
    """Run a short stage to completion and return (returncode, output).
    Like subprocess.run with capture_output, but stoppable via `abort`. A
    stop returns -1 and a line saying so, never an exception, so a finished
    EPUB is not thrown away. TimeoutExpired still raises."""
    proc = subprocess.Popen(
        [str(a) for a in argv], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, env=env, cwd=cwd, text=True,
        errors="replace", **_spawn_kwargs())
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        try:
            # communicate() may be retried after a timeout; it keeps both
            # pipes drained, so neither can fill and deadlock
            out, err = proc.communicate(timeout=poll)
            return proc.returncode, ((out or "") + (err or "")).strip()
        except subprocess.TimeoutExpired:
            pass
        if abort is not None and abort.is_set():
            _terminate(proc)
            return -1, ("stopped with the job; the EPUB itself is "
                        "already built and unaffected")
        if deadline is not None and time.monotonic() > deadline:
            _terminate(proc)
            raise subprocess.TimeoutExpired(argv, timeout)


def _pump(stream, name, q):
    try:
        for line in iter(stream.readline, ""):
            q.put((name, line))
    finally:
        q.put((name, None))
        try:
            stream.close()
        except Exception:
            pass


def run(argv, on_progress=None, on_log=None, abort=None,
        env_extra=None, path_prepend=(), cwd=None, poll=0.2):
    """
    Run codicology to completion.

    on_progress(event)  — one parsed JSON event
    on_log(stream, text) — a line of human output; stream is 'out' or 'err'
    abort               — anything with .is_set(); checked while waiting

    Returns the collected {"result": ...} event payload. Raises Aborted if
    cancelled, Failed if the child exits non-zero.
    """
    env = child_env(env_extra, path_prepend)
    proc = subprocess.Popen(
        [str(a) for a in argv],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=env, cwd=cwd, text=True, bufsize=1,
        errors="replace", **_spawn_kwargs())

    q = queue.Queue()
    for stream, name in ((proc.stdout, "out"), (proc.stderr, "err")):
        threading.Thread(target=_pump, args=(stream, name, q), daemon=True).start()

    result, error, open_streams = {}, None, 2
    try:
        while open_streams:
            if abort is not None and abort.is_set():
                _terminate(proc)
                raise Aborted()
            try:
                name, line = q.get(timeout=poll)
            except queue.Empty:
                continue
            if line is None:
                open_streams -= 1
                continue

            event = parse_progress(line) if name == "err" else None
            if event is None:
                if on_log:
                    on_log(name, line.rstrip("\n"))
                continue
            if event.get("event") == "result":
                result = event
            elif event.get("event") == "error":
                error = event.get("message") or "codicology reported an error"
            if on_progress:
                on_progress(event)
    finally:
        if proc.poll() is None:
            _terminate(proc)

    rc = proc.wait()
    if rc != 0:
        raise Failed(rc, error or "")
    return result
