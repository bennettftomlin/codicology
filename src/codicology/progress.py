"""`convert --progress-json`: one JSON object per line on stderr, each with an
"event" key (phase, progress, result, error); other lines are not events.
The Calibre plugin listens: adding a field is safe, renaming one breaks it.
"""
import json
import sys

_enabled = False


def enable() -> None:
    global _enabled
    _enabled = True


def disable() -> None:
    """For tests; the flag is process-global."""
    global _enabled
    _enabled = False


def enabled() -> bool:
    return _enabled


def emit(**event) -> None:
    """One event on stderr, flushed immediately. A no-op unless enabled."""
    if not _enabled:
        return
    sys.stderr.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
    sys.stderr.flush()
