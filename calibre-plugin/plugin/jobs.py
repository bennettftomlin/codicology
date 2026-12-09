"""
The worker that a ThreadedJob runs. It takes complete argv lists, so it can
be tested with a stub speaking --progress-json. Each phase reports its own
done/total, so each gets a span of the bar (SPANS) sized to its duration.
"""
import subprocess

from calibre_plugins.codicology_ocr import runner

SPANS = {
    "ocr": (0.03, 0.86),
    "folios": (0.86, 0.96),
}
LABELS = {
    "ocr": "Reading pages",
    "folios": "Reading printed page numbers",
}


def _stage(out, key, argv, put, log, progress_at, label, timeout,
           abort=None):
    """One post-conversion stage, contained: a stage that times out, dies or
    is stopped becomes its own report line, never a failed job that throws
    away a finished EPUB. Stoppable while it runs, since these are long."""
    if abort is not None and abort.is_set():
        return
    put(progress_at, label)
    try:
        rc, text = runner.run_captured(argv, abort=abort, timeout=timeout,
                                       env=runner.child_env())
    except subprocess.TimeoutExpired as exc:
        text = (f"did not finish within {timeout}s and was stopped; "
                f"the book itself is unaffected")
        rc = -1
    except Exception as exc:
        text = f"could not run: {exc}"
        rc = -1
    if log is not None:
        for line in text.splitlines():
            log(line)
    out[key] = {"rc": rc, "output": text}


def convert_worker(argv, verify_argv, adjudicate_argv, review_argv,
                   book_id, epub_path, title,
                   abort=None, log=None, notifications=None):
    """
    Run a conversion, then optionally verify and adjudicate, and return
    what finished() needs:
    {'book_id', 'epub', 'title', 'result', 'verify', 'adjudicate'}.

    Raises runner.Aborted on cancellation and runner.Failed when the
    pipeline exits non-zero — ThreadedJob turns either into job.failed.
    """
    state = {"phase": "ocr"}

    def put(frac, msg):
        if notifications is not None:
            notifications.put((max(0.0, min(frac, 1.0)), msg))

    def on_progress(event):
        kind = event.get("event")
        if kind == "phase":
            state["phase"] = event.get("phase") or state["phase"]
            if event.get("message") and log is not None:
                log(event["message"])
        elif kind == "progress":
            phase = event.get("phase") or state["phase"]
            lo, hi = SPANS.get(phase, (0.03, 0.96))
            total = event.get("total") or 1
            frac = lo + (hi - lo) * min(event.get("done", 0) / total, 1.0)
            label = LABELS.get(phase, phase)
            note = event.get("note")
            put(frac, f"{label} {event.get('done')}/{total}"
                + (f" ({note})" if note else ""))
        elif kind == "error" and log is not None:
            log("ERROR: " + event.get("message", ""))

    # Lines the pipeline flags with [!], for the completion dialog.
    warnings = []

    def on_log(stream, text):
        for line in text.splitlines():
            flagged = line.strip()
            if flagged.startswith("[!]"):
                warnings.append(flagged[3:].strip())
        if log is not None:
            log(text)

    put(0.01, "Starting codicology")
    result = runner.run(argv, on_progress=on_progress, on_log=on_log,
                        abort=abort)

    out = {"book_id": book_id, "epub": epub_path, "title": title,
           "result": result, "verify": None, "adjudicate": None,
           "review": None, "warnings": warnings}

    if verify_argv:
        # exit status is a verdict: 0 clean, 1 "LOOK AT THIS", 2 crashed
        _stage(out, "verify", verify_argv, put, log,
               0.97, "Checking the EPUB for holes", 600, abort)

    if adjudicate_argv:
        # re-reads the whole book with the witnesses; never changes it
        _stage(out, "adjudicate", adjudicate_argv, put, log,
               0.98, "Adjudicating: re-reading with the witness engines",
               3600, abort)

    if (review_argv and out["adjudicate"] is not None
            and out["adjudicate"]["rc"] == 0):
        # mostly page rendering: geometry was recorded by adjudication
        _stage(out, "review", review_argv, put, log,
               0.99, "Rendering the review sheet", 1800, abort)

    put(1.0, "Done")
    return out
