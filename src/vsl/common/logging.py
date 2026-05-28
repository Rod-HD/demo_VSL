"""Run-directory logging setup.

Implements the contract from `design.md` -> "Cross-cutting Concerns ->
Logging":

    `vsl.common.logging.setup(run_dir, level)` configures the root logger
    with two handlers:
      * a console handler (rich-format)
      * a JSON-line file handler at `run_dir/run.log`

    Module loggers continue to use `logging.getLogger(__name__)`.

The JSON-line format is one record per line, with fields ``ts``, ``level``,
``name``, ``msg``, plus any structured ``extra=`` keyword arguments the
caller passed to the logger. This keeps run logs machine-parseable
("forensic traceability" per design "Error Handling").

The console handler uses ``rich.logging.RichHandler`` when ``rich`` is
installed; if rich is somehow missing we fall back to a plain
``StreamHandler`` so import never fails in a fresh environment.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
from logging import Handler, Logger
from pathlib import Path
from typing import Any

from .paths import assert_under_root

# Fields that ``logging.LogRecord`` already carries; ``extra=`` keys we receive
# show up as additional attributes outside this set, and we surface them in
# the JSON output to preserve structured context.
_RESERVED_RECORD_KEYS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        # added by Logger.makeRecord under some configs
        "taskName",
    }
)


class JsonLineFormatter(logging.Formatter):
    """Format each ``LogRecord`` as a single-line JSON object.

    Output shape::

        {"ts": "2025-01-01T12:00:00.000+00:00",
         "level": "INFO",
         "name": "vsl.training",
         "msg": "epoch 1 done",
         ...extras passed via logger.info(..., extra={...})}

    ``exc_info`` is rendered as a traceback string under ``exc``.
    """

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401 - logging API
        # ISO-8601 with milliseconds and explicit UTC offset.
        ts = _dt.datetime.fromtimestamp(record.created, tz=_dt.timezone.utc)
        payload: dict[str, Any] = {
            "ts": ts.isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "name": record.name,
            "msg": record.getMessage(),
        }
        # Surface any keys the caller passed via `extra={...}`.
        for key, value in record.__dict__.items():
            if key in _RESERVED_RECORD_KEYS or key.startswith("_"):
                continue
            try:
                json.dumps(value)
                payload[key] = value
            except TypeError:
                payload[key] = repr(value)

        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = record.stack_info

        return json.dumps(payload, ensure_ascii=False)


def _make_console_handler(level: int) -> Handler:
    """Return a rich console handler if rich is available; else a plain one."""
    try:
        from rich.logging import RichHandler

        handler: Handler = RichHandler(
            level=level,
            rich_tracebacks=True,
            show_path=False,
            markup=False,
        )
        # RichHandler renders the timestamp / level itself, so the formatter
        # only needs the bare message.
        handler.setFormatter(logging.Formatter("%(message)s"))
        return handler
    except ImportError:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s %(levelname)s %(name)s: %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
        return handler


def setup(run_dir: Path | str, level: str = "INFO") -> Logger:
    """Configure the root logger with rich console + JSON-line file handlers.

    Parameters
    ----------
    run_dir:
        Directory under the project root where ``run.log`` is written. Created
        if it does not exist. Asserted to live under ``PROJECT_ROOT``
        (Requirement 11.6).
    level:
        Log level name (``"DEBUG"``, ``"INFO"``, ...). Defaults to
        ``"INFO"``.

    Returns
    -------
    logging.Logger
        The configured root logger. Idempotent: calling ``setup`` twice with
        the same ``run_dir`` reuses the existing handlers instead of stacking
        duplicates.
    """
    run_dir_path = assert_under_root(run_dir)
    run_dir_path.mkdir(parents=True, exist_ok=True)
    log_path = run_dir_path / "run.log"

    numeric_level = logging.getLevelName(level.upper() if isinstance(level, str) else level)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unknown log level: {level!r}")

    root = logging.getLogger()
    root.setLevel(numeric_level)

    # Idempotency: drop previously installed handlers we own. We tag our
    # handlers with a sentinel attribute so we don't disturb handlers added
    # by tests or notebooks.
    for existing in list(root.handlers):
        if getattr(existing, "_vsl_handler", False):
            root.removeHandler(existing)
            try:
                existing.close()
            except Exception:  # pragma: no cover - close-time errors are best effort
                pass

    console = _make_console_handler(numeric_level)
    console._vsl_handler = True  # type: ignore[attr-defined]
    root.addHandler(console)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(JsonLineFormatter())
    file_handler._vsl_handler = True  # type: ignore[attr-defined]
    root.addHandler(file_handler)

    root.debug("logging.setup: level=%s log_path=%s", level, log_path)
    return root


__all__ = ["setup", "JsonLineFormatter"]
