"""Environment-guarded installer for the Vietnamese Sign Language Recognition project.

Usage
-----
    python scripts/install.py [--check-only] [extra pip args]

The script enforces three invariants before forwarding to pip
(see Requirements 11.1, 11.2, 11.3 and design "Cross-cutting Concerns -
Environment Guard"):

1. The interpreter executing this script MUST be the project venv interpreter
   at ``D:/Duy/LVCF/DACD/model/.venv/Scripts/python.exe``. Any other interpreter
   (system Python on C:, a different venv, etc.) is refused so installs cannot
   leak outside the project root.
2. The interpreter version MUST be Python 3.10 or 3.11. Python 3.12+ and older
   versions are rejected because the pinned MediaPipe / MMPose wheels do not
   support them.
3. On success, the guard forwards to ``python -m pip install -r requirements.txt``
   (plus any extra args passed on the command line) and tees pip's combined
   stdout/stderr into ``runs/_bootstrap/install.log`` with a timestamp header.

Pass ``--check-only`` to run the guard alone (no pip invocation). This is the
recommended way to verify the guard from CI or from a developer shell.

Example
-------
    .\\.venv\\Scripts\\python.exe scripts/install.py --check-only
    .\\.venv\\Scripts\\python.exe scripts/install.py
    .\\.venv\\Scripts\\python.exe scripts/install.py --upgrade --no-cache-dir
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

# ---------------------------------------------------------------------------
# Constants. The expected venv interpreter is hard-coded per design because
# this script's only purpose is to refuse to run anywhere else.
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(r"D:/Duy/LVCF/DACD/model").resolve()
EXPECTED_VENV_PYTHON = (PROJECT_ROOT / ".venv" / "Scripts" / "python.exe").resolve()
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"
BOOTSTRAP_LOG_DIR = PROJECT_ROOT / "runs" / "_bootstrap"
BOOTSTRAP_LOG_FILE = BOOTSTRAP_LOG_DIR / "install.log"
SUPPORTED_PYTHON_VERSIONS: frozenset[tuple[int, int]] = frozenset({(3, 10), (3, 11)})


# ---------------------------------------------------------------------------
# Guard helpers.
# ---------------------------------------------------------------------------


def _normcase(path: Path) -> str:
    """Return the canonical, case-folded string form of *path* for comparison.

    Windows paths are case-insensitive, so two paths that point at the same
    file may differ only in case (``D:\\...`` vs ``d:\\...``). ``os.path.normcase``
    folds case on Windows and is a no-op on POSIX, which is the right
    semantic for an interpreter-equality check.
    """
    return os.path.normcase(str(path.resolve()))


def _check_interpreter_path() -> None:
    """Reject the install if we are not running inside the project venv."""
    actual = Path(sys.executable).resolve()
    if _normcase(actual) != _normcase(EXPECTED_VENV_PYTHON):
        sys.stderr.write(
            "ERROR: Refusing to install.\n"
            f"  Current interpreter : {actual}\n"
            f"  Expected interpreter: {EXPECTED_VENV_PYTHON}\n"
            "  This installer must be invoked with the project venv Python\n"
            "  to avoid leaking packages onto the system Python on C:.\n"
            "  Re-run with:\n"
            f"      {EXPECTED_VENV_PYTHON} scripts/install.py\n"
        )
        sys.exit(2)


def _check_interpreter_version() -> None:
    """Reject the install if the venv Python is not 3.10 or 3.11."""
    version = sys.version_info[:2]
    if version not in SUPPORTED_PYTHON_VERSIONS:
        supported = ", ".join(f"{maj}.{min_}" for maj, min_ in sorted(SUPPORTED_PYTHON_VERSIONS))
        sys.stderr.write(
            "ERROR: Refusing to install.\n"
            f"  Detected Python    : {sys.version.splitlines()[0]}\n"
            f"  Supported versions : {supported}\n"
            "  Recreate the venv with a supported interpreter (see docs/ENV.md).\n"
        )
        sys.exit(3)


def run_guard() -> None:
    """Run all environment guards. Exits the process on any violation."""
    _check_interpreter_path()
    _check_interpreter_version()


# ---------------------------------------------------------------------------
# Forward to pip.
# ---------------------------------------------------------------------------


def _ensure_log_dir() -> None:
    BOOTSTRAP_LOG_DIR.mkdir(parents=True, exist_ok=True)


def _timestamp_iso_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append_log(text: str) -> None:
    _ensure_log_dir()
    with BOOTSTRAP_LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(text)


def forward_to_pip(extra_args: Sequence[str]) -> int:
    """Invoke ``python -m pip install -r requirements.txt`` and tee output to the log.

    Returns pip's exit code.
    """
    if not REQUIREMENTS_FILE.exists():
        sys.stderr.write(
            "ERROR: requirements.txt not found at "
            f"{REQUIREMENTS_FILE}.\n"
            "  Create it (task 1.3) before running the installer.\n"
        )
        return 4

    cmd: list[str] = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-r",
        str(REQUIREMENTS_FILE),
        *extra_args,
    ]

    header = (
        "============================================================\n"
        f"install.py run @ {_timestamp_iso_utc()}\n"
        f"  interpreter : {sys.executable}\n"
        f"  python      : {sys.version.splitlines()[0]}\n"
        f"  command     : {' '.join(cmd)}\n"
        "============================================================\n"
    )
    sys.stdout.write(header)
    sys.stdout.flush()
    _append_log(header)

    # Run pip in a subprocess and tee combined stdout/stderr line-by-line so
    # the user sees live progress AND we capture the full transcript on disk.
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            _append_log(line)
    finally:
        proc.stdout.close()
        rc = proc.wait()

    footer = (
        f"--- pip exit code: {rc} @ {_timestamp_iso_utc()} ---\n\n"
    )
    sys.stdout.write(footer)
    sys.stdout.flush()
    _append_log(footer)
    return rc


# ---------------------------------------------------------------------------
# CLI entry point.
# ---------------------------------------------------------------------------


def main(argv: Sequence[str]) -> int:
    args = list(argv)
    check_only = False
    if "--check-only" in args:
        check_only = True
        args = [a for a in args if a != "--check-only"]

    run_guard()

    if check_only:
        sys.stdout.write(
            "Environment guard OK.\n"
            f"  interpreter : {sys.executable}\n"
            f"  python      : {sys.version.splitlines()[0]}\n"
        )
        return 0

    return forward_to_pip(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
