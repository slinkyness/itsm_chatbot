"""Tests for utils/paths.py: the environment overrides that keep test and smoke runs out of the
real trees (ITSM_LOGS_DIR here; ITSM_CHECKPOINTS_DIR follows the same pattern)."""

from __future__ import annotations

import os
import subprocess
import sys

from tests.conftest import checked
from utils import paths

_PRINT_LOGS_DIR = "import utils.paths as p; print(p.LOGS_DIR)"


def _logs_dir_in_fresh_process(env_value: str | None) -> str:
    """LOGS_DIR as a fresh interpreter resolves it, with ITSM_LOGS_DIR set to `env_value`
    (None removes it). utils.paths imports only os and pathlib, so this stays cheap."""
    env = {k: v for k, v in os.environ.items() if k != "ITSM_LOGS_DIR"}
    if env_value is not None:
        env["ITSM_LOGS_DIR"] = env_value
    env["PYTHONPATH"] = str(paths.ROOT_DIR)
    done = subprocess.run(
        [sys.executable, "-c", _PRINT_LOGS_DIR],
        cwd=paths.ROOT_DIR, env=env, capture_output=True, text=True, timeout=60, check=True,
    )
    return done.stdout.strip()


def test_itsm_logs_dir_redirects_logs_dir(tmp_path):
    violations: list[str] = []
    with checked(violations, "override_wins"):
        got = _logs_dir_in_fresh_process(str(tmp_path))
        if got != str(tmp_path):
            violations.append(f"override_wins: ITSM_LOGS_DIR must become LOGS_DIR, got {got!r}")
    with checked(violations, "default_is_repo_logs"):
        got = _logs_dir_in_fresh_process(None)
        if got != str(paths.ROOT_DIR / "logs"):
            violations.append(
                f"default_is_repo_logs: without the override LOGS_DIR must stay <repo>/logs, got {got!r}"
            )
    with checked(violations, "empty_value_falls_back"):
        got = _logs_dir_in_fresh_process("")
        if got != str(paths.ROOT_DIR / "logs"):
            violations.append(
                f"empty_value_falls_back: an empty ITSM_LOGS_DIR must fall back to <repo>/logs, got {got!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def itsm_logs_dir_redirects_logs_dir failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_the_suite_never_writes_into_the_real_logs():
    """tests/conftest.py sets ITSM_LOGS_DIR before anything imports utils, so this session's
    loggers (and every subprocess it starts) write outside <repo>/logs."""
    real = paths.ROOT_DIR / "logs"
    assert paths.LOGS_DIR != real, (
        f"the test session must not resolve LOGS_DIR to the real {real}; got {paths.LOGS_DIR} "
        "(ITSM_LOGS_DIR missing or set after utils was imported)"
    )
