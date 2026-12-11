"""Shared helpers for the GUI tools: launch a pipeline stage / tool of the
active case as `python -m <module>` (same environment as the CLI)."""

import os
import sys

from aoir import paths


def module_cmd(module, *args):
    """(argv, popen_kwargs) to run `python -m module args` for the active case."""
    env = os.environ.copy()
    env["AOIR_CASE_DIR"] = paths.CASE_DIR
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(paths.REPO) + (os.pathsep + env["PYTHONPATH"]
                                           if env.get("PYTHONPATH") else "")
    return [sys.executable, "-m", module, *args], {"cwd": str(paths.REPO), "env": env}
