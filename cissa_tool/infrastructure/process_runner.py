"""Process execution adapter."""

from __future__ import annotations

import os
import subprocess
from typing import Sequence


def run_and_wait(cmd: Sequence[str], *, env: dict[str, str] | None = None) -> int:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    return int(subprocess.run(list(cmd), env=merged_env).returncode)

