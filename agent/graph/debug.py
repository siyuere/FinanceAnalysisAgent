"""Lightweight, toggleable tracing for the agent workflow.

Enable by setting ``AGENT_DEBUG=1`` (or passing ``--debug`` to the CLI). Traces
go to stderr with an ``[agent:<step>]`` prefix, so they never mix into the
answer on stdout. Disabled = zero overhead beyond a dict lookup.
"""

import json
import os
import sys
from typing import Any

# ANSI cyan for the step header; harmless if the terminal ignores it.
_HEADER = "\033[36m"
_RESET = "\033[0m"

# How much of a long string value to show before truncating.
_MAX_LEN = 1200


def enabled() -> bool:
    """Whether debug tracing is on (read dynamically so the CLI flag works)."""
    return os.environ.get("AGENT_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


def _fmt(value: Any) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, default=str, indent=2)
        except (TypeError, ValueError):
            text = repr(value)
    if len(text) > _MAX_LEN:
        text = text[:_MAX_LEN] + f"… [+{len(text) - _MAX_LEN} chars]"
    # Indent multi-line values so they sit under their key.
    return text.replace("\n", "\n    ")


def dbg(step: str, **fields: Any) -> None:
    """Print a labeled trace block for one workflow step (no-op unless enabled)."""
    if not enabled():
        return
    print(f"{_HEADER}[agent:{step}]{_RESET}", file=sys.stderr)
    for key, value in fields.items():
        print(f"  {key}: {_fmt(value)}", file=sys.stderr)
    sys.stderr.flush()
