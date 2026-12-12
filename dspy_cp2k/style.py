"""Colour for what the user reads in the terminal.

Only text printed to a real terminal is coloured; anything written to files,
logs or returned to the agent stays plain. ``NO_COLOR=1`` (the usual
convention) or ``DSPY_CP2K_COLOR=0`` turns it off; ``DSPY_CP2K_COLOR=1`` forces
it on.
"""

from __future__ import annotations

import os
import re
import sys

_CODES = {
    "bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33",
    "blue": "34", "magenta": "35", "cyan": "36",
}


def enabled(stream=None) -> bool:
    force = os.environ.get("DSPY_CP2K_COLOR")
    if force is not None:
        return force not in ("0", "", "no", "false")
    if os.environ.get("NO_COLOR"):
        return False
    stream = stream or sys.stdout
    return bool(getattr(stream, "isatty", lambda: False)()) and \
        os.environ.get("TERM") != "dumb"


def paint(text: str, *styles: str) -> str:
    """``text`` in the given styles, if colour is on."""
    if not enabled() or not styles:
        return text
    codes = ";".join(_CODES[s] for s in styles)
    return f"\x1b[{codes}m{text}\x1b[0m"


# Labels at the start of a card line, and how to show them.
_LABELS = [
    ("Answer:", ("bold", "yellow")),
    ("Why:", ("bold", "green")),
    ("Manual:", ("bold", "magenta")),
    ("Source:", ("dim",)),
    ("Instead you could:", ("bold", "blue")),
    ("CHECK:", ("bold", "red")),
]


def card(text: str) -> str:
    """A setting card: header in cyan, labels coloured, warnings in red."""
    if not enabled():
        return text
    out = []
    lines = text.splitlines()
    body = False
    for line in lines:
        stripped = line.strip()
        if set(stripped) == {"-"}:
            out.append(paint(line, "cyan"))
            continue
        if re.match(r"\[\d+/\d+\]", stripped):
            out.append(paint(line, "bold", "cyan"))
            body = True
            continue
        label = next(((lab, sty) for lab, sty in _LABELS if stripped.startswith(lab)),
                     None)
        if label:
            lab, sty = label
            indent = line[:len(line) - len(line.lstrip())]
            rest = stripped[len(lab):]
            rest_style = ("red",) if lab == "CHECK:" else ()
            out.append(indent + paint(lab, *sty) + (paint(rest, *rest_style)
                                                     if rest_style else rest))
            body = False
            continue
        if stripped.startswith("!"):
            out.append(paint(line, "bold", "red"))
        elif body and stripped:
            out.append(paint(line, "bold"))      # the proposed value
        else:
            out.append(line)
    return "\n".join(out)


def plan(text: str) -> str:
    """The final confirmation: plan, reasons, warnings and the input."""
    if not enabled():
        return text
    out = []
    in_input = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("PLAN "):
            out.append(paint(line, "bold", "cyan"))
        elif stripped in ("settings:", "why:", "warnings:") or \
                stripped.startswith(("task ", "structure ", "input check")):
            out.append(paint(line, "cyan"))
        elif stripped.startswith("!"):
            out.append(paint(line, "bold", "red"))
        elif stripped.endswith(":") and ("input" in stripped or "command" in stripped):
            out.append(paint(line, "bold", "magenta"))
            in_input = True
        elif set(stripped) == {"-"}:
            out.append(paint(line, "magenta"))
        elif stripped.startswith("- ") and not in_input:
            choice, _, rest = line.partition(":")
            out.append(paint(choice + ":", "green") + rest)
        elif in_input:
            out.append(paint(line, "dim"))
        else:
            out.append(line)
    return "\n".join(out)


def result(text: str) -> str:
    """A finished run: header in green, a failed convergence in red."""
    if not enabled():
        return text
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("RESULT "):
            out.append(paint(line, "bold", "green"))
        elif stripped.startswith("converged:"):
            ok = stripped.endswith("True")
            out.append(paint(line, "bold", "green" if ok else "red"))
        elif stripped.startswith("warnings:"):
            out.append(paint(line, "red"))
        elif re.match(r"[A-Za-z_]+:", stripped) and not stripped.startswith("saved"):
            key, _, rest = line.partition(":")
            out.append(paint(key + ":", "cyan") + rest)
        else:
            out.append(line)
    return "\n".join(out)


def banner(text: str) -> str:
    return paint(text, "bold", "magenta")


def prompt(text: str) -> str:
    return paint(text, "bold", "yellow")
