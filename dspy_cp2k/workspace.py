"""Visible, persistent per-calculation workspaces.

The calculators in :mod:`dspy_cp2k.calculator` keep their scratch in a
``tempfile.mkdtemp`` directory that is deleted when the calculator is cleaned
up. That is the right default for many disposable agent "probe" calls, but it is
the wrong default for anything a human needs to *inspect, rerun, or publish*: a
CP2K relaxation or NEB whose inputs and outputs vanish is not reproducible.

This module provides the opposite mode. A :class:`Workspace` is a named folder,
by default under ``./calculations`` in the current working directory, that holds
a complete, human-readable case::

    calculations/
      relax_gold_20240131_141530/
        README.md        # provenance, settings, and why they were chosen
        structure.xyz    # the exact geometry used (inspectable in ASE-GUI)
        cp2k.inp         # the rendered CP2K input (or xtb section)
        job.sh           # a runnable batch script
        cp2k.out-001     # output (once run)
        ...

The tools in :mod:`dspy_cp2k.tools` create a workspace for each "preparation"
call, so ``fetch_structure(...) -> prepare_input_file(...)`` leaves everything on
disk for the user, and passing ``workspace=<dir>`` to a calculation tool makes
the calculator write its scratch there and keep it.

Nothing here is required for a calculation to work; it is purely about making
the work visible and reproducible.
"""

from __future__ import annotations

import datetime
import json
import re
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .config import get_config


# --------------------------------------------------------------------------- #
#  Naming helpers
# --------------------------------------------------------------------------- #
def slugify(text: str, *, max_len: int = 40) -> str:
    """Turn an arbitrary label into a safe, readable folder-name fragment."""
    text = str(text or "").strip()
    # Keep alphanumerics, dashes and underscores; collapse everything else.
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:max_len] or "case"


def default_root() -> Path:
    """Return the root directory under which workspaces are created.

    ``DSPY_CP2K_WORKDIR`` / ``configure(workdir=...)`` wins if set; otherwise we
    use ``./calculations`` in the *current* directory so the user can see it.
    This deliberately differs from the calculator's ephemeral default so that
    "where did my calculation go?" has an obvious answer.
    """
    cfg = get_config()
    if cfg.workdir:
        return Path(cfg.workdir).expanduser()
    return Path.cwd() / "calculations"


# --------------------------------------------------------------------------- #
#  Workspace
# --------------------------------------------------------------------------- #
@dataclass
class Workspace:
    """A visible, persistent directory for one calculation case."""

    path: Path
    label: str
    files: Dict[str, str] = field(default_factory=dict)  # name -> description

    # ------------------------------------------------------------------ #
    def file(self, name: str) -> Path:
        """Absolute path to a file inside the workspace."""
        return self.path / name

    def write(self, name: str, text: str, *, description: str = "") -> Path:
        """Write ``text`` to ``name`` and record it in the manifest."""
        target = self.file(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        if description:
            self.files[name] = description
        return target

    def to_dict(self) -> Dict:
        """A JSON-able description of the workspace (for tool return values)."""
        return {
            "dir": str(self.path),
            "label": self.label,
            "files": dict(self.files),
            "listing": sorted(self._listing()),
        }

    def _listing(self) -> List[str]:
        try:
            return [p.name for p in self.path.iterdir() if p.is_file()]
        except OSError:
            return []


def create(label: str, *, root: Optional[str] = None,
           base_dir: Optional[str] = None, overwrite: bool = False) -> Workspace:
    """Create a new timestamped workspace directory and return it.

    Parameters
    ----------
    label:
        A short human label (e.g. ``"relax_gold"``) used in the folder name.
    root / base_dir:
        Where to create it. ``root`` takes a path string; ``base_dir`` is
        accepted as an alias. Defaults to :func:`default_root`.
    overwrite:
        If True and the directory already exists, reuse it instead of
        appending a numeric suffix.
    """
    base = Path(root or base_dir or default_root()).expanduser()
    base.mkdir(parents=True, exist_ok=True)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{slugify(label)}_{stamp}"
    path = base / name

    if overwrite and path.exists():
        return Workspace(path=path, label=label)

    unique = path
    n = 1
    while unique.exists():
        n += 1
        unique = base / f"{name}_{n}"
    unique.mkdir(parents=True)
    return Workspace(path=unique, label=label)


def open_existing(path: str, label: Optional[str] = None) -> Workspace:
    """Wrap an existing directory as a Workspace (creating it if needed)."""
    p = Path(path).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return Workspace(path=p, label=label or p.name)


# --------------------------------------------------------------------------- #
#  README rendering
# --------------------------------------------------------------------------- #
def write_readme(workspace: Workspace, *, title: str, summary: str,
                 provenance: Optional[Dict] = None,
                 settings: Optional[Dict] = None,
                 rationale: Optional[List[str]] = None,
                 references: Optional[List[str]] = None,
                 run_hint: Optional[str] = None) -> Path:
    """Write a human-readable ``README.md`` describing the case.

    This is the "keep everything visible to the user" artifact: a user opening
    the folder should immediately understand what was computed, with what
    settings, why those settings were chosen, and how to rerun it.
    """
    lines: List[str] = [f"# {title}", ""]
    lines.append(summary.strip())
    lines.append("")

    if provenance:
        lines.append("## Provenance")
        lines.append("")
        for key, value in provenance.items():
            lines.append(f"- **{key}**: {value}")
        lines.append("")

    if settings:
        lines.append("## Settings")
        lines.append("")
        lines.append("| setting | value |")
        lines.append("|---|---|")
        for key, value in settings.items():
            lines.append(f"| `{key}` | {value} |")
        lines.append("")

    if rationale:
        lines.append("## Why these settings")
        lines.append("")
        for item in rationale:
            lines.append(f"- {item}")
        lines.append("")

    if references:
        lines.append("## References")
        lines.append("")
        for ref in references:
            lines.append(f"- {ref}")
        lines.append("")

    if workspace.files:
        lines.append("## Files")
        lines.append("")
        for name, desc in workspace.files.items():
            lines.append(f"- `{name}` - {desc}")
        lines.append("")

    if run_hint:
        lines.append("## How to run")
        lines.append("")
        lines.append("```bash")
        lines.append(run_hint)
        lines.append("```")
        lines.append("")

    lines.append(
        "_Generated by dspy_cp2k. Numbers are only as trustworthy as the "
        "backend used: `mock` is synthetic, `xtb` is semi-empirical, `cp2k` is "
        "the production DFT backend._"
    )
    lines.append("")
    return workspace.write("README.md", "\n".join(lines),
                          description="this file: provenance and settings")


def write_job_script(workspace: Workspace, *, command: str,
                     name: str = "job.sh") -> Path:
    """Write a small runnable shell script for the prepared case."""
    body = (
        "#!/usr/bin/env bash\n"
        "# Generated by dspy_cp2k. Adjust the scheduler lines for your cluster.\n"
        "set -euo pipefail\n"
        "cd \"$(dirname \"$0\")\"\n"
        "\n"
        f"{command}\n"
    )
    path = workspace.write(name, body, description="runnable batch script")
    try:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
    except OSError:
        pass
    return path


# --------------------------------------------------------------------------- #
#  Manifest sidecar
# --------------------------------------------------------------------------- #
def write_manifest(workspace: Workspace, data: Dict) -> Path:
    """Write a machine-readable ``manifest.json`` alongside the readable README."""
    return workspace.write(
        "manifest.json",
        json.dumps(data, indent=2, default=str),
        description="machine-readable summary (for scripts)",
    )


def copy_structure(workspace: Workspace, atoms, name: str = "structure.xyz") -> Path:
    """Write the exact geometry used to ``structure.xyz`` for inspection."""
    from ase.io import write as ase_write

    target = workspace.file(name)
    ase_write(str(target), atoms)
    workspace.files[name] = "the exact geometry used (open in ASE-GUI)"
    return target


def cleanup(workspace: Workspace) -> None:
    """Remove a workspace entirely (best effort)."""
    shutil.rmtree(workspace.path, ignore_errors=True)
