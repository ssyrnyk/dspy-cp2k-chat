"""Central configuration for the dspy_cp2k toolkit.

A single module-level :class:`Config` instance holds runtime settings such as
where scratch directories live, which CP2K binary to call, and whether we are
running in "mock" mode (no real external programs are invoked).  Everything
is overridable via :func:`configure` or environment variables, so the same
code runs unchanged on a laptop and on an HPC cluster.

Environment variables
----------------------
``DSPY_CP2K_BACKEND``       one of ``mock``, ``cp2k``, ``xtb`` (default ``mock``)
``DSPY_CP2K_BINARY``        path/name of the CP2K executable (default ``cp2k.psmp``)
``DSPY_CP2K_XTB_BINARY``    path/name of the xtb executable (default ``xtb``)
``DSPY_CP2K_WORKDIR``       root directory for calculation scratch space
``MP_API_KEY``              Materials Project API key (used by structure sources)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional

# Location of this package, used to resolve bundled input templates.
PACKAGE_ROOT = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_ROOT / "templates"


@dataclass
class Config:
    """Runtime configuration for the toolkit.

    Attributes
    ----------
    backend:
        Which compute backend to use by default. ``mock`` never launches an
        external process; ``cp2k`` and ``xtb`` shell out to real binaries.
    cp2k_binary:
        Command (or list of command tokens) used to launch CP2K.
    xtb_binary:
        Command used to launch xtb.
    workdir:
        Root directory under which per-calculation scratch folders are made.
        If ``None``, a temporary directory is created on demand.
    mp_api_key:
        Materials Project API key. Falls back to ``$MP_API_KEY``.
    default_cutoff:
        Default plane-wave cutoff (Ry) for CP2K.
    default_xtb_method:
        Default semiempirical method for the xtb backend (e.g. ``GFN2-xTB``).
    n_parallel:
        How many calculations an agent-controlled loop may run concurrently.
    keep_scratch:
        If ``False`` (default), scratch directories are cleaned up after a run.
    input_viewer:
        Program that opens the input file for review before a run is confirmed,
        e.g. ``kate``. Falls back to ``$DSPY_CP2K_INPUT_VIEWER``; unset means the
        input is only printed.
    """

    backend: str = field(default_factory=lambda: os.environ.get("DSPY_CP2K_BACKEND", "mock"))
    cp2k_binary: str = field(default_factory=lambda: os.environ.get("DSPY_CP2K_BINARY", "cp2k.psmp"))
    xtb_binary: str = field(default_factory=lambda: os.environ.get("DSPY_CP2K_XTB_BINARY", "xtb"))
    workdir: Optional[str] = field(default_factory=lambda: os.environ.get("DSPY_CP2K_WORKDIR"))
    mp_api_key: Optional[str] = field(default_factory=lambda: os.environ.get("MP_API_KEY"))
    default_cutoff: float = 600.0
    default_xtb_method: str = "GFN2-xTB"
    n_parallel: int = 1
    keep_scratch: bool = False
    input_viewer: Optional[str] = field(
        default_factory=lambda: os.environ.get("DSPY_CP2K_INPUT_VIEWER") or None)
    template_dir: Path = TEMPLATE_DIR

    # ------------------------------------------------------------------ #
    def resolved_workdir(self) -> Path:
        """Return the scratch root, creating it lazily if necessary."""
        if self.workdir:
            root = Path(self.workdir).expanduser().resolve()
        else:
            import tempfile

            root = Path(tempfile.gettempdir()) / "dspy_cp2k_scratch"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def cp2k_command(self) -> List[str]:
        """Tokenize the CP2K launch command."""
        return self.cp2k_binary.split()

    def xtb_command(self) -> List[str]:
        """Tokenize the xtb launch command."""
        return self.xtb_binary.split()


_CONFIG = Config()


def get_config() -> Config:
    """Return the current global configuration."""
    return _CONFIG


def configure(**kwargs) -> Config:
    """Update the global configuration in place and return it.

    Unknown keys raise ``TypeError`` so typos are caught early.

    Example
    -------
    >>> configure(backend="mock", default_cutoff=400)
    """
    global _CONFIG
    valid = {f.name for f in Config.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    unknown = set(kwargs) - valid
    if unknown:
        raise TypeError(f"Unknown configuration keys: {sorted(unknown)}")
    _CONFIG = replace(_CONFIG, **kwargs)
    return _CONFIG
