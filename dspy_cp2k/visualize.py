"""Structure visualisation for the human-in-the-loop workflow.

The point of this module is to let an agent show a *proposed* structure to a
human **before** spending CPU-hours on a real calculation. Several backends are
supported, chosen automatically (or explicitly):

* ``ase_gui``    -- ASE's interactive GUI (``ase gui``). Best for a local
                    workstation with a display.
* ``nglview``    -- ``nglview`` in a Jupyter notebook (interactive, 3D).
* ``py3dmol``    -- ``py3Dmol`` in a notebook (lightweight).
* ``matplotlib`` -- a static matplotlib figure (works anywhere with a backend).
* ``file``       -- write XYZ/PNG files to disk and return their paths (works
                    on a headless cluster; the human opens them later).
* ``text``       -- an ASCII summary / xyz text block (always available).

Because a headless HPC job cannot pop up a window, the *default* behaviour is
sensible and never blocks: :func:`show_structure` picks the best available
backend and falls back to ``text``/``file``. It returns a dict describing how
the structure was shown, so the agent can report it.

The visualization tools deliberately do NOT block waiting for a human. Blocking
approval is handled separately by :mod:`dspy_cp2k.approval`, so the two
concerns stay independent.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_BACKENDS = ["ase_gui", "nglview", "py3dmol", "matplotlib", "file", "text"]


# --------------------------------------------------------------------------- #
#  Backend detection
# --------------------------------------------------------------------------- #
def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def _has_display() -> bool:
    if os.environ.get("DISPLAY"):
        return True
    if os.environ.get("WAYLAND_DISPLAY"):
        return True
    return False


def available_backends() -> List[str]:
    """Return visualization backends usable in the current environment."""
    usable = ["text", "file"]  # always available
    if _has_module("ase"):
        # The `ase gui` script needs a display.
        if _has_display():
            usable.append("ase_gui")
    if _has_module("nglview"):
        usable.append("nglview")
    if _has_module("py3dmol"):
        usable.append("py3dmol")
    try:
        import matplotlib

        if matplotlib.get_backend().lower() not in ("agg",):
            usable.append("matplotlib")
    except Exception:  # noqa: BLE001
        pass
    return usable


def best_backend() -> str:
    """Pick the nicest backend available in the current environment."""
    for cand in ("ase_gui", "nglview", "py3dmol", "matplotlib"):
        if cand in available_backends():
            return cand
    return "text"


# --------------------------------------------------------------------------- #
#  Public API
# --------------------------------------------------------------------------- #
def show_structure(atoms, backend: Optional[str] = None, *, title: str = "",
                   outdir: Optional[str] = None) -> Dict:
    """Show ``atoms`` using the chosen (or best available) backend.

    Parameters
    ----------
    atoms:
        ASE ``Atoms`` (or anything with ``get_positions``/``get_chemical_symbols``).
    backend:
        One of :data:`_BACKENDS`. ``None`` -> :func:`best_backend`.
    title:
        A label (e.g. "proposed TS guess").
    outdir:
        Directory for the ``file`` backend. Defaults to a temp dir.

    Returns
    -------
    dict with ``backend``, ``shown`` (bool), ``files`` (paths, if any),
    ``text`` (an xyz-ish block, always), and ``note``.
    """
    backend = (backend or best_backend()).lower()
    if backend not in _BACKENDS:
        return {
            "backend": backend,
            "shown": False,
            "files": [],
            "text": "",
            "note": f"unknown backend '{backend}'; options: {_BACKENDS}",
        }

    text = _structure_text(atoms, title=title)
    files: List[str] = []
    note = ""
    shown = False

    try:
        if backend == "ase_gui":
            shown, file, note = _show_ase_gui(atoms, title, outdir)
            if file:
                files.append(file)
        elif backend == "nglview":
            shown, file, note = _show_nglview(atoms, title, outdir)
            if file:
                files.append(file)
        elif backend == "py3dmol":
            shown, file, note = _show_py3dmol(atoms, title, outdir)
            if file:
                files.append(file)
        elif backend == "matplotlib":
            shown, file, note = _show_matplotlib(atoms, title, outdir)
            if file:
                files.append(file)
        elif backend == "file":
            file = _write_xyz(atoms, title, outdir)
            files.append(file)
            note = "wrote structure file(s); open them in your viewer of choice"
            shown = True
        else:  # text
            shown = True
            note = "text-only rendering"
    except Exception as exc:  # noqa: BLE001
        # Always degrade to text + file rather than failing the agent.
        note = f"{backend} failed ({type(exc).__name__}: {exc}); fell back to text/file"
        try:
            files.append(_write_xyz(atoms, title, outdir))
        except Exception:  # noqa: BLE001
            pass
        backend = "text"
        shown = False

    return {
        "backend": backend,
        "shown": shown,
        "files": files,
        "text": text,
        "note": note,
    }


def show_trajectory(images, backend: Optional[str] = None, *,
                    outdir: Optional[str] = None, prefix: str = "image") -> Dict:
    """Write/show a sequence of structures (e.g. NEB images).

    Returns a dict with the per-image results plus a convenience ``files`` list.
    """
    outdir = outdir or tempfile.mkdtemp(prefix="dspy_vis_traj_")
    results = []
    all_files = []
    for i, atoms in enumerate(images):
        res = show_structure(atoms, backend=backend, title=f"{prefix} {i}",
                             outdir=outdir)
        results.append(res)
        all_files.extend(res.get("files", []))
    return {"n_images": len(images), "results": results, "files": all_files}


# --------------------------------------------------------------------------- #
#  Backend implementations
# --------------------------------------------------------------------------- #
def _write_xyz(atoms, title: str, outdir: Optional[str]) -> str:
    from ase.io import write as ase_write

    outdir = outdir or tempfile.mkdtemp(prefix="dspy_vis_")
    os.makedirs(outdir, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in (title or "structure"))
    path = os.path.join(outdir, f"{safe or 'structure'}.xyz")
    ase_write(path, atoms)
    return path


def _structure_text(atoms, title: str = "") -> str:
    """A compact xyz block plus a one-line summary."""
    try:
        symbols = atoms.get_chemical_symbols()
        positions = atoms.get_positions()
    except AttributeError:
        return f"# {title}\n(unrecognized object)"
    lines = [f"# {title}" if title else "# structure", f"{len(symbols)}", ""]
    for s, (x, y, z) in zip(symbols, positions):
        lines.append(f"{s:2s} {x:12.6f} {y:12.6f} {z:12.6f}")
    return "\n".join(lines)


def _show_ase_gui(atoms, title: str, outdir: Optional[str]):
    # `ase gui` is a separate process; we launch it non-blocking on the temp xyz.
    import subprocess
    import sys
    import time

    path = _write_xyz(atoms, title, outdir)
    # This interpreter's ASE: an `ase` on $PATH may belong to another one.
    # Start in the file's folder so ASE-GUI's Save dialog opens there.
    proc = subprocess.Popen([sys.executable, "-m", "ase", "gui", path],
                            cwd=os.path.dirname(os.path.abspath(path)),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    if proc.poll() not in (None, 0):
        raise RuntimeError("ASE-GUI could not open a window")
    return True, path, "launched `ase gui` (non-blocking)"


def _show_nglview(atoms, title: str, outdir: Optional[str]):
    import nglview

    view = nglview.show_ase(atoms)
    # In a notebook this displays inline; here we just return the widget.
    try:
        from IPython.display import display

        display(view)
        shown = True
    except Exception:  # noqa: BLE001
        shown = False
    return shown, None, "created nglview widget"


def _show_py3dmol(atoms, title: str, outdir: Optional[str]):
    import py3Dmol

    xyz = _structure_text(atoms)
    view = py3Dmol.view()
    view.addModel(xyz, "xyz")
    view.setStyle({"stick": {}})
    view.zoomTo()
    try:
        from IPython.display import display

        display(view)
        shown = True
    except Exception:  # noqa: BLE001
        shown = False
    return shown, None, "created py3Dmol view"


def _show_matplotlib(atoms, title: str, outdir: Optional[str]):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    outdir = outdir or tempfile.mkdtemp(prefix="dspy_vis_")
    os.makedirs(outdir, exist_ok=True)
    positions = atoms.get_positions()
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2], s=80)
    for s, (x, y, z) in zip(atoms.get_chemical_symbols(), positions):
        ax.text(x, y, z, f" {s}", fontsize=9)
    ax.set_title(title or "structure")
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    ax.set_zlabel("z (Å)")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in (title or "structure"))
    path = os.path.join(outdir, f"{safe or 'structure'}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    try:
        plt.show(block=False)
    except Exception:  # noqa: BLE001
        pass
    return True, path, "saved matplotlib figure (and attempted to show)"
