"""Human structure review / editing workflow.

Auto-generated reaction geometries (from SMILES or the Materials Project) are a
*first guess*. A chemist will almost always want to inspect and nudge the
reactant and product frames before committing to an expensive NEB. This module
implements that round-trip:

1. :func:`export_frames` -- write the guess frames to a multi-frame file
   (``.traj`` / ``.xyz``) that a human can open.
2. :func:`open_in_ase_gui` -- launch ``ase gui`` on that file (optionally
   showing a linear interpolation so the user sees the tentative path).
3. :func:`wait_for_review` -- block until the human signals they're done, then
   read the (possibly edited) frames back from the same file.

The expected editing gesture is: open in ASE-GUI, move atoms, then *File >
Save* (which writes back to the same path). We re-read that path afterwards.

Everything degrades gracefully headlessly: if there is no display, we return the
original frames plus a note, so an agent can continue (or stop and ask).

The review *decision* (proceed / edit / abort) is separate and lives in
:mod:`dspy_cp2k.approval`; this module only concerns the structure exchange.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from ase import Atoms
from ase.calculators.calculator import CalculatorSetupError
from ase.io import read as ase_read, write as ase_write


# --------------------------------------------------------------------------- #
#  Result container
# --------------------------------------------------------------------------- #
@dataclass
class ReviewResult:
    """Outcome of a structure review/edit round-trip."""

    frames: List[Atoms]
    edited: bool           # did the returned geometry differ from the input?
    reviewed: bool         # did a human actually look at it?
    path: Optional[str]    # the file the human edited
    note: str = ""
    gui_launched: bool = False

    @property
    def reactant(self) -> Optional[Atoms]:
        return self.frames[0] if self.frames else None

    @property
    def product(self) -> Optional[Atoms]:
        return self.frames[-1] if len(self.frames) > 1 else None


# --------------------------------------------------------------------------- #
#  Display helpers
# --------------------------------------------------------------------------- #
def _has_display() -> bool:
    # For an *interactive* ASE-GUI/Tk session we require an actual DISPLAY (or
    # Wayland socket) env var. The mere presence of /tmp/.X11-unix is not enough
    # -- Tk will fail with "no display name" when $DISPLAY is unset.
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


# --------------------------------------------------------------------------- #
#  1. Export frames
# --------------------------------------------------------------------------- #
def new_reaction_dir(base_dir: Optional[str] = None,
                     *, prefix: str = "neb") -> str:
    """Create and return a fresh per-reaction directory.

    The directory is a timestamped subfolder (default under the configured
    ``workdir``) such as ``<workdir>/neb_20240131_141530/`` so each reaction's
    ``start.xyz`` / ``end.xyz`` (and later the NEB files) live together and never
    collide with other reactions.
    """
    import datetime

    if base_dir is None:
        from .workspace import default_root

        base_dir = str(default_root() / "edits")
    os.makedirs(base_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(base_dir, f"{prefix}_{stamp}")
    # Avoid collisions if two reactions start within the same second.
    unique = path
    n = 1
    while os.path.exists(unique):
        n += 1
        unique = f"{path}_{n}"
    os.makedirs(unique, exist_ok=True)
    return unique


def export_frames(frames: List[Atoms], path: Optional[str] = None,
                  *, fmt: Optional[str] = None) -> str:
    """Write ``frames`` to a single multi-frame file and return the path.

    Format is inferred from the path suffix (``.xyz`` -> XYZ, etc.). ``.xyz`` is
    used by default because it is portable and editable in any viewer; pass
    ``fmt='traj'`` (or a ``.traj`` path) when cell/pbc/constraints must be kept
    losslessly (e.g. periodic slab NEBs). When no path is given a temp ``.xyz``
    is used.
    """
    if path is None:
        fd, path = tempfile.mkstemp(prefix="dspy_frames_", suffix=".xyz")
        os.close(fd)
    ase_write(path, frames, format=fmt)
    return path


def _infer_format(path: Optional[str], periodic: bool) -> str:
    """Return an ASE format string from a filename, defaulting to xyz/traj."""
    if path:
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        if ext:
            return {"xyz": "xyz", "traj": "traj", "cif": "cif",
                    "vasp": "vasp", "poscar": "vasp"}.get(ext, ext)
    return "traj" if periodic else "xyz"


def export_structure(atoms: Atoms, path: str) -> str:
    """Write a single structure to ``path`` (format inferred from suffix)."""
    periodic = bool(any(atoms.get_pbc()))
    ase_write(path, atoms, format=_infer_format(path, periodic))
    return path


# --------------------------------------------------------------------------- #
#  2. Open in ASE GUI
# --------------------------------------------------------------------------- #
def open_in_ase_gui(path: str, *, interpolate: Optional[int] = None,
                    extra_args: Optional[List[str]] = None,
                    cwd: Optional[str] = None) -> bool:
    """Launch ``ase gui`` on ``path`` in the background.

    Parameters
    ----------
    interpolate:
        If given, pass ``--interpolate N`` so ASE shows a linear interpolation
        between the first and last frames -- a great visual sanity check for a
        reaction path guess.
    cwd:
        Working directory for the GUI process. We set this to the reaction
        folder so ASE-GUI's Save dialog starts in the right place. (Tk's save
        dialog does not default to the opened file's directory, so without this
        the user could save ``start.xyz`` somewhere unexpected.)

    Returns True if a GUI process was launched.
    """
    if not _has_display():
        return False
    # Launch in the reaction folder so the file appears with its bare name and
    # the Save dialog defaults near it.
    run_cwd = cwd or os.path.dirname(os.path.abspath(path)) or None

    def _launch(cmd: List[str]):
        try:
            return subprocess.Popen(cmd, cwd=run_cwd)
        except Exception:  # noqa: BLE001
            try:
                return subprocess.Popen(cmd)
            except Exception:  # noqa: BLE001
                return None

    # This interpreter's ASE: an `ase` on $PATH may belong to another one.
    args = [sys.executable, "-m", "ase", "gui", path]
    if interpolate:
        args += ["--interpolate", str(interpolate)]
    if extra_args:
        args += list(extra_args)

    proc = _launch(args)
    if proc is None:
        return False

    # Give the GUI a moment to start; if it exits immediately with an error
    # (e.g. Tk "no display name"), treat it as a failed launch instead of
    # pretending the user is looking at a window.
    time.sleep(1.0)
    code = proc.poll()
    if code is not None and code != 0:
        return False
    return True


# --------------------------------------------------------------------------- #
#  3. Wait for the human
# --------------------------------------------------------------------------- #
def wait_for_review(path: str, *, prompt: str = "Press Enter when you are done "
                    "editing (or type 'skip' to keep the original): ") -> bool:
    """Block on stdin until the human signals completion.

    Returns True if the human said they edited/saved, False if they skipped.
    Any non-interactive stdin returns False (keep original) so headless agents
    do not hang.
    """
    if not (sys.stdin and sys.stdin.isatty()):
        return False
    try:
        ans = input(prompt).strip().lower()
    except EOFError:
        return False
    return ans != "skip"


# --------------------------------------------------------------------------- #
#  Orchestration: review both frames
# --------------------------------------------------------------------------- #
def review_frames(
    frames: List[Atoms],
    *,
    path: Optional[str] = None,
    interpolate: Optional[int] = None,
    auto_open: bool = True,
    wait: bool = True,
    prompter: Optional[Callable[[str], bool]] = None,
) -> ReviewResult:
    """Full review round-trip for a list of frames (e.g. [reactant, product]).

    Steps: export -> open ASE GUI -> wait for human -> re-read the file.

    Parameters
    ----------
    frames:
        The guess geometries ([reactant, product], or a full path).
    path:
        Where to store the editable file (default: temp .traj).
    interpolate:
        Passed to ASE GUI (e.g. ``interpolate=len(frames)`` to show a path).
    auto_open:
        Whether to launch the GUI (False -> just export and return).
    wait:
        Whether to block for the human (False -> export + return immediately;
        useful when the caller manages its own wait loop).
    prompter:
        Optional override for the wait step: ``prompter(path) -> bool``.
        Lets tests (or a GUI callback) drive the "done editing" signal.

    Returns
    -------
    ReviewResult
    """
    original = [f.copy() for f in frames]
    path = export_frames(frames, path)

    gui_launched = False
    if auto_open:
        gui_launched = open_in_ase_gui(path, interpolate=interpolate)

    if not gui_launched:
        # No display: we cannot truly review; hand back the originals + a note.
        return ReviewResult(
            frames=original,
            edited=False,
            reviewed=False,
            path=path,
            note=("no display / ASE-GUI unavailable; frames were written to "
                  f"{path} for offline editing"),
            gui_launched=False,
        )

    # Wait for the human to finish editing.
    if prompter is not None:
        done = prompter(path)
    elif wait:
        done = wait_for_review(path)
    else:
        done = False

    # Re-read the (possibly edited) frames.
    edited_frames = _read_frames_or_original(path, original)
    edited = not _frames_equal(original, edited_frames)
    return ReviewResult(
        frames=edited_frames,
        edited=edited,
        reviewed=True,
        path=path,
        note=("human editing captured" if edited else "no changes detected"),
        gui_launched=True,
    )


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


_STRUCTURE_SUFFIXES = (".traj", ".xyz", ".extxyz", ".cif", ".vasp", ".pdb", ".json")
_CHECK = ("", "done", "ok", "okay", "y", "yes", "saved")
_SKIP = ("skip", "s", "cancel", "no change", "unchanged")


def saved_since(folder: str, since: float, exclude: str = "") -> List[str]:
    """Structure files in ``folder`` written after ``since``, newest first."""
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    found = []
    for name in names:
        full = os.path.join(folder, name)
        if (full != exclude and name.lower().endswith(_STRUCTURE_SUFFIXES)
                and os.path.isfile(full) and _mtime(full) > since):
            found.append(full)
    return sorted(found, key=_mtime, reverse=True)


def _wait_for_saved_edit(path: str, *, exported_mtime: float,
                         prompt: str,
                         prompter: Optional[Callable[[str], bool]] = None,
                         wait: bool = True,
                         max_attempts: int = 100,
                         ask: Callable[[str], str] = None) -> Optional[str]:
    """Wait for the user to save their edit; return the file they saved.

    ASE-GUI's Ctrl-S opens a *Save As* dialog, so the user may save under a
    different name. Anything saved into the same folder after we exported the
    file counts, after the user confirms it. Returns None if they skip, or if
    nobody is at the terminal.

    ``prompter`` (used by tests and GUIs) replaces the terminal: it is called
    once, and then only the exported file itself is accepted.
    """
    if prompter is not None:
        prompter(path)
        return path if _mtime(path) > exported_mtime else None
    if ask is None:
        if not (sys.stdin and sys.stdin.isatty()):
            return None
        ask = input
    folder = os.path.dirname(os.path.abspath(path))
    message = prompt
    for _ in range(max_attempts):
        try:
            ans = ask(message).strip().lower()
        except EOFError:
            return None
        if ans in _SKIP:
            return None
        if ans not in _CHECK:
            message = ("   Press Enter once you have saved, or type 'skip' to keep "
                       "the structure unchanged: ")
            continue
        if _mtime(path) > exported_mtime:
            return path
        for other in saved_since(folder, exported_mtime, exclude=path):
            try:
                yes = ask(f"   Found {os.path.basename(other)} saved in that folder. "
                          "Use it? [y/n]: ").strip().lower()
            except EOFError:
                return None
            if yes in ("y", "yes"):
                return other
        message = (f"\n!! Nothing new is saved in {folder}\n"
                   "   In ASE-GUI use File > Save As, go to that folder, and save "
                   "under any name\n   (.traj keeps the cell). Then press Enter, "
                   "or type 'skip': ")
    return None


# --------------------------------------------------------------------------- #
#  Interactive single-structure review (one edit round)
# --------------------------------------------------------------------------- #
class InteractiveReviewError(RuntimeError):
    """Raised when an interactive structure review cannot be performed.

    We deliberately do NOT degrade to a headless/file-only workflow here: the
    NEB endpoint setup is meant to be a human-in-the-loop, interactive step. A
    future remote-execution backend can catch this and stage files over SSH
    instead (see the ``stage_dir`` hook), but there is no silent fallback.
    """


def review_structure(
    atoms: Atoms,
    *,
    path: Optional[str] = None,
    title: str = "structure",
    role: Optional[str] = None,
    round_label: Optional[str] = None,
    prompter: Optional[Callable[[str], bool]] = None,
    wait: bool = True,
    stage_dir: Optional[str] = None,
) -> "ReviewResult":
    """Run ONE interactive ASE-GUI edit round for a single structure.

    The human opens the structure, moves atoms, saves back to the same file, and
    signals completion; the edited geometry is read back.

    This is *interactive by design*. If there is no display (or ASE-GUI cannot be
    launched) it raises :class:`InteractiveReviewError` -- it never silently
    pretends to review. A future remote-execution layer can pass ``stage_dir`` to
    receive the staged file instead (the error still carries the staged path).

    Parameters
    ----------
    atoms:
        The structure to review/edit (copied; the input is not mutated).
    path:
        Where to store the editable file. If omitted, a readable name is derived
        from ``role`` (``"start"`` -> ``<stage_dir>/start.xyz``,
        ``"end"`` -> ``<stage_dir>/end.xyz``); ``.xyz`` for non-periodic systems,
        ``.traj`` for periodic ones (so the cell/pbc is preserved).
    title:
        Human label shown in the prompt (e.g. "reactant").
    role:
        Short machine role used for the filename: ``"start"`` or ``"end"`` (any
        slug-safe string). Determines ``start.xyz`` / ``end.xyz``.
    round_label:
        Optional explicit banner, e.g. "ROUND 1 of 2". Shown in the prompt so
        the user always knows which endpoint they are editing.
    prompter:
        Optional ``prompter(path) -> bool`` to drive the "done editing" signal
        (e.g. a GUI callback or test stub). Defaults to a stdin prompt.
    wait:
        Whether to block for the human (ignored if ``prompter`` is given).
    stage_dir:
        Directory for the editable file (a per-reaction folder). Defaults to a
        temp dir if no ``path`` is supplied.

    Returns
    -------
    ReviewResult with ``frames == [edited_atoms]`` and ``path`` set to the file.

    Raises
    ------
    InteractiveReviewError
        If no display / ASE-GUI is unavailable.
    """
    original = atoms.copy()
    periodic = bool(any(original.get_pbc()))

    # Derive a human-readable filename (start.xyz / end.xyz) if not given.
    if path is None:
        ext = "traj" if periodic else "xyz"
        base_name = _slug(role or title) or "structure"
        if stage_dir is not None:
            os.makedirs(stage_dir, exist_ok=True)
            path = os.path.join(stage_dir, f"{base_name}.{ext}")
        else:
            fd, path = tempfile.mkstemp(prefix=f"{base_name}_", suffix=f".{ext}")
            os.close(fd)

    path = export_structure(original, path)
    exported_mtime = _mtime(path)

    if not _has_display():
        raise InteractiveReviewError(
            f"Cannot interactively review '{title}': no display available "
            "(DISPLAY / WAYLAND_DISPLAY not set). NEB endpoint setup requires "
            "an interactive ASE-GUI session; headless operation is not "
            f"supported. The guess was staged at {path} for a future "
            "remote-review workflow."
        )

    # Print an unambiguous banner BEFORE the GUI opens, so the user knows whether
    # they are editing the START or the END of the reaction.
    banner = _round_banner(round_label, title, role, path)

    gui_launched = open_in_ase_gui(path, cwd=os.path.dirname(os.path.abspath(path)))
    if not gui_launched:
        raise InteractiveReviewError(
            f"Cannot interactively review '{title}': ASE-GUI could not be "
            f"launched (is the `ase` command / python-ase GUI available?). The "
            f"guess was staged at {path}."
        )

    prompt = (
        f"\n{banner}\n"
        "In the ASE-GUI window:\n"
        "  - move atoms: select them, then Tools > Move atoms (Ctrl+M)\n"
        "  - add atoms or a molecule: select the atom(s) to place it near, then\n"
        "    Edit > Add atoms (Ctrl+A) and type an element or a molecule (e.g. CO)\n"
        "  - when done: File > Save As, into the folder above, under any name\n"
        "    (.traj keeps the cell; ASE-GUI does not save in place).\n"
        "Press Enter once saved, or type 'skip' to keep it unchanged: "
    )
    from . import style
    lines = prompt.split("\n")
    prompt = "\n".join([style.banner(ln) if ln.startswith(("=", "  EDIT", "  folder",
                                                          "  file", "  role"))
                         else ln for ln in lines[:-1]] + [style.prompt(lines[-1])])
    saved = None
    if prompter is not None or wait:
        saved = _wait_for_saved_edit(path, exported_mtime=exported_mtime,
                                     prompt=prompt, prompter=prompter, wait=wait)
    if saved:
        path = saved

    edited_frames = _read_frames_or_original(path, [original])
    # If the human changed the number of atoms or elements, that's a red flag;
    # keep the edited geometry but note it.
    edited = edited_frames[0]
    same_topology = (edited.get_chemical_symbols() == original.get_chemical_symbols())
    changed = not _frames_equal([original], [edited])
    saved = _mtime(path) > exported_mtime
    if changed:
        note = f"the user's edit was read from {os.path.basename(path)}"
        if not same_topology:
            note += (f"; atoms changed: {original.get_chemical_formula()} -> "
                     f"{edited.get_chemical_formula()}")
    elif saved:
        note = "the user saved, but the geometry is unchanged"
    else:
        note = "the user skipped without saving; the structure is unchanged"
    return ReviewResult(
        frames=[edited],
        edited=changed,
        reviewed=True,
        path=path,
        note=note,
        gui_launched=True,
    )


def _slug(text: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in text).strip("_") or "structure"


def _round_banner(round_label: Optional[str], title: str, role: Optional[str],
                  path: str) -> str:
    """Build a clear one-block banner identifying the endpoint being edited."""
    lines = []
    label = round_label or ""
    lines.append("=" * 64)
    lines.append(f"  {label + ': ' if label else ''}EDIT THE {title.upper()}")
    if role:
        lines.append(f"  role: {role.upper()}")
    lines.append(f"  folder: {os.path.dirname(os.path.abspath(path))}")
    lines.append(f"  file:   {os.path.basename(path)}")
    lines.append("=" * 64)
    return "\n".join(lines)


def _announce(banner: str) -> None:
    """Print the banner to the terminal (best effort; never raises)."""
    try:
        print("\n" + banner, flush=True)
    except Exception:  # noqa: BLE001
        pass


def _read_frames_or_original(path: str, fallback: List[Atoms]) -> List[Atoms]:
    try:
        frames = ase_read(path, index=":")
        if isinstance(frames, Atoms):
            frames = [frames]
        if frames:
            return frames
    except Exception:  # noqa: BLE001
        pass
    return [f.copy() for f in fallback]


def _frames_equal(a: List[Atoms], b: List[Atoms], tol: float = 1e-4) -> bool:
    if len(a) != len(b):
        return False
    import numpy as np

    for fa, fb in zip(a, b):
        if fa.get_chemical_symbols() != fb.get_chemical_symbols():
            return False
        if not np.allclose(fa.get_positions(), fb.get_positions(), atol=tol):
            return False
    return True


# --------------------------------------------------------------------------- #
#  Convenience: export an interpolated path file for inspection
# --------------------------------------------------------------------------- #
def optimize_endpoints(
    frames: List[Atoms],
    *,
    backend: Optional[str] = None,
    fmax: float = 0.05,
    max_steps: int = 200,
    charge: int = 0,
    multiplicity: int = 1,
    optimizer: str = "FIRE",
    fix_bonds_per_frame: Optional[List[Optional[List[List[int]]]]] = None,
) -> List[Atoms]:
    """Relax each endpoint structure to a local minimum.

    After a human edits the reactant/product guesses, those geometries are
    typically not at a minimum. Relaxing them (at fixed cell) before an NEB
    gives physically sensible endpoints and avoids the path having to "waste"
    its early iterations undoing bad contacts.

    Each frame is optimized independently. Returns the relaxed copies in the
    same order. Failures leave the corresponding frame unchanged, except that
    a system the backend cannot handle at all raises ``CalculatorSetupError``.
    """
    from . import calculations as calc

    relaxed: List[Atoms] = []
    for idx, frame in enumerate(frames):
        fix_bonds = None
        if fix_bonds_per_frame and idx < len(fix_bonds_per_frame):
            fix_bonds = fix_bonds_per_frame[idx]
        try:
            res = calc.optimize_geometry(
                frame, backend=backend, optimizer=optimizer, fmax=fmax,
                max_steps=max_steps, charge=charge, multiplicity=multiplicity,
                fix_bonds=fix_bonds,
            )
            new = frame.copy()
            new.set_positions(res["positions"])
            relaxed.append(new)
        except CalculatorSetupError:
            raise
        except Exception:  # noqa: BLE001
            relaxed.append(frame.copy())
    return relaxed


def interpolate_path(reactant: Atoms, product: Atoms, nimages: int,
                     method: str = "idpp") -> List[Atoms]:
    """Return an interpolated NEB path between two endpoints.

    ``method='idpp'`` (default) uses ASE's Image-Dependent Pair Potential
    interpolation, which avoids the atom-passes-through-atom collisions that a
    naive linear interpolation produces for substitution/translocation
    reactions (e.g. SN2). Use ``method='linear'`` for a straight-line path.
    """
    images = [reactant] + [reactant.copy() for _ in range(max(1, nimages))] + [product]
    try:
        from ase.mep import NEB
    except ImportError:  # pragma: no cover
        from ase.neb import NEB
    neb = NEB(images)
    try:
        neb.interpolate(method=method)
    except Exception:  # noqa: BLE001 - older ASE may lack 'idpp'
        neb.interpolate()
    return images


def check_path_contacts(images: List[Atoms], *, min_ok: float = 0.7
                        ) -> Dict:
    """Flag unphysically close contacts along an interpolated path.

    A blind linear interpolation between two hand-placed endpoints frequently
    drives atoms far too close together, which makes tight-binding/DFT
    calculators (e.g. xtb) crash or give nonsense. This reports the closest
    interatomic distance per image so the agent (or human) knows the guess needs
    editing.

    Parameters
    ----------
    min_ok: the smallest interatomic distance (Å) considered physical.

    Returns
    -------
    dict with ``ok`` (all images healthy), ``min_distance_per_image``,
    ``bad_images`` (indices with a contact below ``min_ok``), and ``note``.
    """
    import numpy as np

    per_image = []
    bad = []
    for i, img in enumerate(images):
        d = img.get_all_distances()
        np.fill_diagonal(d, np.inf)
        md = float(d.min()) if d.size else float("inf")
        per_image.append(round(md, 3))
        if md < min_ok:
            bad.append(i)
    return {
        "ok": len(bad) == 0,
        "min_ok_A": min_ok,
        "min_distance_per_image": per_image,
        "bad_images": bad,
        "note": (
            "path is clean" if not bad else
            f"{len(bad)} image(s) have contacts closer than {min_ok} Å; "
            "edit the endpoints (or add images) before running the NEB"
        ),
    }


def export_interpolated_path(reactant: Atoms, product: Atoms, nimages: int,
                             path: Optional[str] = None) -> str:
    """Write a linearly interpolated path so a human can eyeball the reaction.

    This is the *same* linear interpolation ASE's NEB starts from, so it is a
    faithful preview of what the NEB will refine.
    """
    images = interpolate_path(reactant, product, nimages, method="idpp")
    return export_frames(images, path)
