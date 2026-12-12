"""High-level calculation routines exposed to the agent.

These functions take an ASE ``Atoms`` object plus a backend name and perform a
scientific task, returning a plain dict. They are intentionally thin wrappers
around ASE's optimizers and the calculators in :mod:`dspy_cp2k.calculator`, so
they stay readable and easy to test.

Available routines
-------------------
* :func:`single_point`            -- energy/forces at fixed geometry
* :func:`optimize_geometry`       -- relax atomic positions
* :func:`optimize_cell`           -- relax cell + positions (variable cell)
* :func:`converge_kpoints`        -- scan k-point grids, report convergence
* :func:`converge_cutoff`         -- scan plane-wave cutoffs, report convergence
* :func:`run_neb`                 -- nudged-elastic-band transition-state search

The k-point / cutoff convergence and NEB routines require the CP2K backend in
practice; with the mock backend they still run (so the agent's control flow can
be tested) but produce synthetic numbers that must not be trusted.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from typing import Dict, List, Optional

import numpy as np
from ase import Atoms
from ase.optimize import BFGS, FIRE
from ase.constraints import FixAtoms, FixBondLength

from .calculator import make_calculator, CP2KSECTIONS, CalcResult
from .config import get_config


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def _fmax(atoms: Atoms) -> float:
    try:
        forces = atoms.get_forces()
    except Exception:  # noqa: BLE001
        return float("nan")
    if len(forces) == 0:
        return 0.0
    return float(np.sqrt((forces ** 2).sum(axis=1).max()))


def _relax_scratch():
    """Context manager-ish helper returning a temp dir for a batch of calcs."""
    cfg = get_config()
    return tempfile.mkdtemp(prefix="dspy_batch_", dir=str(cfg.resolved_workdir()))


# --------------------------------------------------------------------------- #
#  Single point
# --------------------------------------------------------------------------- #
def single_point(
    atoms: Atoms,
    *,
    backend: Optional[str] = None,
    charge: int = 0,
    multiplicity: int = 1,
    cutoff: Optional[float] = None,
    **calc_kwargs,
) -> Dict:
    """Compute the energy and forces of ``atoms`` in one shot."""
    atoms = atoms.copy()
    kwargs = dict(charge=charge, multiplicity=multiplicity, **calc_kwargs)
    if cutoff is not None:
        kwargs["cutoff"] = cutoff
    calc = make_calculator(atoms, backend=backend, **kwargs)
    atoms.calc = calc
    result = None
    try:
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        result = calc.calc_result()
        out = {
            "task": "single_point",
            "backend": calc.backend_name if hasattr(calc, "backend_name") else result.backend,
            "energy_eV": float(energy),
            "fmax_eV_per_A": _fmax(atoms),
            "forces": forces.tolist(),
            "converged": result.converged,
            "warnings": _warnings(calc, result),
        }
    finally:
        _safe_cleanup(calc)
    return out


# --------------------------------------------------------------------------- #
#  Geometry / cell optimization
# --------------------------------------------------------------------------- #
def _warnings(calc, result) -> List[str]:
    """The last result's warnings, plus how many steps needed a fresh SCF guess."""
    out = [w for w in result.warnings if "repeated this geometry" not in w]
    n = getattr(calc, "_retries", 0)
    if n:
        out.append(f"{n} step(s) did not converge from the previous wavefunction "
                   "and were repeated from a fresh guess (same geometry and "
                   "settings)")
    return out


def _calculation_failed(exc: BaseException) -> bool:
    """Whether ``exc`` came from the electronic-structure code, not the optimizer."""
    from .calculator import CalculatorSetupError, CP2KError, XTBError
    from ase.calculators.calculator import CalculationFailed
    return isinstance(exc, (CP2KError, XTBError, CalculatorSetupError,
                            CalculationFailed))


def _optimizer(name: str):
    """The ASE optimizer class for ``name`` (BFGS or FIRE)."""
    classes = {"BFGS": BFGS, "FIRE": FIRE}
    try:
        return classes[name.upper()]
    except KeyError:
        raise ValueError(f"optimizer must be one of {list(classes)}, not {name!r}") from None


def optimize_geometry(
    atoms: Atoms,
    *,
    backend: Optional[str] = None,
    optimizer: str = "BFGS",
    fmax: float = 0.05,
    max_steps: int = 200,
    trajectory: Optional[str] = None,
    freeze_indices: Optional[List[int]] = None,
    fix_bonds: Optional[List[List[int]]] = None,
    charge: int = 0,
    multiplicity: int = 1,
    cutoff: Optional[float] = None,
    **calc_kwargs,
) -> Dict:
    """Relax atomic positions (cell fixed unless ``optimize_cell`` is used).

    ``freeze_indices`` fixes the listed atom indices (e.g. the bottom slab
    layers) during relaxation.

    ``fix_bonds`` holds the distance between pairs of atom indices at their
    *starting* value (ASE ``FixBondLength``). This is essential when relaxing a
    loose reactant complex: without it, an unconstrained minimization would let
    a nucleophile simply fall into the electrophile and collapse to product.
    Pass e.g. ``[[O_index, C_index], [C_index, I_index]]`` with one constraint
    active per endpoint so each endpoint stays near its intended state.
    """
    atoms = atoms.copy()
    constraints = []
    if freeze_indices:
        constraints.append(FixAtoms(indices=freeze_indices))
    if fix_bonds:
        constraints.extend(FixBondLength(a, b) for a, b in fix_bonds)
    if constraints:
        atoms.set_constraint(constraints)
    kwargs = dict(charge=charge, multiplicity=multiplicity, **calc_kwargs)
    if cutoff is not None:
        kwargs["cutoff"] = cutoff
    calc = make_calculator(atoms, backend=backend, **kwargs)
    atoms.calc = calc

    e0 = None
    reset_positions = atoms.get_positions().copy()
    try:
        e0 = atoms.get_potential_energy()
        opt_cls = _optimizer(optimizer)
        fallback = ""
        try:
            opt = opt_cls(atoms, logfile=None, trajectory=trajectory)
            converged = opt.run(fmax=fmax, steps=max_steps)
        except Exception as exc:  # noqa: BLE001
            # BFGS (Hessian update) can diverge -- e.g. numpy "eigenvalues did
            # not converge" -- on chemical systems with loose / hand-placed
            # geometries. FIRE is far more robust; retry with it. A failure of
            # the calculation itself (no SCF convergence, a crash) is not the
            # optimizer's fault: FIRE would hit it too, so report it.
            if opt_cls is FIRE or _calculation_failed(exc):
                raise
            fallback = (f"BFGS failed ({type(exc).__name__}: {exc}); restarted "
                        "from the initial geometry with FIRE")
            atoms.set_positions(reset_positions)
            if trajectory:  # keep the failed BFGS steps; FIRE gets its own file
                trajectory = str(trajectory).replace(".traj", "") + "_FIRE.traj"
                fallback += f"; FIRE steps are in {os.path.basename(trajectory)}"
            opt = FIRE(atoms, logfile=None, trajectory=trajectory)
            converged = opt.run(fmax=fmax, steps=max_steps)
        e1 = atoms.get_potential_energy()
        result = calc.calc_result()
        out = {
            "task": "optimize_geometry",
            "backend": result.backend,
            "optimizer": type(opt).__name__,
            "energy_initial_eV": float(e0),
            "energy_final_eV": float(e1),
            "fmax_eV_per_A": _fmax(atoms),
            "converged": bool(converged),
            "steps": getattr(opt, "get_number_of_steps", lambda: None)(),
            "warnings": _warnings(calc, result) + ([fallback] if fallback else []),
            "positions": atoms.get_positions().tolist(),
            "cell": atoms.cell.array.tolist(),
            "symbols": atoms.get_chemical_symbols(),
        }
    finally:
        _safe_cleanup(calc)
    return out


def optimize_cell(
    atoms: Atoms,
    *,
    backend: Optional[str] = None,
    optimizer: str = "BFGS",
    fmax: float = 0.05,
    max_steps: int = 100,
    trajectory: Optional[str] = None,
    charge: int = 0,
    multiplicity: int = 1,
    cutoff: Optional[float] = None,
    **calc_kwargs,
) -> Dict:
    """Relax both cell parameters and atomic positions (variable-cell).

    Uses ASE's ``FrechetCellFilter``/``ExpCellFilter`` when available, which
    needs stress from the calculator. The mock backend returns zero stress.
    """
    atoms = atoms.copy()
    kwargs = dict(charge=charge, multiplicity=multiplicity, **calc_kwargs)
    if cutoff is not None:
        kwargs["cutoff"] = cutoff
    calc = make_calculator(atoms, backend=backend, **kwargs)
    atoms.calc = calc

    try:
        filter_cls = _make_cell_filter(atoms)
        opt = _optimizer(optimizer)(filter_cls, logfile=None, trajectory=trajectory)
        converged = opt.run(fmax=fmax, steps=max_steps)
        result = calc.calc_result()
        out = {
            "task": "optimize_cell",
            "backend": result.backend,
            "optimizer": type(opt).__name__,
            "energy_final_eV": float(atoms.get_potential_energy()),
            "fmax_eV_per_A": _fmax(atoms),
            "converged": bool(converged),
            "steps": getattr(opt, "get_number_of_steps", lambda: None)(),
            "warnings": _warnings(calc, result),
            "cell": atoms.cell.array.tolist(),
            "positions": atoms.get_positions().tolist(),
            "symbols": atoms.get_chemical_symbols(),
        }
    finally:
        _safe_cleanup(calc)
    return out


def _make_cell_filter(atoms):
    # ASE >=3.22 has FrechetCellFilter; fall back to ExpCellFilter.
    try:
        from ase.filters import FrechetCellFilter
        return FrechetCellFilter(atoms)
    except Exception:  # noqa: BLE001
        from ase.constraints import ExpCellFilter
        return ExpCellFilter(atoms)


# --------------------------------------------------------------------------- #
#  k-point / cutoff convergence (CP2K-specific knobs)
# --------------------------------------------------------------------------- #
def converge_kpoints(
    atoms: Atoms,
    *,
    backend: Optional[str] = None,
    grids: Optional[List[int]] = None,
    energy_tol_eV: float = 0.01,
    charge: int = 0,
    multiplicity: int = 1,
    cutoff: Optional[float] = None,
    **calc_kwargs,
) -> Dict:
    """Scan Monkhorst-Pack k-point grids and report when the energy converges.

    A grid ``n`` means an ``n x n x n`` sampling. The routine returns energies
    per grid and the first grid whose energy differs from the densest grid by
    less than ``energy_tol_eV``.
    """
    grids = grids or [1, 2, 3, 4, 6]
    if getattr(atoms, "pbc", None) is None or not any(atoms.get_pbc()):
        return {
            "task": "converge_kpoints",
            "converged": True,
            "note": "non-periodic system: k-points not applicable",
            "results": [],
        }
    records = []
    warnings = set()
    for n in grids:
        ksec = CP2KSECTIONS.kpoints_section("MONKHORST-PACK", (n, n, n))
        res = single_point(
            atoms, backend=backend, charge=charge, multiplicity=multiplicity,
            cutoff=cutoff, kpoints_section=ksec, **calc_kwargs,
        )
        records.append({"grid": n, "energy_eV": res["energy_eV"]})
        warnings.update(res["warnings"])

    dense = records[-1]["energy_eV"]
    converged_grid = grids[-1]
    for rec in records:
        if abs(rec["energy_eV"] - dense) <= energy_tol_eV:
            converged_grid = rec["grid"]
            break
    return {
        "task": "converge_kpoints",
        # The densest point always agrees with itself; that shows nothing.
        "converged": converged_grid != grids[-1],
        "recommended_grid": converged_grid,
        "warnings": sorted(warnings),
        "energy_tol_eV": energy_tol_eV,
        "results": records,
    }


def converge_cutoff(
    atoms: Atoms,
    *,
    backend: Optional[str] = None,
    cutoffs: Optional[List[float]] = None,
    energy_tol_eV: float = 0.01,
    charge: int = 0,
    multiplicity: int = 1,
    **calc_kwargs,
) -> Dict:
    """Scan plane-wave cutoffs (Ry) and report the converged value."""
    cutoffs = cutoffs or [300.0, 400.0, 500.0, 600.0, 800.0]
    records = []
    warnings = set()
    for c in cutoffs:
        res = single_point(
            atoms, backend=backend, charge=charge, multiplicity=multiplicity,
            cutoff=c, **calc_kwargs,
        )
        records.append({"cutoff_Ry": c, "energy_eV": res["energy_eV"]})
        warnings.update(res["warnings"])

    dense = records[-1]["energy_eV"]
    recommended = cutoffs[-1]
    for rec in records:
        if abs(rec["energy_eV"] - dense) <= energy_tol_eV:
            recommended = rec["cutoff_Ry"]
            break
    return {
        "task": "converge_cutoff",
        "converged": recommended != cutoffs[-1],
        "recommended_cutoff_Ry": recommended,
        "warnings": sorted(warnings),
        "energy_tol_eV": energy_tol_eV,
        "results": records,
    }


# --------------------------------------------------------------------------- #
#  NEB
# --------------------------------------------------------------------------- #
def run_neb(
    initial: Atoms,
    final: Atoms,
    *,
    backend: Optional[str] = None,
    nimages: int = 5,
    optimizer: str = "FIRE",
    fmax: float = 0.05,
    climb: bool = True,
    max_steps: int = 200,
    freeze_indices: Optional[List[int]] = None,
    charge: int = 0,
    multiplicity: int = 1,
    cutoff: Optional[float] = None,
    **calc_kwargs,
) -> Dict:
    """Run a nudged-elastic-band transition-state search between two images.

    Parameters
    ----------
    initial, final:
        The reactant and product geometries. They must have the same atoms in
        the same order (see the ``checkorder``/``recenter`` helpers in the
        original repo for aligning these).
    nimages:
        Total number of images *including* endpoints (ASE convention here is
        ``nimages`` moving images between the two fixed endpoints).
    climb:
        Whether to run a second CI-NEB pass after the initial relaxation.

    Returns
    -------
    dict with per-image energies, the barrier height, and the index of the
    highest-energy (transition-state) image.
    """
    # ASE moved NEB from `ase.neb` to `ase.mep` around 3.23; support both.
    try:
        from ase.mep import NEB  # ASE >= 3.23
    except ImportError:  # pragma: no cover - older ASE
        from ase.neb import NEB
    from ase.optimize import FIRE

    if len(initial) != len(final):
        raise ValueError("initial and final must have the same number of atoms")

    initial = initial.copy()
    final = final.copy()

    # `nimages` counts moving images between the two endpoints.
    images = [initial] + [initial.copy() for _ in range(max(1, nimages))] + [final]
    neb = NEB(images)
    # IDPP interpolation avoids atoms passing through each other on the way
    # from reactant to product (a linear path can drive atoms to ~0 A apart,
    # crashing tight-binding/DFT calculators). Fall back to linear if the
    # installed ASE lacks 'idpp'.
    try:
        neb.interpolate(method="idpp")
    except Exception:  # noqa: BLE001
        neb.interpolate()

    calcs = []
    for image in images:
        if freeze_indices:
            image.set_constraint(FixAtoms(indices=freeze_indices))
        kwargs = dict(charge=charge, multiplicity=multiplicity, **calc_kwargs)
        if cutoff is not None:
            kwargs["cutoff"] = cutoff
        calc = make_calculator(image, backend=backend, **kwargs)
        image.calc = calc
        calcs.append(calc)

    try:
        # FIRE is markedly more robust than MDMin for tight-binding / DFT
        # potentials, where an aggressive MD step can push atoms into an
        # unphysical overlap and crash the calculator (e.g. xtb abort).
        opt = _optimizer(optimizer)(neb, logfile=None)
        converged = opt.run(fmax=fmax, steps=max_steps)
        if climb:
            neb.climb = True
            converged = opt.run(fmax=fmax, steps=max_steps)
        energies = [float(img.get_potential_energy()) for img in images]
        ts_index = int(np.argmax(energies))
        barrier = energies[ts_index] - energies[0]
        symbols = images[0].get_chemical_symbols()
        out = {
            "task": "run_neb",
            "backend": "cp2k" if backend == "cp2k" else (backend or get_config().backend),
            "nimages": len(images),
            "energies_eV": energies,
            "reaction_energy_eV": energies[-1] - energies[0],
            "barrier_eV": barrier,
            "ts_index": ts_index,
            "ts_positions": images[ts_index].get_positions().tolist(),
            "symbols": symbols,
            "converged": bool(converged),
            # Full relaxed path so the agent (or a human) can visualize it.
            "images": [
                {"symbols": symbols, "positions": img.get_positions().tolist()}
                for img in images
            ],
        }
    finally:
        for c in calcs:
            _safe_cleanup(c)
    return out


# --------------------------------------------------------------------------- #
#  Utilities
# --------------------------------------------------------------------------- #
def _safe_cleanup(calc):
    try:
        calc.cleanup()
    except Exception:  # noqa: BLE001
        pass
