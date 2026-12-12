"""Structure acquisition for the dspy_cp2k toolkit.

The primary source is the **Materials Project** (via the ``mp-api`` client).
We also support reading local files (``.xyz``, ``.cif``, ``.vasp``, ...) and a
tiny built-in fallback so the agent can be exercised without network access or
an API key.

All fetchers return :class:`StructureRecord` objects: an ASE ``Atoms`` plus
provenance metadata, so the agent can report *where* a structure came from and
cache/reuse it by a stable ``ref`` id.

MP API keys are resolved from ``config.mp_api_key`` or the ``$MP_API_KEY``
environment variable. If ``mp-api`` is not installed or no key is present, the
Materials Project source raises a clear, catchable error explaining how to fix
it -- it never silently returns wrong data.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from ase import Atoms
from ase.io import read as ase_read, write as ase_write

from .config import get_config


class StructureSourceError(RuntimeError):
    """Raised when a structure cannot be retrieved from a source."""


@dataclass
class StructureRecord:
    """An ASE structure plus provenance metadata."""

    atoms: Atoms
    source: str
    ref: str  # stable identifier, e.g. "mp-149" or a file path
    formula: str = ""
    extra: Dict = field(default_factory=dict)

    def to_dict(self, include_atoms: bool = False) -> Dict:
        d = {
            "source": self.source,
            "ref": self.ref,
            "formula": self.formula,
            "natoms": len(self.atoms),
            "symbols": self.atoms.get_chemical_symbols(),
            "cell": self.atoms.cell.array.tolist(),
            "pbc": [bool(p) for p in self.atoms.get_pbc()],
            "energy": None,
        }
        d.update(self.extra)
        if include_atoms:
            d["positions"] = self.atoms.get_positions().tolist()
        return d


# --------------------------------------------------------------------------- #
#  Materials Project
# --------------------------------------------------------------------------- #
def _get_mp_api_key() -> Optional[str]:
    return get_config().mp_api_key or os.environ.get("MP_API_KEY")


def _mp_atoms_from_doc(doc) -> Atoms:
    """Convert a pymatgen ``Structure`` (from an MP document) to ASE Atoms."""
    structure = getattr(doc, "structure", None)
    if structure is None:
        raise StructureSourceError("MP document has no `structure` attribute")
    return Atoms(
        symbols=[str(s) for s in structure.species],
        positions=structure.cart_coords,
        cell=structure.lattice.matrix,
        pbc=True,
    )


def fetch_from_materials_project(
    query: str,
    *,
    index: int = 0,
) -> StructureRecord:
    """Fetch a structure from the Materials Project.

    Parameters
    ----------
    query:
        Either an MP id (e.g. ``"mp-149"``, Si) or a chemical formula
        (e.g. ``"GaN"``). Formulas return the lowest-energy matching entry.
    index:
        Which entry to select when a formula matches several (sorted by energy).

    Returns
    -------
    StructureRecord

    Raises
    ------
    StructureSourceError
        If ``mp-api`` is missing, no API key is configured, or nothing matches.
    """
    try:
        from mp_api.client import MPRester
    except Exception as exc:  # noqa: BLE001
        raise StructureSourceError(
            "The `mp-api` package is required for Materials Project access. "
            "Install it with `pip install mp-api`."
        ) from exc

    api_key = _get_mp_api_key()
    if not api_key:
        raise StructureSourceError(
            "No Materials Project API key found. Set it with "
            "`dspy_cp2k.configure(mp_api_key=...)` or the MP_API_KEY env var "
            "(get a key at https://materialsproject.org/api)."
        )

    with MPRester(api_key) as mpr:
        if query.startswith("mp-"):
            docs = mpr.materials.summary.search(
                material_ids=[query],
                fields=["material_id", "formula_pretty", "structure",
                        "energy_above_hull", "formation_energy_per_atom"],
            )
        else:
            # Treat as a formula; sort by energy above hull to get the most stable.
            docs = mpr.materials.summary.search(
                formula=query,
                fields=["material_id", "formula_pretty", "structure",
                        "energy_above_hull", "formation_energy_per_atom"],
            )
            docs = sorted(
                docs,
                key=lambda d: (
                    getattr(d, "energy_above_hull", None)
                    if getattr(d, "energy_above_hull", None) is not None
                    else 1e9
                ),
            )
    if not docs:
        raise StructureSourceError(f"No Materials Project entry matched '{query}'")
    if index >= len(docs):
        raise StructureSourceError(
            f"index={index} out of range; '{query}' matched {len(docs)} entries"
        )
    doc = docs[index]
    atoms = _mp_atoms_from_doc(doc)
    return StructureRecord(
        atoms=atoms,
        source="materials_project",
        ref=str(getattr(doc, "material_id", query)),
        formula=str(getattr(doc, "formula_pretty", atoms.get_chemical_formula())),
        extra={
            "energy_above_hull": _safe_float(getattr(doc, "energy_above_hull", None)),
            "formation_energy_per_atom": _safe_float(
                getattr(doc, "formation_energy_per_atom", None)
            ),
            "n_matches": len(docs),
        },
    )


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
#  Local files & built-in samples
# --------------------------------------------------------------------------- #
def read_local_structure(path: str) -> StructureRecord:
    """Read a structure from a local file (xyz/cif/vasp/pdb/...)."""
    p = Path(path).expanduser()
    if not p.exists():
        raise StructureSourceError(f"File not found: {p}")
    atoms = ase_read(str(p))
    return StructureRecord(
        atoms=atoms,
        source="local_file",
        ref=str(p.resolve()),
        formula=atoms.get_chemical_formula(),
    )


def _gan_wurtzite() -> Atoms:
    """Wurtzite GaN (P6_3mc) built from an explicit hexagonal lattice."""
    import numpy as np

    from ase.build import bulk

    # ASE has a built-in wurtzite GaN prototype in recent versions.
    try:
        return bulk("GaN", "wurtzite", a=3.19, c=5.19)
    except Exception:  # noqa: BLE001
        # Fall back to an explicit lattice + fractional basis.
        a, c = 3.19, 5.19
        cell = np.array(
            [[a, 0.0, 0.0],
             [-a / 2, a * np.sqrt(3) / 2, 0.0],
             [0.0, 0.0, c]]
        )
        # (0,0,0) Ga, (1/3,2/3,1/2) Ga, (0,0,3/8) N, (1/3,2/3,7/8) N
        frac = np.array(
            [[0, 0, 0], [1 / 3, 2 / 3, 0.5], [0, 0, 0.375], [1 / 3, 2 / 3, 0.875]]
        )
        symbols = ["Ga", "Ga", "N", "N"]
        return Atoms(symbols=symbols, scaled_positions=frac, cell=cell, pbc=True)


def _tio2_rutile() -> Atoms:
    """Rutile TiO2 (P4_2/mnm) built explicitly."""
    import numpy as np

    a, c = 4.59, 2.96
    cell = np.diag([a, a, c])
    # Ti at (0,0,0),(1/2,1/2,1/2); O at +-(u,u,0) with u~0.305 and (1/2+u,1/2-u,1/2)
    u = 0.305
    frac = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [u, u, 0.0],
            [-u, -u, 0.0],
            [0.5 + u, 0.5 - u, 0.5],
            [0.5 - u, 0.5 + u, 0.5],
        ]
    )
    symbols = ["Ti", "Ti", "O", "O", "O", "O"]
    return Atoms(symbols=symbols, scaled_positions=frac, cell=cell, pbc=True)


def _water() -> Atoms:
    from ase.build import molecule

    return molecule("H2O")


_SAMPLES = {
    "H2O": _water,
    "GaN": _gan_wurtzite,
    "Si": lambda: _bulk_sample("Si", "diamond", a=5.43),
    "Cu": lambda: _bulk_sample("Cu", "fcc", a=3.61),
    "TiO2": _tio2_rutile,
    "Pt": lambda: _bulk_sample("Pt", "fcc", a=3.92),
}


def _bulk_sample(formula: str, crystal: str, **kwargs) -> Atoms:
    from ase.build import bulk

    return bulk(formula, crystal, **kwargs)


def list_builtin_samples() -> List[str]:
    """Names of built-in sample structures (offline fallback)."""
    return sorted(_SAMPLES)


def fetch_sample(name: str) -> StructureRecord:
    """Return one of the built-in sample structures (no network needed)."""
    key = name if name in _SAMPLES else name.strip()
    if key not in _SAMPLES:
        raise StructureSourceError(
            f"Unknown sample '{name}'. Available: {list_builtin_samples()}"
        )
    try:
        atoms = _SAMPLES[key]()
    except Exception as exc:  # noqa: BLE001
        raise StructureSourceError(
            f"Failed to build sample '{key}': {type(exc).__name__}: {exc}"
        ) from exc
    return StructureRecord(
        atoms=atoms,
        source="builtin_sample",
        ref=f"sample:{key}",
        formula=atoms.get_chemical_formula(),
    )


# --------------------------------------------------------------------------- #
#  Unified fetch + caching
# --------------------------------------------------------------------------- #
_CACHE: Dict[str, StructureRecord] = {}


def fetch_structure(query: str, source: str = "materials_project", *, index: int = 0,
                    use_cache: bool = True) -> StructureRecord:
    """Fetch a structure from ``source``.

    Parameters
    ----------
    query:
        MP id / formula (for ``materials_project``), a file path (for
        ``local_file``), or a sample name (for ``sample``).
    source:
        One of ``materials_project``, ``local_file``, ``sample``.
    index:
        Selector when multiple entries match (materials_project only).
    use_cache:
        Reuse an identical prior request when possible.

    Returns
    -------
    StructureRecord
    """
    key = f"{source}::{query}::{index}"
    if use_cache and key in _CACHE:
        rec = _CACHE[key]
        # Return a defensive copy so downstream mutations don't corrupt cache.
        return StructureRecord(
            atoms=rec.atoms.copy(), source=rec.source, ref=rec.ref,
            formula=rec.formula, extra=dict(rec.extra),
        )

    if source in ("mp", "materials_project", "materialsproject"):
        rec = fetch_from_materials_project(query, index=index)
    elif source in ("file", "local", "local_file"):
        rec = read_local_structure(query)
    elif source in ("sample", "builtin"):
        rec = fetch_sample(query)
    else:
        raise StructureSourceError(
            f"Unknown source '{source}' (expected materials_project, "
            "local_file, or sample)"
        )
    _CACHE[key] = rec
    return rec


def structure_hash(atoms: Atoms) -> str:
    """Stable hash of a structure (for cache keys / provenance)."""
    payload = json.dumps(
        {
            "symbols": atoms.get_chemical_symbols(),
            "positions": atoms.get_positions().round(4).tolist(),
            "cell": atoms.cell.array.round(4).tolist(),
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def clear_cache():
    """Clear the in-memory structure cache."""
    _CACHE.clear()
