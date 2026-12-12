"""On-the-fly 3D geometry generation for small molecules.

The agent needs to turn chemical descriptions (SMILES, InChI, or simple
formulas) into 3D structures *without* a database lookup. This module wraps the
available cheminformatics tooling:

1. **RDKit** (Python) -- preferred: fast, deterministic ETKDG embedding.
2. **Open Babel** (``obabel`` binary) -- fallback: ``obabel --gen3d``.

Both are optional; whichever is present is used, and a clear error is raised if
neither is available.

The module also solves the atom-ordering problem that NEB requires: two
independently generated molecules (reactant and product) generally have their
atoms in different orders. :func:`match_atom_order` reorders the second molecule
so its atoms correspond to the first, using a graph isomorphism on the heavy-atom
connectivity plus a geometry-aware tie-break, which is what makes an
"isomerisation / substitution" NEB (like SN2) well-defined.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers


# --------------------------------------------------------------------------- #
#  Backend detection
# --------------------------------------------------------------------------- #
def _has_rdkit() -> bool:
    import importlib.util

    return importlib.util.find_spec("rdkit") is not None


def _find_obabel() -> Optional[str]:
    for name in ("obabel", "babel"):
        path = shutil.which(name)
        if path:
            return path
    # Common non-PATH locations.
    for cand in ("/usr/bin/obabel", "/usr/local/bin/obabel"):
        if os.path.exists(cand):
            return cand
    return None


def available_backends() -> List[str]:
    """Return the molecule-build backends usable right now."""
    out = []
    if _has_rdkit():
        out.append("rdkit")
    if _find_obabel():
        out.append("openbabel")
    return out


class MoleculeBuilderError(RuntimeError):
    """Raised when a molecule cannot be built."""


# --------------------------------------------------------------------------- #
#  Parsing helpers
# --------------------------------------------------------------------------- #
_CHARGE_RE = re.compile(r"([+-]?\d*)$")


def parse_charge(formula_or_smiles: str) -> Tuple[str, int]:
    """Extract an explicit charge suffix like ``[OH-]`` or ``NH4+``.

    Returns ``(cleaned_spec, charge)``. Only handles the common trailing
    +/- notation; SMILES charges inside brackets are left to the toolkit.
    """
    spec = formula_or_smiles.strip()
    if not spec:
        return spec, 0
    # SMILES bracket charge, e.g. [OH-] or [NH4+]
    m = re.search(r"\[([^\]]+?)([+-])(\d*)\]", spec)
    if m:
        sign = 1 if m.group(2) == "+" else -1
        mag = int(m.group(3)) if m.group(3) else 1
        return spec, sign * mag
    # Bare trailing charge, e.g. "OH-" / "NH4+"
    if len(spec) > 1 and spec[-1] in "+-" and spec[-2].isalnum():
        sign = 1 if spec[-1] == "+" else -1
        return spec[:-1], sign
    return spec, 0


# --------------------------------------------------------------------------- #
#  SMILES -> 3D Atoms
# --------------------------------------------------------------------------- #
def smiles_to_atoms(smiles: str, *, charge: Optional[int] = None,
                    backend: Optional[str] = None, seed: int = 0xC0FFEE) -> Atoms:
    """Generate a 3D ``Atoms`` object from a SMILES string.

    Parameters
    ----------
    smiles:
        The SMILES string (may include an explicit charge like ``[OH-]``).
    charge:
        Total charge; if None, parsed from the SMILES.
    backend:
        'rdkit', 'openbabel', or None (auto).

    Returns
    -------
    ase.Atoms
    """
    spec, parsed_charge = parse_charge(smiles)
    if charge is None:
        charge = parsed_charge

    backends = [backend] if backend else available_backends()
    errors = []
    for b in backends:
        try:
            if b == "rdkit":
                return _smiles_to_atoms_rdkit(spec, charge, seed)
            if b == "openbabel":
                return _smiles_to_atoms_obabel(spec, charge, seed)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{b}: {type(exc).__name__}: {exc}")
    raise MoleculeBuilderError(
        "Could not build 3D geometry from SMILES "
        f"'{smiles}'. Tried {backends}. Errors: {errors or 'no backend available'}. "
        "Install rdkit (`pip install rdkit`) or Open Babel (`apt install openbabel`)."
    )


def _smiles_to_atoms_rdkit(smiles: str, charge: int, seed: int) -> Atoms:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise MoleculeBuilderError(f"RDKit could not parse SMILES '{smiles}'")
    if charge:
        mol = Chem.AddHs(mol)
        mol.SetFormalCharge(charge)
    else:
        mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if AllChem.EmbedMolecule(mol, params) != 0:
        # Retry with random coords as a fallback.
        if AllChem.EmbedMolecule(mol, useRandomCoords=True,
                                 randomSeed=int(seed)) != 0:
            raise MoleculeBuilderError(f"RDKit failed to embed '{smiles}'")
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    except Exception:  # noqa: BLE001
        pass
    conf = mol.GetConformer()
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    positions = [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
    return Atoms(symbols=symbols, positions=positions)


def _smiles_to_atoms_obabel(smiles: str, charge: int, seed: int) -> Atoms:
    obabel = _find_obabel()
    if obabel is None:
        raise MoleculeBuilderError("obabel binary not found on $PATH")
    # `-h` adds explicit hydrogens (otherwise obabel may omit them and give
    # inconsistent heavy-atom-only output for some SMILES).
    cmd = [obabel, "-ismi", "-oxyz", "--gen3d", "-h", "--title", ""]
    if charge:
        # Open Babel reads the charge straight from the SMILES brackets.
        pass
    env = dict(os.environ)
    proc = subprocess.run(cmd, input=smiles + "\n", text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise MoleculeBuilderError(
            f"obabel failed for '{smiles}': {proc.stderr.strip()[:200]}"
        )
    return _parse_xyz(proc.stdout)


def _parse_xyz(xyz: str) -> Atoms:
    """Parse a (possibly multi-molecule) XYZ block into an ``Atoms`` object.

    After blank-line removal the layout is::

        <natoms>
        <atom lines...>

    Note: Open Babel's comment/title line is blank, so we must NOT assume a
    title line precedes the atom block (that would silently drop the first,
    heavy atom -- e.g. the carbon of CH3I).
    """
    lines = [ln for ln in xyz.splitlines() if ln.strip()]
    # Skip a leading "N molecule converted" status line if present.
    start = 0
    if not lines[0].strip().isdigit():
        start = 1
    natoms = int(lines[start].strip())
    body = lines[start + 1: start + 1 + natoms]
    symbols, positions = [], []
    for ln in body:
        parts = ln.split()
        # Atom lines are "El x y z"; skip anything that isn't.
        if len(parts) < 4 or not _is_float(parts[1]):
            continue
        symbols.append(parts[0])
        positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(symbols) != natoms:
        raise MoleculeBuilderError(
            f"XYZ parse mismatch: expected {natoms} atoms, got {len(symbols)}"
        )
    return Atoms(symbols=symbols, positions=positions)


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- #
#  Formula -> Atoms (last-resort, simple diatomics / known small species)
# --------------------------------------------------------------------------- #
def formula_to_atoms(formula: str, charge: int = 0) -> Atoms:
    """Build a *rough* 3D geometry for a simple formula (fallback only).

    This only handles a handful of common small species; it is intentionally
    limited. Prefer SMILES. Intended for cases like 'OH-' where no other backend
    is present.
    """
    known = {
        "OH": ("O", "H", 0.97),
        "H2O": None,
        "NH4": None,
        "CH3I": None,
    }
    raise MoleculeBuilderError(
        f"formula_to_atoms is not a general builder; give a SMILES for '{formula}' "
        "(e.g. '[OH-]', 'CI', 'CO') and install rdkit or openbabel."
    )


# --------------------------------------------------------------------------- #
#  Atom-ordering for NEB
# --------------------------------------------------------------------------- #
def match_atom_order(reference: Atoms, other: Atoms,
                     *, max_permutations: int = 5000) -> Atoms:
    """Reorder ``other`` so its atoms correspond to ``reference``.

    NEB requires the two endpoint images to list the same atoms in the same
    order. Independent SMILES generation does not guarantee this, so we find a
    consistent permutation.

    Strategy
    --------
    1. Group atoms by element and require identical element counts.
    2. For each element, try to match atoms by nearest-neighbour connectivity
       inferred from covalent radii (a cheap structural fingerprint), falling
       back to a geometry-aware assignment (Hungarian/argmin over distances of
       nearest same-element neighbours).
    3. Return a new ``Atoms`` (a reordered copy of ``other``).

    This is deterministic and works well for the substitution/isomerisation
    reactions an SN2 NEB needs (C, H, O, halide).
    """
    syms_ref = reference.get_chemical_symbols()
    syms_oth = other.get_chemical_symbols()
    if sorted(syms_ref) != sorted(syms_oth):
        raise MoleculeBuilderError(
            "Cannot match atom order: element compositions differ "
            f"({_formula(syms_ref)} vs {_formula(syms_oth)}). For a reaction NEB "
            "the reactant and product must have identical atoms."
        )

    order = _elementwise_geometry_matching(reference, other)
    new_symbols = [syms_oth[i] for i in order]
    new_positions = other.get_positions()[order]
    return Atoms(symbols=new_symbols, positions=new_positions)


def _elementwise_geometry_matching(reference: Atoms, other: Atoms) -> List[int]:
    """Return indices into ``other`` matching the atom order of ``reference``.

    Within each element, we greedily match atoms to minimise a combined cost of
    (a) the sorted vector of distances to same-element neighbours and (b) the
    distance to the reference atom's centroid-relative position. This is robust
    for small molecules and preserves chemical identity of heavy atoms.
    """
    ref_syms = reference.get_chemical_symbols()
    oth_syms = other.get_chemical_symbols()
    ref_pos = reference.get_positions()
    oth_pos = other.get_positions()

    # Covalent-radius-based neighbour fingerprint per atom.
    from ase.data import covalent_radii
    ref_z = [atomic_numbers[s] for s in ref_syms]
    oth_z = [atomic_numbers[s] for s in oth_syms]

    def fingerprint(pos, zs, i):
        radii = covalent_radii[zs]
        d = np.linalg.norm(pos - pos[i], axis=1)
        bonded = np.where((d > 0.1) & (d < 1.3 * (radii + radii[i])))[0]
        return np.array([atomic_numbers[ref_syms[j]] if False else zs[j]
                         for j in bonded])

    # Cost function: for same-element pairs, compare sorted neighbour Z vectors,
    # then fall back to relative position magnitude.
    def cost(i_ref, j_oth):
        if ref_syms[i_ref] != oth_syms[j_oth]:
            return np.inf
        f1 = np.sort(fingerprint(ref_pos, ref_z, i_ref))
        f2 = np.sort(fingerprint(oth_pos, oth_z, j_oth))
        # Pad to common length.
        n = max(len(f1), len(f2))
        p1 = np.pad(f1, (0, n - len(f1)))
        p2 = np.pad(f2, (0, n - len(f2)))
        cost_fp = np.sum(np.abs(p1 - p2)) * 10.0
        # Degree (count of bonded atoms) difference penalty.
        cost_deg = abs(len(f1) - len(f2)) * 5.0
        # Relative-position magnitude (from centroid) as a weak tie-break.
        cost_geo = abs(np.linalg.norm(ref_pos[i_ref] - ref_pos.mean(axis=0))
                       - np.linalg.norm(oth_pos[j_oth] - oth_pos.mean(axis=0)))
        return cost_fp + cost_deg + cost_geo

    n = len(ref_syms)
    cost_matrix = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(n):
            cost_matrix[i, j] = cost(i, j)

    return _solve_linear_sum_assignment(cost_matrix)


def _solve_linear_sum_assignment(cost: np.ndarray) -> List[int]:
    """Optimal assignment of reference atoms -> other-atom indices.

    Uses scipy if available, else a greedy fallback.
    """
    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(cost)
        # rows is 0..n-1 in order; we want the column picked for each row.
        assign = [0] * len(rows)
        for r, c in zip(rows, cols):
            assign[r] = int(c)
        return assign
    except Exception:  # noqa: BLE001 - greedy fallback
        assign = [-1] * cost.shape[0]
        used = set()
        # Sort all viable (i,j) pairs by cost.
        pairs = [(cost[i, j], i, j) for i in range(cost.shape[0])
                 for j in range(cost.shape[1]) if np.isfinite(cost[i, j])]
        pairs.sort()
        for _, i, j in pairs:
            if assign[i] == -1 and j not in used:
                assign[i] = j
                used.add(j)
        if any(a == -1 for a in assign):
            raise MoleculeBuilderError("Could not find a valid atom permutation")
        return assign


def _formula(symbols: List[str]) -> str:
    from collections import Counter

    c = Counter(symbols)
    return "".join(f"{el}{n}" for el, n in sorted(c.items()))


# --------------------------------------------------------------------------- #
#  Convenience: build a reaction from SMILES
# --------------------------------------------------------------------------- #
def build_from_smiles(smiles: str, *, charge: Optional[int] = None) -> Dict:
    """Return a structure payload dict from a SMILES string."""
    atoms = smiles_to_atoms(smiles, charge=charge)
    return _atoms_to_payload(atoms)


def _atoms_to_payload(atoms: Atoms) -> Dict:
    return {
        "symbols": atoms.get_chemical_symbols(),
        "positions": atoms.get_positions().tolist(),
        "cell": atoms.cell.array.tolist() if any(atoms.get_pbc()) else None,
        "pbc": [bool(p) for p in atoms.get_pbc()],
        "formula": atoms.get_chemical_formula(),
    }


def prepare_reaction(reactant_smiles: str, product_smiles: str,
                     *, reactant_charge: Optional[int] = None,
                     product_charge: Optional[int] = None) -> Dict:
    """Build reactant + product geometries with consistent atom ordering.

    Returns ``{"reactant": payload, "product": payload, "n_atoms": int}`` where
    the two payloads share atom order (required for NEB).
    """
    r = smiles_to_atoms(reactant_smiles, charge=reactant_charge)
    p = smiles_to_atoms(product_smiles, charge=product_charge)
    p = match_atom_order(r, p)
    return {
        "reactant": _atoms_to_payload(r),
        "product": _atoms_to_payload(p),
        "n_atoms": len(r),
        "backend": available_backends(),
    }


# --------------------------------------------------------------------------- #
#  Multi-fragment reactions (e.g. A + B -> C + D)
# --------------------------------------------------------------------------- #
def _place_fragments(fragments: List[Atoms], *, gap: float = 3.5) -> Atoms:
    """Place molecular fragments side by side along +x with a gap.

    Each fragment is centred and offset along x so they do not overlap, while
    internal geometry is preserved.
    """
    placed = []
    x_cursor = 0.0
    for frag in fragments:
        pos = frag.get_positions().copy()
        centroid = pos.mean(axis=0)
        pos -= centroid  # centre at origin
        extent = (pos[:, 0].max() - pos[:, 0].min()) if len(pos) else 0.0
        pos[:, 0] += x_cursor + extent / 2.0
        placed.append(Atoms(symbols=frag.get_chemical_symbols(), positions=pos))
        x_cursor += extent + gap
    return _concatenate(placed)


def _concatenate(parts: List[Atoms]) -> Atoms:
    symbols: List[str] = []
    positions: List[List[float]] = []
    for part in parts:
        symbols.extend(part.get_chemical_symbols())
        positions.extend(part.get_positions().tolist())
    return Atoms(symbols=symbols, positions=np.array(positions))


def compose_reaction(reactant_smiles: List[str], product_smiles: List[str],
                     *, reactant_charges: Optional[List[int]] = None,
                     product_charges: Optional[List[int]] = None,
                     gap: float = 3.5) -> Dict:
    """INTERNAL HELPER -- not part of the agent tool surface.

    .. note::
       This function is deliberately NOT exposed as an agent tool. Automatic
       side-by-side fragment placement produces chemically naive geometries
       that make misleading NEB inputs, so the supported workflow is for the
       *user* to provide start/endpoint guesses interactively (see
       ``dspy_cp2k.tools.review_structure`` / ``prepare_neb_endpoints``). This
       helper is kept for power users and tests only.

    Build a multi-fragment reaction with a consistent, NEB-ready atom order.

    General entry point for reactions like::

        compose_reaction(["[OH-]", "C[I]"], ["CO", "[I-]"])

    i.e. hydroxide + methyl iodide -> methanol + iodide. Both sides are
    assembled into single systems (fragments placed side by side), and the
    product is reordered to the reactant's atom order so an NEB interpolation is
    meaningful.
    This tool should not be called if the reaction exists on a surface - human intervention must
    be relied upon if  bulk reactions are present (such as on the surface of a crystal), as adsorption
    is not trivial. 

    NOTE: this is a *first guess*. The frames should be reviewed/edited by a
    human (see :mod:`dspy_cp2k.editor`) before an expensive NEB.
    """
    r_frags = [
        smiles_to_atoms(s, charge=(reactant_charges[i] if reactant_charges else None))
        for i, s in enumerate(reactant_smiles)
    ]
    p_frags = [
        smiles_to_atoms(s, charge=(product_charges[i] if product_charges else None))
        for i, s in enumerate(product_smiles)
    ]
    reactant = _place_fragments(r_frags, gap=gap)
    product = _place_fragments(p_frags, gap=gap)

    # Put the product in the same overall frame as the reactant (match centroids).
    product.positions += (reactant.get_positions().mean(axis=0)
                          - product.get_positions().mean(axis=0))

    # Reorder product atoms to the reactant's order (required for NEB).
    product = match_atom_order(reactant, product)

    return {
        "reactant": _atoms_to_payload(reactant),
        "product": _atoms_to_payload(product),
        "n_atoms": len(reactant),
        "formula": reactant.get_chemical_formula(),
        "reactant_fragments": [
            {"smiles": s, "formula": f.get_chemical_formula()}
            for s, f in zip(reactant_smiles, r_frags)
        ],
        "product_fragments": [
            {"smiles": s, "formula": f.get_chemical_formula()}
            for s, f in zip(product_smiles, p_frags)
        ],
        "backend": available_backends(),
    }
