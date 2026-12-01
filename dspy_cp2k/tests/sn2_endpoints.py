"""Helper to build chemically sensible SN2 endpoints for tests/demos.

This stands in for the *human* editing step: instead of the crude side-by-side
fragment placement from ``molecule_builder.compose_reaction``, we place the
nucleophile on the backside of the carbon (opposite the leaving group) for the
reactant, and place the oxygen bonded to carbon with the methyl inverted for the
product.

In real use a person would do exactly this in ASE-GUI (see
:func:`dspy_cp2k.editor.review_frames`). Keeping it as a small, explicit
function lets us test the NEB machinery without a display.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms

from .. import molecule_builder as mb


def _methyl_iodide_parts():
    """Return (C, I, [3 H]) positions from an obabel-generated CH3I."""
    mi = mb.smiles_to_atoms("C[I]")
    syms = mi.get_chemical_symbols()
    pos = mi.get_positions()
    c = pos[syms.index("C")]
    i = pos[syms.index("I")]
    hs = [pos[k] for k, s in enumerate(syms) if s == "H"]
    return c, i, hs


def _hydroxide_parts():
    oh = mb.smiles_to_atoms("[OH-]")
    syms = oh.get_chemical_symbols()
    pos = oh.get_positions()
    o = pos[syms.index("O")]
    h = pos[syms.index("H")]
    return o, h


def sn2_reactant() -> Atoms:
    """OH- approaching the backside of CH3I (same atom order as product)."""
    c, i, hs = _methyl_iodide_parts()
    o, oh_h = _hydroxide_parts()

    # Attack axis = C -> I.
    axis = i - c
    axis = axis / np.linalg.norm(axis)

    # Nucleophile O ~3.0 A behind C (opposite I), H pointing away from C.
    o_new = c - 3.0 * axis
    oh_h_new = o_new - 0.96 * axis

    # Order: O, H(O), C, I, H, H, H  (fixed for both endpoints).
    positions = [o_new, oh_h_new, c, i, *hs]
    symbols = ["O", "H", "C", "I", "H", "H", "H"]
    return Atoms(symbols=symbols, positions=positions)


def sn2_product() -> Atoms:
    """Methanol + I- (methyl inverted, O bonded to C on the former I side)."""
    c, i, hs = _methyl_iodide_parts()
    o, oh_h = _hydroxide_parts()

    axis = i - c
    axis = axis / np.linalg.norm(axis)

    # Product: O bonded to C on the +axis side (where I used to be),
    # C-O ~1.43 A; I- pushed far out on the +axis.
    o_new = c + 1.43 * axis
    oh_h_new = o_new + 0.96 * axis
    i_new = c + 4.5 * axis

    # Methyl H's flip to the -axis side (umbrella inversion), staggered.
    perp = np.array([0.0, 1.0, 0.0])
    perp = perp - axis * np.dot(perp, axis)
    perp = perp / np.linalg.norm(perp)
    perp2 = np.cross(axis, perp)
    hs_new = []
    for k in range(3):
        phi = 2 * np.pi * k / 3 + np.pi / 6
        d = (np.cos(np.radians(110)) * axis
             + np.sin(np.radians(110)) * (np.cos(phi) * perp + np.sin(phi) * perp2))
        hs_new.append(c + 1.09 * d)

    positions = [o_new, oh_h_new, c, i_new, *hs_new]
    symbols = ["O", "H", "C", "I", "H", "H", "H"]
    return Atoms(symbols=symbols, positions=positions)


def as_payload(atoms: Atoms) -> dict:
    return {
        "symbols": atoms.get_chemical_symbols(),
        "positions": atoms.get_positions().tolist(),
        "cell": None,
        "pbc": [False, False, False],
        "formula": atoms.get_chemical_formula(),
    }
