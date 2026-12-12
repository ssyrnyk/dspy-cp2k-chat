"""Finite-size corrections for charged, fully periodic cells.

With the 3D periodic Poisson solver CP2K adds a homogeneous compensating
background to a charged cell. The energy is then finite but contains the
interaction of the charge with its periodic images and the background, which
decays only as 1/L. To first order (Makov & Payne, PRB 51, 4014 (1995)):

    E(L) = E_isolated + q^2 v_M / (2 eps) + O(L^-3)

where v_M is the Madelung potential of a lattice of unit point charges in a
neutralising background, evaluated at a charge site (negative), and eps is the
dielectric constant of what surrounds the charge (1 for vacuum). The correction
added to the computed energy is therefore -q^2 v_M / (2 eps).

Assumptions, stated wherever the correction is reported:
* the extra charge is localised (a molecule, ion or defect), not spread through
  the cell as in a doped metal;
* only the monopole term; the quadrupole (1/L^3) term is left out;
* eps is a single isotropic number given by the user.
It does not depend on the atom positions, so forces are unchanged; it does
depend on the cell, so it is not applied to variable-cell runs.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

COULOMB_EV_A = 14.399645478  # e^2 / (4 pi eps0) in eV * Angstrom


def madelung_potential(cell, tol: float = 1e-12) -> float:
    """Potential (1/Angstrom) at a site of a lattice of unit charges plus a
    uniform neutralising background, excluding the site's own charge. Ewald sum.
    """
    cell = np.asarray(cell, dtype=float)
    volume = abs(np.linalg.det(cell))
    if volume < 1e-9:
        raise ValueError("cell has no volume")
    eta = math.sqrt(math.pi) / volume ** (1 / 3)   # balances real and reciprocal sums
    rcut = math.sqrt(-math.log(tol)) / eta
    gcut = 2 * eta * math.sqrt(-math.log(tol))
    recip = 2 * math.pi * np.linalg.inv(cell).T

    def lattice(vectors, cut):
        # enough repeats along each vector to cover a sphere of radius cut
        heights = abs(np.linalg.det(vectors)) / np.array(
            [np.linalg.norm(np.cross(vectors[(i + 1) % 3], vectors[(i + 2) % 3]))
             for i in range(3)])
        n = [int(math.ceil(cut / h)) + 1 for h in heights]
        idx = np.array(np.meshgrid(*[np.arange(-k, k + 1) for k in n],
                                   indexing="ij")).reshape(3, -1).T
        points = idx @ vectors
        r = np.linalg.norm(points, axis=1)
        keep = (r > 1e-12) & (r <= cut)
        return r[keep]

    r = lattice(cell, rcut)
    real = np.sum(np.array([math.erfc(eta * x) for x in r]) / r)
    g = lattice(recip, gcut)
    reciprocal = 4 * math.pi / volume * np.sum(np.exp(-g ** 2 / (4 * eta ** 2)) / g ** 2)
    self_term = -2 * eta / math.sqrt(math.pi)
    background = -math.pi / (volume * eta ** 2)
    return float(real + reciprocal + self_term + background)


def makov_payne(charge: float, cell, epsilon: float = 1.0) -> Dict:
    """First-order Makov-Payne correction, in eV, to add to the computed energy."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    v = madelung_potential(cell)
    correction = -charge ** 2 * v * COULOMB_EV_A / (2 * epsilon)
    return {
        "correction_eV": float(correction),
        "madelung_potential_per_A": v,
        "epsilon": float(epsilon),
        "method": "Makov-Payne, first order (monopole only), PRB 51, 4014 (1995)",
        "assumes": "a localised charge; quadrupole (1/L^3) term not included; "
                   "isotropic dielectric constant",
    }
