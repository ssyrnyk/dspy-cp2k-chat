"""Documented, conservative defaults for CP2K / xtb calculation settings.

Why this module exists
----------------------
An LLM agent asked to "prepare gold for a geometry relaxation" has to choose a
plane-wave cutoff, k-point grid, SCF settings, smearing, etc. Left to improvise,
it will invent plausible-looking numbers. This module provides curated,
*citable* recommendations so the agent can:

* look them up (``recommend_settings``),
* see the reasoning and a reference for each (``settings_notes``), and
* write them into a rendered input file along with that reasoning.

The values below are deliberately conservative "safe starting point" choices
commonly used for PBE/GTH calculations of metals and semiconductors. They are a
*sane default*, not a converged answer: every production run should still be
validated with ``converge_cutoff`` and ``converge_kpoints``. The docs and a
summary live in ``docs/CALCULATION_SETTINGS.md``; the agent is told to consult
its own toolkit knowledge first and only search online for anything not covered.
"""

from __future__ import annotations

from typing import Dict, List, Optional


# --------------------------------------------------------------------------- #
#  Element classification (metals need smearing; molecules need none)
# --------------------------------------------------------------------------- #
# d-block and f-block metals, plus the common simple metals.
_METALS = {
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe",
    "Co", "Ni", "Cu", "Zn", "Ga", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru",
    "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm",
    "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu",
}

# Elements whose GTH-PBE pseudopotentials use semi-core states and therefore
# benefit from a larger cutoff than the 600 Ry baseline.
_HARD_ELEMENTS = {"Ga", "In", "As", "Ti", "Tc", "Ru", "Rh", "W", "Re", "Os",
                  "Ir", "Pt", "Au", "Hg", "Nb", "Mo", "Ta", "Hf"}

REFERENCE_BASIS = "https://www.cp2k.org/basis_sets"
REFERENCE_POTENTIALS = "https://www.cp2k.org/pseudopotentials"
REFERENCE_CONVERGENCE = "https://manual.cp2k.org/"


def is_metal(elements: List[str]) -> bool:
    """True if any element in the system is a metal (=> smearing advisable)."""
    return any(el in _METALS for el in elements)


def is_molecular(elements: List[str], pbc: Optional[List[bool]] = None) -> bool:
    """True for a non-periodic system (a molecule in a box)."""
    if pbc is not None:
        return not any(pbc)
    return False


# --------------------------------------------------------------------------- #
#  Recommendations
# --------------------------------------------------------------------------- #
def recommend_settings(
    elements: List[str],
    *,
    pbc: Optional[List[bool]] = None,
    task: str = "energy",
    backend: str = "cp2k",
) -> Dict:
    """Return a conservative, documented set of CP2K settings for a system.

    Parameters
    ----------
    elements:
        The element symbols present in the structure.
    pbc:
        Per-axis periodicity. ``None`` is treated as fully periodic.
    task:
        One of ``"energy"``, ``"relax"``, ``"cell_relax"``, ``"neb"``. Used to
        pick RUN_TYPE and convergence targets.
    backend:
        ``"cp2k"`` (default) or ``"xtb"``. For xtb only a few knobs apply.

    Returns
    -------
    dict with the concrete settings, a human ``rationale`` list, and
    ``references`` the user (or agent) can check. Also returns ``convergence``
    guidance (which scan tool to run before trusting the numbers).
    """
    elements = [str(e) for e in elements]
    unique = sorted(set(elements))
    molecular = is_molecular(unique, pbc)
    metallic = is_metal(unique) and not molecular

    rationale: List[str] = []
    references: List[str] = [
        f"CP2K basis sets: {REFERENCE_BASIS}",
        f"CP2K pseudopotentials: {REFERENCE_POTENTIALS}",
        f"CP2K manual (input reference): {REFERENCE_CONVERGENCE}",
    ]

    if backend == "xtb":
        if not molecular:
            raise ValueError("xtb handles isolated molecules only; use cp2k")
        return {
            "backend": "xtb",
            "method": "GFN2-xTB",
            "charge": 0,
            "multiplicity": 1,
            "task": task,
            "rationale": [
                "GFN2-xTB is parameterised for equilibrium organic/molecular "
                "geometries and is a good cheap screening method.",
                "It needs no cutoff or k-point settings (it is not a "
                "plane-wave method).",
                "Use xtb only for a first look; validate production numbers "
                "with CP2K.",
            ],
            "references": ["https://xtb-docs.readthedocs.io/"],
            "convergence": {"scan_cutoff": False, "scan_kpoints": False,
                            "note": "xtb has no cutoff/k-point convergence."},
        }

    # --- plane-wave cutoff ------------------------------------------------
    cutoff = 600
    if any(el in _HARD_ELEMENTS for el in unique):
        cutoff = 800
        rationale.append(
            "One or more elements (e.g. Ga/In/transition metals) use GTH "
            f"pseudopotentials with semi-core states; raised the cutoff to "
            f"{cutoff} Ry for safety."
        )
    else:
        rationale.append(
            f"Used a {cutoff} Ry plane-wave cutoff, the CP2K-recommended "
            "baseline for DZVP-MOLOPT-SR-GTH PBE calculations of light/ "
            "main-group elements. Converge it with `run_converge_cutoff`."
        )

    # --- k-points ---------------------------------------------------------
    if molecular:
        kpoints = None
        rationale.append(
            "Non-periodic (molecular) system: k-point sampling is not "
            "applicable (Gamma point only)."
        )
    elif metallic:
        kpoints = [4, 4, 4]
        rationale.append(
            "System contains a metal, so a reasonably dense Monkhorst-Pack "
            "grid (4x4x4) is used together with electronic smearing to help "
            "SCF convergence. Converge it with `run_converge_kpoints`."
        )
    else:
        kpoints = [2, 2, 2]
        rationale.append(
            "Semiconductor/insulator: a modest 2x2x2 Monkhorst-Pack grid is a "
            "safe starting point. Converge it with `run_converge_kpoints`."
        )

    # --- smearing ---------------------------------------------------------
    smearing = None
    if metallic:
        smearing = {"type": "FERMI_DIRAC", "electronic_temperature": 300.0}
        rationale.append(
            "Fermi-Dirac smearing at 300 K stabilises SCF convergence for "
            "metallic systems and is standard practice for slab/metal "
            "surface calculations."
        )

    # --- SCF --------------------------------------------------------------
    settings = {
        "backend": "cp2k",
        "functional": "PBE",
        "basis_set": "DZVP-MOLOPT-SR-GTH",
        "potential": "GTH-PBE",
        "cutoff_Ry": cutoff,
        "rel_cutoff_Ry": 60,
        "ngrids": 4,
        "kpoints": kpoints,
        "smearing": smearing,
        "charge": 0,
        "multiplicity": 1,
        "scf_eps": 1e-7,
        "scf_max_iter": 100,
        "task": task,
    }
    if task in ("relax", "cell_relax"):
        rationale.append(
            "For geometry/cell relaxation the same electronic settings are "
            "reused at every ionic step; tighten EPS_SCF if forces look noisy."
        )

    convergence = {
        "scan_cutoff": True,
        "scan_kpoints": (not molecular),
        "note": (
            "Treat these as starting points. Run run_converge_cutoff and "
            "run_converge_kpoints (e.g. to <10 meV/atom) before production."
        ),
    }
    return {
        **settings,
        "rationale": rationale,
        "references": references,
        "convergence": convergence,
    }


def settings_notes() -> str:
    """A short human-readable explanation of the default policy (for prompts)."""
    return (
        "Default CP2K policy: PBE functional, DZVP-MOLOPT-SR-GTH basis, "
        "GTH-PBE pseudopotentials. Plane-wave cutoff 600 Ry (800 Ry if Ga/In/"
        "transition metals present). k-points: Gamma for molecules, 2x2x2 for "
        "semiconductors, 4x4x4 + Fermi-Dirac smearing (300 K) for metals. "
        "SCF EPS_SCF 1e-7. These are safe starting points, NOT converged "
        "values; always confirm with the converge_* tools before production. "
        "If a system needs something not covered here (DFT+U, hybrid "
        "functionals, dispersion settings beyond D3, spin states), look it up "
        "in the CP2K manual rather than guessing."
    )
