"""Walking the user through every setting, one at a time.

A :class:`Draft` is the fixed list of settings a calculation needs. The agent
fills them in order; each is validated, shown to the user on its own, and only
an explicit yes settles it. Nothing can be skipped, and changing an earlier
setting reopens the ones that depend on it.
"""

from __future__ import annotations

import math
import re
import sys
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from . import cp2k_library as library
from .calculator import CP2KCalculator
from .config import get_config
from .plans import _XC, DISPERSIONS, TASKS, _check_snippet, _d3

# What each setting's value looks like; returned to the agent.
VALUE_FORMAT = {
    "engine": ('{"name": "cp2k" | "cp2k-tb" | "xtb" | "mock"}  (must be the '
               "draft's backend)"),
    "geometry": "{}  (the structure itself; describe what you see)",
    "boundary": '{"box": [Lx, Ly, Lz]} in A for a molecule; {} if periodic',
    "functional": '{"name": "PBE"}  (add "xc": raw &XC contents if not built in)',
    "dispersion": '{"name": "none" | "D3" | "D3BJ"}',
    "kind": '{"basis": ..., "potential": ..., "potential_file": ...}',
    "cutoff": '{"cutoff": Ry, "rel_cutoff": Ry}',
    "spin": '{"charge": 0, "multiplicity": 1, "spin_polarized": false}',
    "electrostatics": ('{"model": ...} -- see facts for the models allowed here; '
                       'charged bulk adds "correction": "none" | "makov_payne" and '
                       '"epsilon"; "electrode" adds "electrode_gap_A" and '
                       '"electrode_potential_V"'),
    "kpoints": '{"grid": [1, 1, 1]}',
    "smearing": '{"temperature": K}  (0 for none)',
    "scf": '{"eps_scf": 1e-7, "max_scf": 100}',
    "method": '{"name": ...}',
    "optimization": ('{"optimizer": "BFGS" | "FIRE", "fmax": eV/A, "max_steps": n, '
                     '"freeze_indices": [...]}'),
    "neb": '{"nimages": moving images}',
    "scan": '{"values": [...]}',
    "extra": '{}  (none) or {"dft" | "scf" | "properties" | "kind:El": raw input}',
}
# Settings that follow from others must be looked at again when those change.
DEPENDS = {
    "functional": ("dispersion", "kind", "cutoff", "spin", "extra"),
    "kind": ("cutoff", "spin"),
    "spin": ("electrostatics",),
    "smearing": ("scf",),
}


# Passages of the xtb manual handed to the agent with each setting of an xtb
# draft, always the same: (ref, first words of the passage).
XTB_CONTEXT = {
    "engine": [("xtb:man_xtb.txt", "The xtb(1) program performs"),
               ("xtb:basics.txt", "Periodic GFN1-xTB and GFN2-xTB calculations")],
    "method": [("xtb:sp.txt", "GFN2-xTB is the default parametrization"),
               ("xtb:man_xtb.txt", "--gfn INT"),
               ("xtb:basics.txt", "the xTB methods can repair a lot")],
    "spin": [("xtb:man_xtb.txt", "-c, --chrg INT"),
             ("xtb:man_xtb.txt", "-u, --uhf INT"),
             ("xtb:sp.txt", "The molecular charge or number of unpaired electrons")],
}


_GUIDE = "guide:methods/dft/electrostatics/index.txt"
# Passages of the CP2K manual handed over with the electrostatics setting.
ELECTROSTATICS_CONTEXT = {
    "bulk": [(_GUIDE, "The electrostatic energy of a non-neutral periodic cell"),
             (_GUIDE, "Increasing the cell volume reduces the background density")],
    "slab": [("input:FORCE_EVAL/DFT/SURFACE_DIPOLE_CORRECTION",
              "For slab calculations with asymmetric geometries"),
             (_GUIDE, "An isolated 0D solver can give a finite energy"),
             (_GUIDE, "Implicit solvent, planar countercharges")],
}


def passage(text: str, start: str, max_lines: int = 6) -> str:
    """The paragraph of ``text`` that begins at the line containing ``start``."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if start in line:
            out = [line[line.index(start):]]
            for nxt in lines[i + 1:i + max_lines]:
                if not nxt.strip():
                    break
                out.append(nxt.strip())
            return " ".join(x.strip() for x in out)
    return ""


class ChoiceError(ValueError):
    """The agent's proposal for a setting cannot be shown to the user."""


@dataclass
class Choice:
    value: Dict[str, Any]
    reason: str
    source: str
    quote: str = ""
    answer: str = ""       # reply to the user's last question, if any


# Density extends about this far beyond the nuclei (A).
MARGIN = 3.0
# CP2K aborts the dipole correction unless the planar-averaged density drops
# below 1e-5 a.u. somewhere in the vacuum; 12 A was too little for a Cu slab in
# a test, 16 A was enough.
DIPOLE_VACUUM = 15.0


@dataclass
class Draft:
    title: str
    task: str
    backend: str
    structure_id: str
    atoms: Any
    final_structure_id: str = ""
    id: str = field(default_factory=lambda: "draft-" + uuid.uuid4().hex[:6])
    accepted: Dict[str, Choice] = field(default_factory=dict)
    docs: Any = None    # for the fixed xtb manual passages

    def __post_init__(self):
        if self.task not in TASKS:
            raise ChoiceError(f"task must be one of {TASKS}")
        if self.backend not in ("cp2k", "cp2k-tb", "xtb", "mock"):
            raise ChoiceError("backend must be 'cp2k', 'cp2k-tb', 'xtb' or 'mock'")
        if self.backend == "cp2k-tb" and self.task in ("neb", "converge_cutoff",
                                                       "optimize_cell"):
            raise ChoiceError(f"cp2k-tb is not set up for {self.task} here")
        if self.backend == "xtb" and any(self.atoms.get_pbc()):
            raise ChoiceError("xtb handles isolated molecules only; use cp2k")
        if self.task == "neb" and not self.final_structure_id:
            raise ChoiceError("a neb needs final_structure_id")

    @property
    def elements(self) -> List[str]:
        return sorted(set(self.atoms.get_chemical_symbols()))

    @property
    def sequence(self) -> List[str]:
        periodic = any(self.atoms.get_pbc())
        steps = ["engine", "geometry"]
        if self.backend == "cp2k":
            steps += (["boundary"] if not periodic else []) + ["functional",
                                                               "dispersion"]
            steps += [f"kind:{el}" for el in self.elements]
            steps += ["cutoff", "spin"] + (["electrostatics"] if periodic else [])
            if periodic and self.task != "converge_kpoints":
                steps.append("kpoints")
            if periodic:
                steps.append("smearing")
            steps.append("scf")
        else:
            steps += (["method"] if self.backend in ("xtb", "cp2k-tb") else [])
            steps += ["spin"]
            if self.backend == "cp2k-tb" and periodic:
                if self.task != "converge_kpoints":
                    steps.append("kpoints")
                steps.append("smearing")
        if self.task in ("optimize_geometry", "optimize_cell", "neb"):
            steps.append("optimization")
        if self.task == "neb":
            steps.append("neb")
        if self.task.startswith("converge"):
            steps.append("scan")
        if self.backend == "cp2k":
            steps.append("extra")
        return steps

    def next(self) -> Optional[str]:
        return next((s for s in self.sequence if s not in self.accepted), None)

    @staticmethod
    def format_of(setting: str) -> str:
        return VALUE_FORMAT["kind" if setting.startswith("kind:") else setting]

    # ------------------------------------------------------------------ #
    def boundary_text(self) -> str:
        n = int(sum(bool(p) for p in self.atoms.get_pbc()))
        return {
            0: "isolated molecule; non-periodic Poisson solver (MT) in an automatic box",
            1: "periodic along one axis: NOT SUPPORTED",
            2: "slab; if neutral, periodic cell with surface-dipole correction, "
               "if charged, 2D Poisson solver",
            3: "periodic in all three directions",
        }[n]

    def is_molecule(self) -> bool:
        return not any(self.atoms.get_pbc())

    def extent(self) -> List[float]:
        pos = self.atoms.positions
        return [float(x) for x in pos.max(axis=0) - pos.min(axis=0)]

    def minimum_box(self) -> List[float]:
        """Smallest box the MT solver can use: twice the density's extent."""
        return [2 * (x + 2 * MARGIN) for x in self.extent()]

    def cell_atoms(self):
        """The atoms with the accepted box, if this is a molecule."""
        atoms = self.atoms.copy()
        if self.is_molecule() and "boundary" in self.accepted:
            atoms.set_cell(self.accepted["boundary"].value["box"])
        return atoms

    def facts(self, setting: str) -> List[str]:
        """What is known about a setting; given to the agent and checkable."""
        a = self.atoms
        fmt = lambda xs: " x ".join(f"{x:.2f}" for x in xs)  # noqa: E731
        out: List[str] = []
        if setting == "boundary" and self.backend == "cp2k":
            if self.is_molecule():
                span, low = self.extent(), self.minimum_box()
                out = [f"nuclei span {fmt(span)} A",
                       f"smallest allowed box: {fmt(low)} A",
                       f"rule, per axis: box >= 2 x (span + {2 * MARGIN:g} A); "
                       f"for x: 2 x ({span[0]:.2f} + {2 * MARGIN:g}) = {low[0]:.2f} A. "
                       f"Why: the density reaches about {MARGIN:g} A beyond the "
                       "outermost nuclei on each side, and MT needs it to fill at "
                       "most half the box",
                       "solver: MT (Martyna-Tuckerman), a non-periodic Poisson "
                       "solver. It is not the wavelet solver. The molecule has no "
                       "periodic images, so a bigger box does not reduce any image "
                       "interaction; it only gives the density tails more room.",
                       "only the box can be chosen; the solver cannot. Atoms are "
                       "centred in the box. If the molecule outgrows the box during "
                       "a relaxation it is enlarged.",
                       "cost and memory grow with the box volume"]
            else:
                out = ["cell " + " ".join(f"{x:.3f}" for x in a.cell.cellpar()),
                       "taken from the structure; not a choice here"]
        elif setting == "engine":
            out = [f"this draft uses '{self.backend}'. To use another engine, call "
                   "start_draft again with that backend.",
                   "cp2k: DFT (Gaussian and plane waves). Any system, molecule, "
                   "slab or crystal. The settings that follow (functional, basis, "
                   "cutoff, ...) decide accuracy and cost.",
                   f"xtb: semi-empirical tight binding "
                   f"({get_config().default_xtb_method}). Isolated molecules only, "
                   "no periodic systems. Much cheaper than DFT; only the method, "
                   "spin and optimizer are chosen.",
                   "cp2k-tb: semi-empirical tight binding (GFN2-, GFN1- or "
                   "IPEA1-xTB) run inside CP2K through tblite. Molecules, slabs "
                   "and crystals (neutral periodic cells only), with k-points. "
                   "Hundreds of atoms in minutes; good for starting geometries "
                   "and screening, not for final energies. Choices: method, "
                   "spin, k-points, electronic temperature, optimizer.",
                   "mock: synthetic numbers for rehearsing a workflow; physically "
                   "meaningless"]
            if any(a.get_pbc()):
                out.append("this structure is periodic, so xtb is not possible")
        elif setting == "geometry":
            out = [f"{len(a)} atoms, nuclei span {fmt(self.extent())} A"]
        elif setting == "cutoff":
            out = [f"largest basis exponent {self._max_exponent():.2f}",
                   "CUTOFF is the plane-wave cutoff of the finest grid; REL_CUTOFF "
                   "decides which grid level each Gaussian product goes on. The "
                   "sharpest products always end up on the finest grid; that is "
                   "normal, not an error. The docs judge a cutoff by whether the "
                   "energy has converged with respect to it (task converge_cutoff)."]
            out += [f"cutoff {c} Ry: about {self.grid_mb(c):.0f} MB per grid"
                    for c in (300, 400, 600, 800)]
        elif setting == "spin" and self.backend == "cp2k":
            out = [f"{self._electrons()} valence electrons when neutral"]
        elif setting == "spin" and self.backend in ("xtb", "cp2k-tb"):
            out = [f"{self._electrons()} electrons when neutral (all electrons; "
                   "xtb treats only the valence ones, which has the same parity)"]
        elif setting == "method" and self.backend == "cp2k-tb":
            out = ["engine: CP2K's xTB, through the tblite library (XTB/GFN_TYPE "
                   "TBLITE). The CP2K manual describes it: search with kind "
                   "'guide' or 'input' (XTB, TBLITE)",
                   "methods: GFN2 (tblite's default; multipole electrostatics, D4 "
                   "dispersion), GFN1 (monopole electrostatics, D3), IPEA1 (GFN1 "
                   "reparametrised for ionisation potentials and electron "
                   "affinities)",
                   "periodic cells are treated as 3D periodic: a slab keeps its "
                   "vacuum and gets no dipole correction",
                   "measured here: on a bare GaN m-plane slab with ibuprofen (97 "
                   "atoms), GFN2's charge iterations failed to converge at some "
                   "ordinary geometries (with 300 K or 1000 K smearing, smaller "
                   "damping, a fresh guess, or CP2K's own mixer), while GFN1 "
                   "converged in about 40 iterations at the same geometry. For "
                   "bare semiconductor or metal surfaces, propose GFN1; GFN2 is "
                   "usually the more accurate method for molecules"]
        elif setting == "method":
            out = [f"engine: the standalone xtb program, not the xTB inside CP2K. "
                   "The CP2K manual's xTB pages do not describe it; its own manual "
                   "is searchable with kind 'xtb'.",
                   f"only {get_config().default_xtb_method} can be chosen here "
                   "(set in the configuration); there is no other option to offer"]
        elif setting == "smearing" and self.backend == "cp2k-tb":
            out = ["electronic temperature (Fermi smearing) in K; tblite's own "
                   "default is 300 K. 0 turns it off.",
                   "measured here (ibuprofen on a bare GaN m-plane slab, 97 atoms): "
                   "with GFN2 the charge iterations failed at 300 K and, a few "
                   "geometry steps later, also at 1000 K; with GFN1 they converged "
                   "at 300 K. Raising the temperature is not a reliable fix; the "
                   "method choice mattered more",
                   "with smearing the reported energy is a free energy; 1000 K "
                   "(kT = 0.086 eV) is fine for finding a geometry, less so for "
                   "comparing energies with runs at another temperature",
                   "cell lengths " + fmt(a.cell.lengths()) + " A"]
        elif setting == "optimization" and self.backend == "xtb":
            out = ["the optimizer runs in ASE, calling xtb for energies and forces "
                   "(xtb --grad); xtb's own optimizer (xtb --opt, ANCopt) is not "
                   "used, so the xtb manual's optimization page does not apply",
                   "BFGS: quasi-Newton, builds an approximate Hessian; few steps "
                   "near a minimum",
                   "FIRE: damped dynamics, no Hessian; more steps but tolerant of "
                   "rough starting geometries",
                   "if BFGS fails numerically, the run restarts with FIRE and says "
                   "so in its warnings"]
        elif setting == "electrostatics":
            out = self._electrostatics_facts()
        elif setting in ("kpoints", "smearing"):
            out = ["cell lengths " + fmt(a.cell.lengths()) + " A"]
        elif setting == "scf":
            out = ["OT minimizer, preconditioner FULL_KINETIC, outer SCF up to 50 "
                   "cycles" if not self._diagonalizes() else
                   "diagonalization with Broyden mixing (k-points or smearing)",
                   "EPS_DEFAULT 1e-12"]
        elif setting == "optimization":
            out = ["the optimizer runs in ASE; CP2K only gives energies and forces",
                   "BFGS: quasi-Newton, builds an approximate Hessian; few steps "
                   "near a minimum",
                   "FIRE: damped dynamics, no Hessian; more steps but tolerant of "
                   "rough starting geometries"]
            if self.task == "optimize_geometry":
                out.append("if BFGS fails numerically, the run restarts with FIRE "
                           "and says so in its warnings")
        if self.backend == "xtb" and self.docs is not None:
            for ref, start in XTB_CONTEXT.get(setting, []):
                text = passage(self.docs.read(ref, max_chars=10 ** 6)["text"]
                               if self.docs.exists(ref) else "", start)
                if text:
                    out.append(f"xtb manual ({ref}): {text}")
        return out

    def vacuum(self) -> float:
        """Empty space along z between the slab and its periodic image."""
        z = self.atoms.positions[:, 2]
        return float(self.atoms.cell[2, 2] - (z.max() - z.min()))

    def charge(self) -> int:
        spin = self.accepted.get("spin")
        return int(spin.value["charge"]) if spin else 0

    def is_slab(self) -> bool:
        return int(sum(bool(p) for p in self.atoms.get_pbc())) == 2

    def _electrostatics_facts(self) -> List[str]:
        q = self.charge()
        out = [f"net charge {q:+d} (from the spin setting)"]
        if self.is_slab():
            out.append(f"slab: periodic in-plane, {self.vacuum():.1f} A of vacuum "
                       "along z between the slab and its periodic image")
            if q == 0:
                out += ["models: 'dipole_correction' (3D cell plus a step in the "
                        "potential in the vacuum that cancels the slab's dipole; "
                        "right for asymmetric slabs, e.g. an adsorbate on one side), "
                        "'none' (plain 3D periodic; fine for a symmetric slab, "
                        "wrong for an asymmetric one: a spurious field crosses the "
                        "vacuum), 'analytic' (a 2D Poisson solver; no images "
                        "along z), 'electrode' (a grounded plate above the slab: a "
                        "different physical system, a capacitor)",
                        "never combine the dipole correction with a 2D solver: "
                        "both remove the same field",
                        f"the dipole correction needs at least {DIPOLE_VACUUM:g} A "
                        "of vacuum: CP2K stops if the density has not died away "
                        "(below 1e-5 a.u.) somewhere in the vacuum"]
            else:
                out += ["a charged slab has no vacuum-independent energy without "
                        "a countercharge; the only model offered is 'electrode': "
                        "a grounded plate electrode_gap_A above the top layer "
                        "holds the countercharge, like one plate of a capacitor. "
                        "The energy then depends on that gap, which is part of "
                        "the physical model the user chooses",
                        "the electrode needs a rectangular in-plane cell and at "
                        "least 2 A of vacuum between the plate and the slab on "
                        "both sides"]
        else:
            out.append("bulk: periodic in all directions; periodic Poisson solver")
            if q == 0:
                out.append("neutral: nothing to choose; value {}")
            else:
                out += ["charged: CP2K adds a homogeneous compensating background. "
                        "The energy then has a finite-size error of order "
                        "q^2/(2 eps L) from the charge's periodic images",
                        "correction: 'none', or 'makov_payne' -- the first-order "
                        "Makov-Payne correction -q^2 v_M/(2 eps) computed for "
                        "this cell, added to reported energies. It assumes a "
                        "localised charge (molecule, ion, defect) and needs "
                        "'epsilon', the dielectric constant around the charge "
                        "(1 for a molecule in vacuum, the bulk value for a defect "
                        "in a solid). It leaves forces unchanged and cannot be "
                        "used for a variable-cell run",
                        "the systematic alternative is to repeat the calculation "
                        "in larger cells and extrapolate"]
                if self.task == "optimize_cell":
                    out.append("this is a variable-cell run: only 'none' is allowed")
        if self.docs is not None:
            key = "slab" if self.is_slab() else "bulk"
            for ref, start in ELECTROSTATICS_CONTEXT[key]:
                text = passage(self.docs.read(ref, max_chars=10 ** 6)["text"]
                               if self.docs.exists(ref) else "", start, max_lines=8)
                if text:
                    out.append(f"CP2K manual ({ref}): {text}")
        return out

    def _check_electrostatics(self, value: Dict[str, Any]) -> None:
        q = self.charge()
        model = value.get("model")
        if self.is_slab():
            allowed = (("dipole_correction", "none", "analytic", "electrode")
                       if q == 0 else ("electrode",))
            if model not in allowed:
                raise ChoiceError(f"for this slab (charge {q:+d}) model must be one "
                                  f"of {list(allowed)}")
            if model == "electrode":
                gap = float(value.get("electrode_gap_A", 0))
                value["electrode_gap_A"] = gap
                value["electrode_potential_V"] = float(value.get(
                    "electrode_potential_V", 0.0))
                cell = self.atoms.cell.array
                if abs(cell[0, 1]) > 1e-6 or abs(cell[1, 0]) > 1e-6:
                    raise ChoiceError("the electrode needs a rectangular in-plane "
                                      "cell; rebuild the slab with an orthogonal "
                                      "cell")
                z = self.atoms.positions[:, 2]
                space = cell[2, 2] - (z.max() - z.min())
                if gap < 2.0 or space - gap < 2.0:
                    raise ChoiceError(
                        f"electrode_gap_A must be at least 2 A and leave 2 A below "
                        f"the slab's periodic image; the vacuum is {space:.1f} A")
            elif set(value) - {"model"}:
                raise ChoiceError(f"'{model}' takes no other options")
            if model == "dipole_correction" and self.vacuum() < DIPOLE_VACUUM:
                raise ChoiceError(
                    f"the dipole correction needs at least {DIPOLE_VACUUM:g} A of "
                    f"vacuum; this slab has {self.vacuum():.1f} A. CP2K stops if "
                    "the density has not died away in the vacuum. Rebuild the slab "
                    "with more vacuum")
            return
        if q == 0:
            if model not in (None, "background") or set(value) - {"model"}:
                raise ChoiceError("a neutral bulk cell has nothing to choose; give {}")
            value.clear()
            return
        if model not in (None, "background"):
            raise ChoiceError("a charged bulk cell uses model 'background'")
        value["model"] = "background"
        corr = value.get("correction", "none")
        if corr not in ("none", "makov_payne"):
            raise ChoiceError("correction must be 'none' or 'makov_payne'")
        value["correction"] = corr
        if corr == "makov_payne":
            if self.task == "optimize_cell":
                raise ChoiceError("the Makov-Payne correction depends on the cell, "
                                  "so it cannot be used in a variable-cell run")
            eps = float(value.get("epsilon", 0))
            if eps < 1:
                raise ChoiceError("give 'epsilon' >= 1, the dielectric constant "
                                  "around the charge (1 = vacuum)")
            value["epsilon"] = eps
        elif "epsilon" in value:
            raise ChoiceError("'epsilon' is only used with correction 'makov_payne'")

    def _diagonalizes(self) -> bool:
        k = self.accepted.get("kpoints")
        t = self.accepted.get("smearing")
        return bool((k and max(k.value["grid"]) > 1)
                    or (t and float(t.value["temperature"]) > 0))

    def grid_mb(self, cutoff: float) -> float:
        """Approximate size of one finest real-space grid, in MB."""
        spacing = math.pi / math.sqrt(float(cutoff)) * 0.529177
        volume = abs(self.cell_atoms().get_volume())
        return volume / spacing ** 3 * 8 / 1e6

    def preview(self) -> str:
        """The CP2K input as it stands; open settings are marked."""
        if self.backend != "cp2k":
            raise ChoiceError(f"{self.backend} has no CP2K input")
        todo = lambda s: f"<NOT DECIDED: {s}>"  # noqa: E731
        v = {k: c.value for k, c in self.accepted.items()}
        kw: Dict[str, Any] = {
            "xc_section": todo("functional"), "kindsection": todo("kinds"),
            "cutoff": todo("cutoff"), "rel_cutoff": todo("cutoff"),
            "eps_scf": todo("scf"), "max_scf": todo("scf"), "uks": todo("spin"),
            "basis_set_file_name": todo("kinds")}
        if "functional" in v:
            kw["xc_section"] = v["functional"].get("xc") or (
                _XC[v["functional"]["name"].upper()] + (
                    _d3(v["functional"]["name"], v["dispersion"]["name"])
                    if "dispersion" in v else "\n      " + todo("dispersion")))
        if all(f"kind:{el}" in v for el in self.elements):
            kw["kindsection"] = "".join(
                f"\n    &KIND {el}\n      BASIS_SET {v[f'kind:{el}']['basis']}\n"
                f"      POTENTIAL {v[f'kind:{el}']['potential']}\n    &END KIND"
                for el in self.elements)
        for key in ("cutoff", "rel_cutoff"):
            if "cutoff" in v:
                kw[key] = v["cutoff"][key]
        if "scf" in v:
            kw.update(eps_scf=v["scf"]["eps_scf"], max_scf=v["scf"]["max_scf"])
        if "spin" in v:
            kw["uks"] = ".TRUE." if v["spin"]["spin_polarized"] else ".FALSE."
        spin = v.get("spin", {})
        atoms = self.cell_atoms()
        calc = CP2KCalculator(atoms, charge=int(spin.get("charge", 0)),
                              multiplicity=int(spin.get("multiplicity", 1)),
                              keep_scratch=False, **kw)
        try:
            calc.write_input(atoms)
            with open(f"{calc._wkdir}/cp2k.inp") as fh:
                return fh.read()
        finally:
            calc.cleanup()

    def describe(self, setting: str, value: Dict[str, Any]) -> List[str]:
        """What the user sees as the value: facts from here, not from the agent."""
        a = self.atoms
        if setting == "geometry":
            out = [f"{a.get_chemical_formula()}, {len(a)} atoms, "
                   f"pbc={[bool(p) for p in a.get_pbc()]}"]
            if any(a.get_pbc()):
                out.append("cell " + " ".join(f"{x:.3f}" for x in a.cell.cellpar()))
            if len(a) <= 12:
                out += [f"{x.symbol:<2} {x.x:10.4f} {x.y:10.4f} {x.z:10.4f}" for x in a]
                d = a.get_all_distances(mic=bool(any(a.get_pbc())))
                out += [f"{a[i].symbol}{i}-{a[j].symbol}{j}: {d[i, j]:.3f} A"
                        for i in range(len(a)) for j in range(i + 1, len(a))
                        if d[i, j] < 2.5]
            return out
        if setting == "boundary":
            out = [self.boundary_text()]
            if self.is_molecule() and value:
                box = [float(x) for x in value["box"]]
                fmt = lambda xs: " x ".join(f"{x:.2f}" for x in xs)  # noqa: E731
                out += [f"box       {fmt(box)} A",
                        f"smallest  {fmt(self.minimum_box())} A for this molecule",
                        "vacuum    " + fmt((b - e) / 2 for b, e in
                                           zip(box, self.extent()))
                        + " A on each side of the nuclei"]
            elif not self.is_molecule():
                out += self.facts("boundary")[:1]
            return out
        if setting.startswith("kind:"):
            b, p, _, warns = self._kind(setting, value)
            return [f"basis     {value['basis']}  ({b.file}: {b.shells}, "
                    f"{b.nfunctions} functions per atom)",
                    f"potential {value['potential']}  ({p.file}: {p.q} valence "
                    "electrons)"] + [f"! {w}" for w in warns]
        if setting == "cutoff":
            return [f"CUTOFF {value['cutoff']:g} Ry, REL_CUTOFF {value['rel_cutoff']:g} Ry",
                    f"sharpest basis exponent {self._max_exponent():.2f}",
                    f"about {self.grid_mb(value['cutoff']):.0f} MB per grid",
                    "not checked: whether the energy is converged at this cutoff"]
        if setting == "electrostatics":
            return self._describe_electrostatics(value)
        if setting == "spin" and self.backend in ("cp2k", "xtb", "cp2k-tb"):
            kind = "valence electrons" if self.backend == "cp2k" else "electrons"
            return [f"{k} = {v}" for k, v in value.items()] + [
                f"{kind}: {self._electrons() - int(value['charge'])}"]
        if not value:
            return ["none"]
        out = []
        for k, v in value.items():
            text = str(v)
            out += ([f"{k}:"] + [f"  | {ln}" for ln in text.splitlines()]
                    if "\n" in text else [f"{k} = {text}"])
        return out

    def _describe_electrostatics(self, value: Dict[str, Any]) -> List[str]:
        q = self.charge()
        model = value.get("model")
        if self.is_slab():
            text = {
                "dipole_correction": "3D periodic cell + surface-dipole correction "
                                     "along z",
                "none": "plain 3D periodic, no dipole correction",
                "analytic": "2D Poisson solver (ANALYTIC), periodic in x and y",
                "electrode": (f"grounded planar electrode "
                              f"{value.get('electrode_gap_A', 0):g} A above the "
                              f"top layer at {value.get('electrode_potential_V', 0):g} "
                              "V (implicit solver); it holds the countercharge"),
            }[model]
            return [f"slab, net charge {q:+d}", text]
        if q == 0:
            return ["bulk, neutral: 3D periodic solver; nothing to choose"]
        out = [f"bulk, net charge {q:+d}: 3D periodic solver with a compensating "
               "background"]
        if value.get("correction") == "makov_payne":
            from .charge_corrections import makov_payne
            mp = makov_payne(q, self.atoms.cell.array, value["epsilon"])
            out.append(f"Makov-Payne correction for this cell: "
                       f"{mp['correction_eV']:+.3f} eV (epsilon "
                       f"{value['epsilon']:g}), added to reported energies")
        else:
            out.append("! no finite-size correction: energies include the "
                       "interaction with the charge's periodic images")
        return out

    def _kind(self, setting, value):
        el = setting[5:]
        return library.check_kind(
            el, str(value.get("basis", "")), str(value.get("potential", "")),
            str(value.get("potential_file", "")),
            self.accepted["functional"].value["name"])

    def _electrons(self) -> int:
        if self.backend != "cp2k":
            return int(sum(self.atoms.get_atomic_numbers()))
        symbols = self.atoms.get_chemical_symbols()
        return sum(self._kind(f"kind:{el}", self.accepted[f"kind:{el}"].value)[1].q
                   * symbols.count(el) for el in self.elements)

    def _max_exponent(self) -> float:
        return max(self._kind(f"kind:{el}", self.accepted[f"kind:{el}"].value)[0]
                   .max_exponent for el in self.elements)

    def check(self, setting: str, value: Dict[str, Any]) -> None:
        """Raise :class:`ChoiceError` if the value cannot be right."""
        if setting not in self.sequence:
            raise ChoiceError(f"'{setting}' is not part of this draft: {self.sequence}")
        pending = self.next()
        if setting not in self.accepted and setting != pending:
            raise ChoiceError(f"present '{pending}' before '{setting}'")
        fmt = f"value must look like {self.format_of(setting)}"
        try:
            if setting == "engine":
                if str(value.get("name", "")).lower() != self.backend:
                    raise ChoiceError(
                        f"this draft uses '{self.backend}'; to propose another "
                        "engine, call start_draft again with that backend")
                value["name"] = self.backend
            elif setting in ("geometry", "boundary"):
                if setting == "geometry" or not self.is_molecule():
                    value.clear()  # nothing to choose; ignore what was sent
                if setting == "boundary" and "NOT SUPPORTED" in self.boundary_text():
                    raise ChoiceError(self.boundary_text())
                if setting == "boundary" and self.is_molecule():
                    if set(value) != {"box"}:
                        raise ChoiceError(f"only the box can be chosen; {fmt}")
                    box = [float(x) for x in value["box"]]
                    if len(box) != 3:
                        raise ChoiceError(fmt)
                    if any(b < m for b, m in zip(box, self.minimum_box())):
                        raise ChoiceError("; ".join(self.facts("boundary")[:3]))
                    value["box"] = box
            elif setting == "functional":
                if value["name"].upper() not in _XC and not value.get("xc"):
                    raise ChoiceError(f"built in: {', '.join(_XC)}; otherwise give 'xc'")
                errs = _check_snippet("xc", value.get("xc", ""))
                if errs:
                    raise ChoiceError("; ".join(errs))
            elif setting == "dispersion":
                if value["name"] not in DISPERSIONS:
                    raise ChoiceError(fmt)
                if self.accepted["functional"].value.get("xc") and value["name"] != "none":
                    raise ChoiceError("put dispersion in the raw xc input and use 'none'")
            elif setting.startswith("kind:"):
                errs = self._kind(setting, value)[2]
                if errs:
                    raise ChoiceError("; ".join(errs))
            elif setting == "cutoff":
                if min(float(value["cutoff"]), float(value["rel_cutoff"])) <= 0:
                    raise ChoiceError(fmt)
            elif setting == "spin":
                charge, mult = int(value["charge"]), int(value["multiplicity"])
                value.setdefault("spin_polarized", mult != 1)
                if mult < 1:
                    raise ChoiceError(fmt)
                if self.backend == "cp2k-tb" and charge and any(self.atoms.get_pbc()):
                    raise ChoiceError("tight binding here takes neutral periodic "
                                      "cells only; a charged slab or crystal needs "
                                      "DFT (engine cp2k) with a compensation model")
                if self.backend in ("cp2k", "xtb", "cp2k-tb"):
                    n = self._electrons() - charge
                    if n <= 0 or (n - mult + 1) % 2:
                        raise ChoiceError(f"{n} valence electrons cannot have "
                                          f"multiplicity {mult}")
                    if mult != 1 and not value["spin_polarized"]:
                        raise ChoiceError("multiplicity > 1 needs spin_polarized")
            elif setting == "electrostatics":
                self._check_electrostatics(value)
            elif setting == "kpoints":
                grid = [int(k) for k in value["grid"]]
                if len(grid) != 3 or min(grid) < 1 or any(
                        k > 1 and not p for k, p in zip(grid, self.atoms.get_pbc())):
                    raise ChoiceError("three positive integers, 1 along vacuum")
            elif setting == "smearing":
                if float(value["temperature"]) < 0:
                    raise ChoiceError(fmt)
            elif setting == "scf":
                if not 0 < float(value["eps_scf"]) < 1 or int(value["max_scf"]) < 1:
                    raise ChoiceError(fmt)
            elif setting == "method" and self.backend == "cp2k-tb":
                from .calculator import TBLITE_METHODS
                value["name"] = str(value["name"]).upper().replace("-XTB", "")
                if value["name"] not in TBLITE_METHODS:
                    raise ChoiceError(f"name must be one of {list(TBLITE_METHODS)}")
            elif setting == "method":
                if value["name"] != get_config().default_xtb_method:
                    raise ChoiceError(f"configured: {get_config().default_xtb_method}")
            elif setting == "optimization":
                if float(value["fmax"]) <= 0 or int(value["max_steps"]) < 1:
                    raise ChoiceError(fmt)
                value["optimizer"] = str(value["optimizer"]).upper()
                if value["optimizer"] not in ("BFGS", "FIRE"):
                    raise ChoiceError(fmt)
                value.setdefault("freeze_indices", [])
                if any(not 0 <= int(i) < len(self.atoms)
                       for i in value["freeze_indices"]):
                    raise ChoiceError("freeze_indices out of range")
            elif setting == "neb":
                if int(value["nimages"]) < 1:
                    raise ChoiceError(fmt)
            elif setting == "scan":
                if len([float(v) for v in value["values"]]) < 2:
                    raise ChoiceError("give at least two values")
            elif setting == "extra":
                for k, text in value.items():
                    if k not in ("dft", "scf", "properties") and not (
                            k.startswith("kind:") and k[5:] in self.elements):
                        raise ChoiceError(fmt)
                    errs = _check_snippet(k, text)
                    if errs:
                        raise ChoiceError("; ".join(errs))
        except (KeyError, TypeError, AttributeError) as exc:
            raise ChoiceError(f"{fmt} ({type(exc).__name__}: {exc})") from exc
        except ValueError as exc:
            if isinstance(exc, ChoiceError):
                raise
            raise ChoiceError(fmt) from exc

    def accept(self, setting: str, choice: Choice) -> List[str]:
        """Settle a setting; returns the settings this reopens."""
        old = self.accepted.get(setting)
        self.accepted[setting] = choice
        if old is None or old.value == choice.value:
            return []
        key = "kind" if setting.startswith("kind:") else setting
        reopened = [s for s in self.accepted if s != setting and
                    ("kind" if s.startswith("kind:") else s) in DEPENDS.get(key, ())]
        for s in reopened:
            del self.accepted[s]
        return reopened

    # ------------------------------------------------------------------ #
    def card(self, setting: str, choice: Choice, alternatives: str,
             notes: Optional[List[str]] = None) -> str:
        """The text shown to the user for one setting. ``notes`` are checks."""
        seq = self.sequence
        bar = "-" * 70
        lines = [bar, f"[{seq.index(setting) + 1}/{len(seq)}]  {setting.upper()}"
                      f"      ({self.title})", bar]
        lines += ["  " + ln for ln in self.describe(setting, choice.value)]
        lines.append("")
        if choice.answer:
            lines.append(f"  Answer: {choice.answer}")
        lines.append(f"  Why:    {choice.reason}")
        if choice.quote:
            lines.append(f'  Manual: "{choice.quote}"')
        lines.append(f"  Source: {choice.source}")
        if alternatives:
            lines.append(f"  Instead you could: {alternatives}")
        lines += [f"  CHECK:  {n}" for n in notes or []]
        return "\n".join(lines)

    def plan_arguments(self) -> Dict[str, Any]:
        """Keyword arguments for ``build_plan`` from the settled choices."""
        v = {k: c.value for k, c in self.accepted.items()}
        out: Dict[str, Any] = dict(title=self.title, task=self.task,
                                   backend=self.backend)
        out["rationale"] = [{"choice": k, "reason": c.reason, "source": c.source}
                            for k, c in self.accepted.items()]
        spin = v["spin"]
        out.update(charge=int(spin["charge"]), multiplicity=int(spin["multiplicity"]))
        if "electrostatics" in v:
            out["electrostatics"] = dict(v["electrostatics"])
        if "optimization" in v:
            o = v["optimization"]
            out.update(optimizer=o["optimizer"],
                       fmax=float(o["fmax"]), max_steps=int(o["max_steps"]),
                       freeze_indices=[int(i) for i in o["freeze_indices"]])
        if "neb" in v:
            out["nimages"] = int(v["neb"]["nimages"])
        if "scan" in v:
            out["scan"] = [float(x) for x in v["scan"]["values"]]
        if self.backend == "cp2k-tb":
            out.update(
                method=v["method"]["name"],
                kpoints=[int(k) for k in v["kpoints"]["grid"]] if "kpoints" in v else None,
                smearing_temperature=float(v.get("smearing", {}).get("temperature", 0)))
        if self.backend == "cp2k":
            kinds = [k for k in v if k.startswith("kind:")]
            out["rationale"].append({
                "choice": "kinds", "reason": "confirmed element by element above",
                "source": "agent judgement"})
            extra = dict(v["extra"])
            if v["functional"].get("xc"):
                extra["xc"] = v["functional"]["xc"]
            out.update(
                functional=v["functional"]["name"], dispersion=v["dispersion"]["name"],
                kinds={k[5:]: v[k] for k in kinds},
                cutoff=float(v["cutoff"]["cutoff"]),
                rel_cutoff=float(v["cutoff"]["rel_cutoff"]),
                spin_polarized=bool(spin["spin_polarized"]), extra=extra,
                kpoints=[int(k) for k in v["kpoints"]["grid"]] if "kpoints" in v else None,
                smearing_temperature=float(v.get("smearing", {}).get("temperature", 0)),
                eps_scf=float(v["scf"]["eps_scf"]), max_scf=int(v["scf"]["max_scf"]))
        return out


def ask_in_terminal(text: str) -> Optional[str]:
    """Show one setting and wait. None means nobody is there to answer.

    An empty line is not an answer, so a setting cannot be accepted by leaning
    on Enter.
    """
    if not (sys.stdin and sys.stdin.isatty()):
        return None
    from . import style
    print("\n" + style.card(text), flush=True)
    while True:
        try:
            answer = input(style.prompt(
                "\n  Type 'y' to accept, or say what to change / ask: ")).strip()
        except EOFError:
            return None
        if answer:
            return answer


_YES = re.compile(r"\s*(y|yes|ok|okay)\b[\s.,;:!-]*(.*)", re.I | re.S)


def split_acceptance(reply: str):
    """``(accepted, remark)``. "y" accepts; "y, but ..." accepts with a remark."""
    m = _YES.fullmatch(reply or "")
    if not m or "?" in reply:     # a question is never an acceptance
        return False, ""
    return True, m.group(2).strip()


_NUMBER = re.compile(r"(?<![\w.\-])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w]*\d)(?![A-Za-z])")


def unsupported_numbers(text: str, evidence: str) -> List[str]:
    """Numbers in ``text`` that occur nowhere in ``evidence``.

    A crude check, but it catches invented figures. Small whole numbers are
    ignored (they count things). Rounding to fewer decimals is allowed.
    """
    known = [float(x) for x in
             re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", evidence)]
    out: List[str] = []
    for raw in _NUMBER.findall(text):
        x = float(raw)
        if x <= 3 and "." not in raw:
            continue
        digits = len(raw.split(".")[1]) if "." in raw and "e" not in raw.lower() else 0
        near = (lambda k: abs(k - x) <= 1e-9 * abs(x)) if "e" in raw.lower() else (
            lambda k: round(k, digits) == x)
        if not any(near(k) for k in known) and raw not in out:
            out.append(raw)
    return out


Asker = Callable[[str], Optional[str]]
