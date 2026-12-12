"""ASE calculators for the dspy_cp2k toolkit.

One class per program, no mixing of responsibilities:

* :class:`CP2KCalculator` -- drives a real CP2K process and parses its output.
* :class:`XTBCalculator`  -- drives the ``xtb`` binary (expected on ``$PATH``);
  parses the machine-readable ``*.engrad`` file for energy and gradients.
* :class:`MockCalculator` -- a standalone synthetic-potential calculator used
  for development/testing when no real program is available. It is *not* baked
  into the other two; you opt into it explicitly via ``backend="mock"``.

Every calculator exposes :meth:`calc_result` returning a :class:`CalcResult`
dataclass (energy, forces, stress, convergence, warnings, scratch dir) so the
agent can reason about outcomes instead of relying on exceptions.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase.calculators.calculator import (
    Calculator,
    CalculatorSetupError,
    FileIOCalculator,
    all_changes,
)

from .config import get_config

# Hartree -> eV
_HARTREE_EV = 27.211386245988
# Bohr -> Angstrom
_BOHR_ANG = 0.529177210903
# Pressure units CP2K may print stresses in -> eV/Angstrom^3
_PRESSURE_EV_A3 = {
    "bar": 1.0e-6 / 1.602176634,
    "kbar": 1.0e-3 / 1.602176634,
    "gpa": 1.0e-2 / 1.602176634,
    "pa": 1.0e-11 / 1.602176634,
}


# --------------------------------------------------------------------------- #
#  Result container
# --------------------------------------------------------------------------- #
@dataclass
class CalcResult:
    """Structured outcome of a single calculation."""

    energy: Optional[float] = None  # eV
    forces: Optional[List[List[float]]] = None  # eV/Angstrom
    stress: Optional[List[float]] = None  # eV/Angstrom^3 (Voigt, 6 comps)
    converged: bool = False
    backend: str = "mock"
    warnings: List[str] = field(default_factory=list)
    scratch_dir: Optional[str] = None
    natoms: int = 0
    extra: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=_json_default)


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return str(obj)


# --------------------------------------------------------------------------- #
#  CP2K kinds / k-point helpers (ported from CP2KD.CP2KSECTIONS)
# --------------------------------------------------------------------------- #
class CP2KSECTIONS:
    """Static CP2K ``&KIND`` blocks and k-point helpers."""

    PBE_kinds = {
        "C": """
    &KIND C
      POTENTIAL GTH-PBE-q4
      BASIS_SET DZVP-MOLOPT-SR-GTH-q4
    &END KIND
    """,
        "N": """
    &KIND N
      POTENTIAL GTH-PBE-q5
      BASIS_SET DZVP-MOLOPT-SR-GTH-q5
    &END KIND
    """,
        "H": """
    &KIND H
      POTENTIAL GTH-PBE-q1
      BASIS_SET DZVP-MOLOPT-SR-GTH-q1
    &END KIND
    """,
        "Ga": """
    &KIND Ga
      POTENTIAL GTH-PBE-q13
      BASIS_SET DZVP-MOLOPT-SR-GTH-q13
    &END KIND
    """,
        "Cl": """
    &KIND Cl
        ELEMENT Cl
        POTENTIAL GTH-PBE-q7
        BASIS_SET DZVP-MOLOPT-SR-GTH-q7
    &END KIND
    """,
        "Al": """
    &KIND Al
      ELEMENT Al
      POTENTIAL GTH-PBE-q3
      BASIS_SET DZVP-MOLOPT-SR-GTH-q3
    &END KIND
    """,
        "In": """
    &KIND In
      ELEMENT In
      POTENTIAL GTH-PBE-q13
      BASIS_SET DZVP-MOLOPT-SR-GTH-q13
    &END KIND
    """,
        "B": """
    &KIND B
      ELEMENT B
      POTENTIAL GTH-PBE-q3
      BASIS_SET DZVP-MOLOPT-SR-GTH-q3
    &END KIND
    """,
        "P": """
    &KIND P
      POTENTIAL GTH-PBE-q5
      BASIS_SET DZVP-MOLOPT-SR-GTH-q5
    &END KIND
    """,
        "As": """
    &KIND As
      BASIS_SET ORB DZVP-MOLOPT-SR-GTH-q5
      POTENTIAL GTH-PBE-q5
    &END KIND
   """,
        "O": """
    &KIND O
      POTENTIAL GTH-PBE-q6
      BASIS_SET DZVP-MOLOPT-SR-GTH-q6
    &END KIND
    """,
        "Si": """
    &KIND Si
      POTENTIAL GTH-PBE-q4
      BASIS_SET DZVP-MOLOPT-SR-GTH-q4
    &END KIND
    """,
        "Ti": """
    &KIND Ti
      POTENTIAL GTH-PBE-q12
      BASIS_SET DZVP-MOLOPT-SR-GTH-q12
    &END KIND
    """,
        "S": """
    &KIND S
      POTENTIAL GTH-PBE-q6
      BASIS_SET DZVP-MOLOPT-SR-GTH-q6
    &END KIND
    """,
        "Cu": """
    &KIND Cu
      POTENTIAL GTH-PBE-q11
      BASIS_SET DZVP-MOLOPT-SR-GTH-q11
    &END KIND
    """,
        "Pt": """
    &KIND Pt
      POTENTIAL GTH-PBE-q18
      BASIS_SET DZVP-MOLOPT-SR-GTH-q18
    &END KIND
    """,
        "GaPlus": """
    &KIND GaPlus
      ELEMENT Ga
      POTENTIAL GTH-PBE-q13
      BASIS_SET DZVP-MOLOPT-SR-GTH-q13
      &BS
         &ALPHA
            NEL     -1
            L        0
            N        4
         &END ALPHA
      &END BS
    &END KIND
    """,
        "NMinus": """
     &KIND NMinus
      ELEMENT N
      POTENTIAL GTH-PBE-q5
      BASIS_SET DZVP-MOLOPT-SR-GTH-q5
      &BS
         &ALPHA
            NEL     +1
            L        1
            N        2
         &END ALPHA
      &END BS
    &END KIND
    """,
    }

    @staticmethod
    def kinds_for(elements: List[str]) -> str:
        """Return concatenated ``&KIND`` blocks for the given element symbols."""
        blocks = []
        for el in elements:
            key = el if el in CP2KSECTIONS.PBE_kinds else el.capitalize()
            block = CP2KSECTIONS.PBE_kinds.get(key)
            if block is None:
                raise KeyError(f"No CP2K KIND definition for element '{el}'")
            blocks.append(block)
        return "".join(blocks)

    @staticmethod
    def kpoints_section(scheme: str, grid: Tuple[int, int, int]) -> str:
        """Build a CP2K ``&KPOINTS`` section (Monkhorst-Pack by default)."""
        kpts = " ".join(str(int(k)) for k in grid)
        return (
            "\n    &KPOINTS\n"
            "      FULL_GRID .TRUE.\n"
            f"      SCHEME {scheme} {kpts}\n"
            "    &END KPOINTS\n"
        )


def _reject_unknown(backend: str, kwargs: Dict, allowed=(), hint: str = "") -> None:
    """Refuse settings a backend would otherwise silently ignore."""
    unknown = sorted(set(kwargs) - set(allowed))
    if unknown:
        raise CalculatorSetupError(
            f"the {backend} backend does not support: {', '.join(unknown)}"
            + (f". {hint}" if hint else "")
        )


class CP2KError(RuntimeError):
    """Raised when CP2K fails or its output lacks an energy or forces."""


class XTBError(RuntimeError):
    """Raised when the xtb binary runs but yields no usable energy/gradient."""


# --------------------------------------------------------------------------- #
#  CP2K output parsing (native CP2K units; the calculator converts)
# --------------------------------------------------------------------------- #
_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"


def _to_float(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def parse_cp2k_energy(text: str) -> Optional[float]:
    """Last total FORCE_EVAL energy in Hartree, or None.

    Handles ``energy (a.u.):``, ``energy [a.u.]:`` and the newer
    ``energy [hartree]`` (no colon) spellings.
    """
    found = re.findall(
        r"^\s*ENERGY\| Total FORCE_EVAL.*?energy\s+"
        rf"[\[(](?:a\.u\.|hartree)[\])]:?\s+({_FLOAT})\s*$",
        text, re.MULTILINE | re.IGNORECASE,
    )
    return _to_float(found[-1]) if found else None


def parse_cp2k_forces(text: str) -> Optional[np.ndarray]:
    """Last atomic force block in Hartree/Bohr, or None.

    Raises :class:`CP2KError` if the block is in a unit we do not know.
    """
    headers = list(re.finditer(
        r"^\s*(?:FORCES\| Atomic forces|ATOMIC FORCES in) \[([^\]]+)\].*$",
        text, re.MULTILINE,
    ))
    if not headers:
        return None
    unit = headers[-1].group(1).strip().lower()
    if unit not in ("a.u.", "hartree/bohr"):
        raise CP2KError(f"unsupported CP2K force unit '{unit}'")
    new_row = re.compile(rf"^\s*FORCES\|\s+\d+((?:\s+{_FLOAT}){{4}})\s*$")
    old_row = re.compile(rf"^\s*\d+\s+\d+\s+\w+((?:\s+{_FLOAT}){{3}})\s*$")
    rows = []
    for line in text[headers[-1].end():].splitlines():
        if re.match(r"\s*(?:FORCES\| Sum|SUM OF ATOMIC FORCES)", line):
            break
        m = new_row.match(line) or old_row.match(line)
        if m:
            rows.append([_to_float(x) for x in m.group(1).split()[:3]])
    return np.array(rows) if rows else None


def parse_cp2k_stress(text: str) -> Optional[np.ndarray]:
    """Last stress tensor as a 3x3 array in eV/Angstrom^3 (CP2K sign), or None."""
    headers = list(re.finditer(
        r"^\s*(?:STRESS\| (?:Analytical|Numerical) stress tensor|STRESS TENSOR)"
        r" \[([^\]]+)\]\s*$",
        text, re.MULTILINE,
    ))
    if not headers:
        return None
    unit = headers[-1].group(1).strip().lower()
    if unit not in _PRESSURE_EV_A3:
        raise CP2KError(f"unsupported CP2K stress unit '{unit}'")
    row = re.compile(rf"^\s*(?:STRESS\|)?\s*[xyzXYZ]((?:\s+{_FLOAT}){{3}})\s*$")
    rows = []
    for line in text[headers[-1].end():].splitlines():
        m = row.match(line)
        if m:
            rows.append([_to_float(x) for x in m.group(1).split()])
        if len(rows) == 3:
            return np.array(rows) * _PRESSURE_EV_A3[unit]
    return None


def parse_cp2k_abort(text: str) -> str:
    """The message in CP2K's ``[ABORT]`` box, or an empty string."""
    i = text.rfind("[ABORT]")
    if i < 0:
        return ""
    first, *rest = text[i + len("[ABORT]"):].splitlines() or [""]
    parts = [first.rstrip(" *")]
    for line in rest:
        if line.strip().startswith("*" * 20):  # bottom border of the box
            break
        parts.append(line[10:].rstrip(" *"))  # columns 0-9 hold the ASCII art
    return " ".join(" ".join(parts).split())


# --------------------------------------------------------------------------- #
#  Mock potential (standalone)
# --------------------------------------------------------------------------- #
def _mock_energy_and_forces(atoms, seed: Optional[int] = None) -> Tuple[float, np.ndarray]:
    """A deterministic, geometry-dependent synthetic energy (eV) and forces.

    Energy is a smooth harmonic function of atomic positions so that ASE
    optimizers converge somewhere meaningful; forces are its negative gradient.
    """
    positions = atoms.get_positions()
    if len(positions) == 0:
        return 0.0, np.zeros((0, 3))
    rng = np.random.default_rng(seed if seed is not None else 42)
    ref = rng.normal(scale=1.0, size=positions.shape)
    disp = positions - ref
    k = 0.5  # eV/Angstrom^2
    energy = 0.5 * k * float(np.sum(disp ** 2)) - 1.0 + 0.001 * float(
        np.sum(atoms.get_atomic_numbers())
    )
    forces = -k * disp
    return energy, forces


class MockCalculator(Calculator):
    """A self-contained synthetic-potential calculator (no external program).

    Useful for developing the agent/harness without a CP2K install or an HPC
    allocation. Results are *not* physical. The settings in ``ignored_settings``
    are accepted, so that any workflow can be rehearsed, but have no effect.
    """

    implemented_properties = ["energy", "forces", "stress"]

    ignored_settings = ("charge", "multiplicity", "cutoff", "kpoints_section")

    def __init__(self, atoms=None, *, seed: Optional[int] = None, **kwargs):
        _reject_unknown("mock", kwargs, self.ignored_settings)
        super().__init__(**kwargs)
        self._seed = seed
        if atoms is not None:
            self.atoms = atoms

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if atoms is None:
            atoms = self.atoms
        if atoms is None:
            raise CalculatorSetupError("MockCalculator requires an Atoms object")
        properties = tuple(properties or ("energy",))
        Calculator.calculate(self, atoms, properties, system_changes)
        energy, forces = _mock_energy_and_forces(atoms, seed=self._seed)
        self.results["energy"] = energy
        self.results["forces"] = forces
        if "stress" in properties:
            self.results["stress"] = np.zeros(6)
        self._last = CalcResult(
            energy=energy,
            forces=forces.tolist(),
            stress=np.zeros(6).tolist() if "stress" in properties else None,
            converged=True,
            backend="mock",
            warnings=["mock backend: results are synthetic"],
            natoms=len(atoms),
        )

    def calc_result(self) -> CalcResult:
        if not hasattr(self, "_last"):
            self.calculate()
        return self._last

    def cleanup(self):
        """No-op for the mock backend (kept for interface parity)."""
        return None


# --------------------------------------------------------------------------- #
#  Base for real programs
# --------------------------------------------------------------------------- #
class _SubprocessCalculator(Calculator):
    """Shared machinery for calculators that shell out to an external program.

    Accepts arbitrary positional/keyword args so it can sit in the MRO of
    ``FileIOCalculator`` subclasses (e.g. :class:`CP2KCalculator`), forwarding
    ``*args``/``**kwargs`` up to the ``Calculator`` base.
    """

    def __init__(self, *args, workdir_root: Optional[str] = None,
                 keep_scratch: Optional[bool] = None, **kwargs):
        # Strip our own kwargs before forwarding the rest to Calculator.
        super().__init__(*args, **kwargs)
        # If the subclass already set up scratch state (e.g. CP2KCalculator,
        # which shares this base via FileIOCalculator's MRO), don't clobber it.
        if getattr(self, "_wkdir", None):
            return
        cfg = get_config()
        root = Path(workdir_root).expanduser() if workdir_root else cfg.resolved_workdir()
        self._keep_scratch = cfg.keep_scratch if keep_scratch is None else keep_scratch
        self._wkdir = tempfile.mkdtemp(prefix=self._prefix, dir=str(root))
        self._last = CalcResult(backend=self.backend_name, scratch_dir=self._wkdir)

    _prefix = "calc_"
    backend_name = "base"

    def calc_result(self) -> CalcResult:
        return self._last

    def cleanup(self):
        if not self._keep_scratch and self._wkdir and os.path.isdir(self._wkdir):
            shutil.rmtree(self._wkdir, ignore_errors=True)

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.cleanup()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
#  CP2K
# --------------------------------------------------------------------------- #
# Tight-binding models CP2K runs through the tblite library.
TBLITE_METHODS = ("GFN2", "GFN1", "IPEA1")


def tblite_smearing(temperature: float, natoms: int) -> str:
    """CP2K &SMEAR input for tight binding at ``temperature`` K."""
    if temperature <= 0:
        return ""
    return (f"ADDED_MOS {max(20, natoms // 2)}\n"
            "      &SMEAR ON\n"
            "        METHOD FERMI_DIRAC\n"
            f"        ELECTRONIC_TEMPERATURE [K] {temperature:g}\n"
            "      &END SMEAR")

# Electrostatic models the CP2K backend can use, and where each applies.
ELECTROSTATICS = {
    "mt": "molecule: non-periodic Martyna-Tuckerman solver",
    "background": "bulk: periodic solver; a net charge gets a compensating "
                  "homogeneous background",
    "dipole_correction": "neutral slab: 3D cell plus surface-dipole correction",
    "none": "neutral slab: plain 3D periodic, no correction",
    "analytic": "neutral slab: 2D Poisson solver (analytic Green's function)",
    "electrode": "slab, any charge: grounded planar electrode above the slab "
                 "holds the countercharge (implicit solver)",
}


class CP2KCalculator(FileIOCalculator, _SubprocessCalculator):
    """Drives a real CP2K process and parses its output.

    Parameters
    ----------
    atoms:
        The ASE ``Atoms`` object.
    kinds:
        Optional list of element symbols; defaults to the atoms' own symbols.
    template:
        CP2K input template text. Defaults to the bundled ``templates/template.inp``.
    binary:
        CP2K command tokens (default from :func:`config.get_config`).
    cutoff, charge, multiplicity, project_name:
        Filled into the input template.

    Any other keyword naming a template token (``kpoints_section``, ``ot``,
    ``poissonblock``, ...) overrides the value derived from the atoms.

    Boundary conditions follow ``atoms.pbc``; ``electrostatics`` picks the
    model where there is a choice (see :data:`ELECTROSTATICS`):

    * 3D periodic: periodic Poisson solver; stress is available. A net charge
      gets CP2K's homogeneous compensating background ('background').
    * slab (one non-periodic axis), neutral: 'dipole_correction' (default; 3D
      cell plus a surface-dipole correction along the normal), 'none' (plain
      3D periodic), or 'analytic' (2D Poisson solver). The dipole correction
      and a 2D solver do the same job and are never combined.
    * slab, charged: only 'electrode' -- a planar electrode at fixed potential
      ``electrode_gap`` A above the top layer holds the countercharge (implicit
      Poisson solver, mixed periodic/Dirichlet conditions). Without such a
      model a charged slab has no vacuum-independent energy, so it is refused.
    * molecule: non-periodic Martyna-Tuckerman solver in a box at least twice
      the size of the density. The box is numerical only.
    * wires (one periodic axis) are refused.
    """

    implemented_properties = ["energy", "forces", "stress"]
    _prefix = "cp2k_"
    backend_name = "cp2k"

    params = [
        "{{PRINT_LEVEL}}", "{{PROJECT_NAME}}", "{{CELL_PERIODIC}}", "{{ABC}}",
        "{{CELL_VECTORS}}", "{{STRESS_TENSOR}}", "{{DIAGONALIZATION}}",
        "{{XC_SECTION}}", "{{REL_CUTOFF}}", "{{DFT_EXTRA}}", "{{SCF_EXTRA}}",
        "{{PROPERTIES}}",
        "{{COORD_FILE_NAME}}", "{{POTENTIAL_FILE_NAME}}",
        "{{SURFACE_DIPOLE_CORRECTION}}", "{{SURF_DIP_DIR_ENABLE_AND_DIRECTION}}",
        "{{SURF_DIP_SWITCH}}", "{{UKS}}", "{{CHARGE}}", "{{MULTIPLICITY}}",
        "{{BASIS_SET_FILE_NAME}}", "{{NGRIDS}}", "{{CUTOFF}}", "{{EPS_DEFAULT}}",
        "{{REFERENCE_FUNCTIONAL}}", "{{PARAMETER_FILE_NAME}}", "{{KPOINTS_SECTION}}",
        "{{POISSONBLOCK}}", "{{MAX_SCF}}", "{{EPS_SCF}}", "{{OUTER_SCF}}",
        "{{OUTER_SCF_MAX_SCF}}", "{{SCF_OPTIMIZER}}", "{{OT_PRECONDITIONER}}",
        "{{OT}}", "{{KINDSECTION}}", "{{CALC_ID}}", "{{SMEARSECTION}}",
        "{{TBLITE_METHOD}}", "{{TBLITE_DAMPING}}",
    ]

    def __init__(
        self,
        atoms=None,
        *,
        kinds: Optional[List[str]] = None,
        template: Optional[str] = None,
        binary: Optional[List[str]] = None,
        command: Optional[str] = None,
        cutoff: Optional[float] = None,
        charge: Optional[int] = None,
        multiplicity: int = 1,
        project_name: str = "cp2k",
        workdir_root: Optional[str] = None,
        keep_scratch: Optional[bool] = None,
        label: str = "CP2K",
        method: str = "dft",
        electrostatics: Optional[str] = None,
        electrode_gap: float = 5.0,
        electrode_potential: float = 0.0,
        **kwargs,
    ):
        cfg = get_config()
        method = str(method).upper() if str(method).lower() != "dft" else "dft"
        if method not in ("dft",) + TBLITE_METHODS:
            raise CalculatorSetupError(
                f"method must be 'dft' or one of {list(TBLITE_METHODS)} (tight "
                "binding through tblite)")
        self._method = method
        if method != "dft" and electrostatics not in (None, "none", "background", "mt"):
            raise CalculatorSetupError(
                f"electrostatics '{electrostatics}' is a DFT option; tight binding "
                "treats a slab as a 3D periodic cell with vacuum")
        if electrostatics is not None and electrostatics not in ELECTROSTATICS:
            raise CalculatorSetupError(
                f"electrostatics must be one of {sorted(ELECTROSTATICS)}")
        self._electrostatics = electrostatics
        self._electrode_gap = float(electrode_gap)
        self._electrode_potential = float(electrode_potential)
        self._electrode_z = None   # fixed at the first geometry, then kept
        self._calc_id = str(random.randint(1, 1_000_000))
        # Set up our own scratch bookkeeping that does NOT depend on the
        # FileIOCalculator machinery (so it is available during init).
        root = Path(workdir_root).expanduser() if workdir_root else cfg.resolved_workdir()
        self._keep_scratch = cfg.keep_scratch if keep_scratch is None else keep_scratch
        # Absolute, because CP2K runs *inside* this directory.
        self._wkdir = tempfile.mkdtemp(prefix=self._prefix, dir=str(root.resolve()))
        self._last = CalcResult(backend=self.backend_name, scratch_dir=self._wkdir)

        self._user_kinds = kinds
        self._charge = int(charge) if charge is not None else 0
        self._box = None          # (lengths, shift) for molecules; see _molecule_box
        self._last_symbols = None
        self._default_parameters = self._build_default_parameters(
            cutoff=cutoff, multiplicity=multiplicity, project_name=project_name,
        )
        try:
            _reject_unknown("cp2k", kwargs, {*self._default_parameters, "cp2kinp"})
        except CalculatorSetupError:
            self.cleanup()
            raise
        self._overrides = {
            key: str(value) for key, value in kwargs.items()
            if key in self._default_parameters
        }
        self._default_parameters.update(self._overrides)
        if "charge" in self._overrides:
            self._charge = int(self._overrides["charge"])
        self._template = self._resolve_template(template, kwargs)
        if command is not None:
            self._argv = shlex.split(command)
        else:
            self._argv = [*(binary or cfg.cp2k_command()), "cp2k.inp"]
        # A relative path to the executable must survive running in _wkdir.
        if os.sep in self._argv[0]:
            self._argv[0] = os.path.abspath(os.path.expanduser(self._argv[0]))
        self.cmd = shlex.join(self._argv)
        # Pass our resolved command straight into FileIOCalculator so it never
        # tries to read a (nonexistent) ASE config section for us. This init
        # traverses the MRO and also runs ``_SubprocessCalculator.__init__``,
        # so we must NOT call that base __init__ ourselves.
        try:
            FileIOCalculator.__init__(
                self, label=label, atoms=atoms, command=self.cmd, **kwargs
            )
        except TypeError:
            FileIOCalculator.__init__(self, label=label, atoms=atoms)
        self.command = self.cmd

    # ------------------------------------------------------------------ #
    def _build_default_parameters(self, *, cutoff, multiplicity, project_name) -> Dict:
        """Defaults that do not depend on the geometry."""
        return {
            "print_level": "MEDIUM",
            "project_name": project_name,
            "cell_periodic": "",
            "abc": "",
            "cell_vectors": "",
            "coord_file_name": "cp2k.xyz",
            "potential_file_name": "GTH_POTENTIALS",
            "surface_dipole_correction": ".FALSE.",
            "surf_dip_dir_enable_and_direction": "",
            "surf_dip_switch": "",
            "stress_tensor": "NONE",
            "uks": ".TRUE.",
            "charge": str(self._charge),
            "multiplicity": str(multiplicity),
            "basis_set_file_name": "BASIS_MOLOPT",
            "ngrids": "4",
            "cutoff": str(cutoff if cutoff is not None else get_config().default_cutoff),
            "eps_default": "1e-12",
            "reference_functional": "PBE",
            "parameter_file_name": "dftd3.dat",
            "kpoints_section": "",
            "xc_section": (
                "&XC_FUNCTIONAL PBE\n      &END XC_FUNCTIONAL\n"
                "      &VDW_POTENTIAL\n        POTENTIAL_TYPE PAIR_POTENTIAL\n"
                "        &PAIR_POTENTIAL\n          REFERENCE_FUNCTIONAL PBE\n"
                "          PARAMETER_FILE_NAME dftd3.dat\n"
                "        &END PAIR_POTENTIAL\n      &END VDW_POTENTIAL"
            ),
            "rel_cutoff": "40",
            "dft_extra": "",
            "scf_extra": "",
            "properties": "",
            "poissonblock": "",
            "max_scf": "100",
            "eps_scf": "1e-7",
            "outer_scf": ".TRUE.",
            "outer_scf_max_scf": "50",
            "scf_optimizer": "NONE",
            "ot_preconditioner": "FULL_KINETIC",
            "ot": ".TRUE.",
            "diagonalization": "",
            "kindsection": "",
            "smearsection": "",
            "calc_id": self._calc_id,
            "tblite_method": "GFN2",
            "tblite_damping": "0.1",
        }

    # ------------------------------------------------------------------ #
    #  Geometry -> input parameters
    # ------------------------------------------------------------------ #
    def _update_for_atoms(self, atoms) -> np.ndarray:
        """Set every geometry-dependent parameter; return positions to write.

        Called for each calculation, since a variable-cell relaxation changes
        the cell between steps.
        """
        if self._method != "dft":
            return self._update_for_atoms_tb(atoms)
        pbc = np.asarray(atoms.get_pbc(), dtype=bool)
        positions = atoms.get_positions().copy()
        derived = {
            "surface_dipole_correction": ".FALSE.",
            "surf_dip_dir_enable_and_direction": "",
            "stress_tensor": "NONE",
        }
        model = self._electrostatics
        poisson_extra = ""
        if pbc.all():
            if model not in (None, "background"):
                raise CalculatorSetupError(
                    f"electrostatics '{model}' is for slabs; a bulk cell uses the "
                    "periodic solver ('background' if charged)")
            cell = atoms.cell.array.copy()
            periodic, solver = "XYZ", "PERIODIC"
            derived["stress_tensor"] = "ANALYTICAL"
        elif pbc.sum() == 2:
            cell, normal = self._slab_cell(atoms, pbc)
            model = model or ("dipole_correction" if self._charge == 0 else None)
            if self._charge != 0 and model != "electrode":
                raise CalculatorSetupError(
                    "a charged slab has no vacuum-independent energy without a "
                    "countercharge; use electrostatics='electrode' (a planar "
                    "electrode holds the countercharge) or make the cell neutral")
            if model == "dipole_correction":
                periodic, solver = "XYZ", "PERIODIC"
                derived["surface_dipole_correction"] = ".TRUE."
                derived["surf_dip_dir_enable_and_direction"] = (
                    f"SURF_DIP_DIR {'XYZ'[normal]}"
                )
            elif model == "none":
                periodic, solver = "XYZ", "PERIODIC"
            elif model == "analytic":
                periodic = "".join(a for i, a in enumerate("XYZ") if i != normal)
                solver = "ANALYTIC"
            elif model == "electrode":
                periodic, solver = "XYZ", "IMPLICIT"
                poisson_extra = self._electrode_block(atoms, cell, normal)
            else:
                raise CalculatorSetupError(
                    f"electrostatics '{model}' does not apply to a slab")
        elif not pbc.any():
            if model not in (None, "mt"):
                raise CalculatorSetupError(
                    f"electrostatics '{model}' does not apply to a molecule")
            lengths, shift = self._molecule_box(atoms)
            cell = np.diag(lengths)
            positions += shift
            periodic, solver = "NONE", "MT"
        else:
            raise CalculatorSetupError(
                "CP2K backend: systems periodic along exactly one axis are not "
                "supported; use a fully periodic cell with vacuum instead"
            )
        if periodic != "NONE" and abs(np.linalg.det(cell)) < 1e-6:
            raise CalculatorSetupError("CP2K backend: the cell has zero volume")

        derived["cell_periodic"] = periodic
        derived["cell_vectors"] = "\n".join(
            ("" if i == 0 else "      ")
            + f"{name} " + " ".join(f"{x:.12f}" for x in vec)
            for i, (name, vec) in enumerate(zip("ABC", cell))
        )
        diagonal = np.allclose(cell, np.diag(np.diag(cell)), atol=1e-8)
        if "{{ABC}}" in self._template and not diagonal and "abc" not in self._overrides:
            raise CalculatorSetupError(
                "This CP2K template uses {{ABC}}, which cannot describe a cell "
                "that is not aligned with x, y, z. Use {{CELL_VECTORS}} instead."
            )
        derived["abc"] = " ".join(f"{x:.12f}" for x in np.diag(cell))
        derived["poissonblock"] = (
            "\n    &POISSON\n"
            f"      PERIODIC {periodic}\n"
            f"      POISSON_SOLVER {solver}\n"
            + poisson_extra +
            "    &END POISSON\n"
        )
        # OT cannot be used with k-points or fractional occupations.
        params = self._default_parameters
        if params["kpoints_section"].strip() or params["smearsection"].strip():
            derived["ot"] = ".FALSE."
            derived["outer_scf"] = ".FALSE."
            derived["diagonalization"] = (
                "&DIAGONALIZATION ON\n"
                "        ALGORITHM STANDARD\n"
                "      &END DIAGONALIZATION"
            )
            # The caller may bring their own mixing for difficult cases.
            if not re.search(r"^\s*&MIXING\b", params["scf_extra"], re.M | re.I):
                derived["diagonalization"] += (
                    "\n      &MIXING\n"
                    "        METHOD BROYDEN_MIXING\n"
                    "        ALPHA 0.4\n"
                    "      &END MIXING"
                )
        symbols = atoms.get_chemical_symbols()
        if "kindsection" not in self._overrides:
            derived["kindsection"] = CP2KSECTIONS.kinds_for(
                self._user_kinds or sorted(set(symbols))
            )
        params.update(derived)
        params.update(self._overrides)
        return positions

    def _update_for_atoms_tb(self, atoms) -> np.ndarray:
        """Geometry-dependent input for tight binding (tblite).

        tblite's electrostatics are a 3D Ewald sum: a slab is a periodic cell
        with vacuum along its normal, without a dipole correction. A molecule
        sits in a non-periodic box. Net charge is only allowed for molecules.
        """
        pbc = np.asarray(atoms.get_pbc(), dtype=bool)
        positions = atoms.get_positions().copy()
        if pbc.any() and self._charge != 0:
            raise CalculatorSetupError(
                "tight binding here takes neutral periodic cells only; a charged "
                "slab or crystal needs DFT with a compensation model")
        if pbc.all():
            cell = atoms.cell.array.copy()
        elif pbc.sum() == 2:
            cell, _ = self._slab_cell(atoms, pbc)
        elif not pbc.any():
            lengths, shift = self._molecule_box(atoms)
            cell = np.diag(lengths)
            positions += shift
        else:
            raise CalculatorSetupError(
                "systems periodic along exactly one axis are not supported")
        params = self._default_parameters
        params["tblite_method"] = self._method
        params["cell_periodic"] = "XYZ" if pbc.any() else "NONE"
        params["cell_vectors"] = "\n".join(
            ("" if i == 0 else "      ") + f"{name} " + " ".join(f"{x:.12f}" for x in vec)
            for i, (name, vec) in enumerate(zip("ABC", cell)))
        params["poissonblock"] = ""
        if "max_scf" not in self._overrides:
            params["max_scf"] = "300"   # tblite's charge mixer can be slow
        if "smearsection" not in self._overrides:
            # tblite's own default: Fermi smearing at 300 K
            params["smearsection"] = tblite_smearing(300.0, len(atoms))
        params.update(self._overrides)
        return positions

    def _electrode_block(self, atoms, cell, normal: int) -> str:
        """Implicit-solver input for a grounded planar electrode above the slab."""
        if normal != 2:
            raise CalculatorSetupError("the electrode model needs the slab normal "
                                       "along z")
        if not (abs(cell[0, 1]) < 1e-6 and abs(cell[1, 0]) < 1e-6):
            raise CalculatorSetupError(
                "the electrode model needs a rectangular in-plane cell (a along "
                "x, b along y); build the slab with an orthogonal cell")
        top = float(atoms.positions[:, 2].max())
        if self._electrode_z is None:
            self._electrode_z = top + self._electrode_gap
        z = self._electrode_z
        bottom = float(atoms.positions[:, 2].min())
        height = cell[2, 2]
        if z - top < 2.0 or (bottom + height) - z < 2.0:
            raise CalculatorSetupError(
                f"the electrode at z = {z:.2f} A must be at least 2 A from the "
                f"slab on both sides (slab {bottom:.2f}-{top:.2f} A, cell height "
                f"{height:.2f} A); add vacuum or reduce the gap")
        z = z % height   # CP2K wants the plane inside the cell
        half = 0.25      # half of THICKNESS below
        if not half <= z <= height - half:
            raise CalculatorSetupError(
                f"the electrode would sit at z = {z:.2f} A, on the edge of the cell "
                "(CP2K needs it inside); change the gap by half an angstrom")
        # CP2K refuses extents even a rounding error outside the cell: round down
        inside = lambda x: math.floor(x * 1e5) / 1e5  # noqa: E731
        return ("      &IMPLICIT\n"
                "        BOUNDARY_CONDITIONS MIXED_PERIODIC\n"
                "        MAX_ITER 500\n"
                "        TOL 1.0E-8\n"
                "        &DIRICHLET_BC\n"
                "          &AA_PLANAR\n"
                f"            V_D {self._electrode_potential:.6f}\n"
                "            PARALLEL_PLANE XY\n"
                f"            INTERCEPT {z:.6f}\n"
                f"            X_XTNT 0.0 {inside(cell[0, 0]):.5f}\n"
                f"            Y_XTNT 0.0 {inside(cell[1, 1]):.5f}\n"
                "            THICKNESS 0.5\n"
                "          &END AA_PLANAR\n"
                "        &END DIRICHLET_BC\n"
                "      &END IMPLICIT\n")

    @staticmethod
    def _slab_cell(atoms, pbc) -> Tuple[np.ndarray, int]:
        """Return (cell, cartesian index of the normal) for a slab."""
        cell = atoms.cell.array.copy()
        axis = int(np.flatnonzero(~pbc)[0])
        normal = np.cross(*cell[pbc])
        if np.linalg.norm(normal) < 1e-6:
            raise CalculatorSetupError("CP2K backend: slab has no in-plane cell")
        normal /= np.linalg.norm(normal)
        cart = int(np.argmax(np.abs(normal)))
        if abs(normal[cart]) < 1 - 1e-8 or cart != axis:
            raise CalculatorSetupError(
                "CP2K backend: the non-periodic cell vector of a slab must be "
                f"normal to it and along {'xyz'[axis]}; reorient the slab"
            )
        height = abs(cell[axis, cart])
        extent = float(np.ptp(atoms.positions[:, cart]))
        if height < extent + 4.0:
            raise CalculatorSetupError(
                f"CP2K backend: slab cell is {height:.1f} A along "
                f"{'xyz'[cart]} but the atoms span {extent:.1f} A; add vacuum"
            )
        # A tilt of the vacuum vector carries no information; drop it.
        cell[axis] = 0.0
        cell[axis, cart] = height
        return cell, cart

    def _molecule_box(self, atoms, margin: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
        """Return (box lengths, shift) for an isolated molecule.

        Martyna-Tuckerman needs a box twice the density's extent, taken as the
        nuclear extent plus ``margin`` on each side. Box and shift are reused
        between steps so a relaxation does not see grid jumps; they are rebuilt
        only when the molecule outgrows them.
        """
        lo, hi = atoms.positions.min(axis=0), atoms.positions.max(axis=0)
        needed = 2.0 * (hi - lo + 2.0 * margin)
        if self._box is not None:
            lengths, shift = self._box
            inside = (lo + shift >= lengths / 4 - 1e-6).all() and (
                hi + shift <= 3 * lengths / 4 + 1e-6).all()
            if inside and (needed <= lengths + 1e-6).all():
                return self._box
        cell = atoms.cell.array
        own = np.diag(cell)
        if np.allclose(cell, np.diag(own)) and (own >= needed).all():
            lengths = own.copy()  # the user's box is good enough
        else:
            lengths = np.ceil(needed + 2.0)
        self._box = (lengths, lengths / 2.0 - (lo + hi) / 2.0)
        return self._box

    def _resolve_template(self, template: Optional[str], kwargs: Dict) -> str:
        if template is not None:
            return template
        if "cp2kinp" in kwargs:
            return kwargs["cp2kinp"]
        cfg = get_config()
        name = "template.inp" if self._method == "dft" else "template_tblite.inp"
        path = Path(cfg.template_dir) / name
        if self._method != "dft":
            return path.read_text()
        if not path.exists():
            alt = Path(__file__).resolve().parent.parent / "template.inp"
            path = alt if alt.exists() else path
        return path.read_text() if path.exists() else ""

    def prepInputFile(self, text: str) -> str:
        for token in self.params:
            key = token.replace("{{", "").replace("}}", "").lower()
            text = text.replace(token, str(self._default_parameters.get(key, "")))
        return text

    def write_input(self, atoms, properties=None, system_changes=None):
        positions = self._update_for_atoms(atoms)
        symbols = atoms.get_chemical_symbols()
        if self._last_symbols not in (None, symbols):
            # A wavefunction for different atoms is not a usable guess.
            for pattern in ("*.wfn*", "*.kp*"):
                for old in Path(self._wkdir).glob(pattern):
                    old.unlink()
        self._last_symbols = symbols
        lines = [str(len(symbols)), "written by dspy_cp2k"]
        lines += [f"{s} {x:.12f} {y:.12f} {z:.12f}"
                  for s, (x, y, z) in zip(symbols, positions)]
        Path(self._wkdir, "cp2k.xyz").write_text("\n".join(lines) + "\n")
        Path(self._wkdir, "cp2k.inp").write_text(self.prepInputFile(self._template))

    def read_results(self):
        self._last = self._parse_output(
            os.path.join(self._wkdir, "cp2k.out-001"), natoms=len(self.atoms)
        )

    def _parse_output(self, outputfile: str, natoms: Optional[int] = None) -> CalcResult:
        result = CalcResult(natoms=natoms or 0, backend="cp2k",
                            scratch_dir=self._wkdir)
        if not os.path.exists(outputfile):
            result.warnings.append(f"Output file not found: {outputfile}")
            return result
        text = Path(outputfile).read_text(errors="replace")
        energy = parse_cp2k_energy(text)
        forces = parse_cp2k_forces(text)
        stress = parse_cp2k_stress(text)
        scf_failed = "SCF run NOT converged" in text
        if scf_failed:
            result.warnings.append("SCF did not converge")
        if energy is None:
            result.warnings.append("No energy found in CP2K output")
        else:
            result.energy = energy * _HARTREE_EV
        if forces is None:
            result.warnings.append("No forces found in CP2K output")
        elif natoms is not None and len(forces) != natoms:
            result.warnings.append(
                f"CP2K printed {len(forces)} forces for {natoms} atoms; ignored"
            )
        else:
            result.forces = (forces * (_HARTREE_EV / _BOHR_ANG)).tolist()
        if stress is not None:
            # ASE: Voigt order xx, yy, zz, yz, xz, xy and the opposite sign.
            stress = -0.5 * (stress + stress.T)
            result.stress = [float(stress[i, j]) for i, j in
                             ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))]
        result.converged = energy is not None and not scf_failed
        result.extra["energy_hartree"] = energy
        return result

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if atoms is None:
            atoms = self.atoms
        if atoms is None:
            raise CalculatorSetupError("CP2KCalculator requires an Atoms object")
        properties = tuple(properties or ("energy",))
        Calculator.calculate(self, atoms, properties, system_changes)

        self.write_input(atoms, properties, system_changes)
        out_path = os.path.join(self._wkdir, "cp2k.out-001")
        err_path = os.path.join(self._wkdir, "cp2k.stde")

        def fail(message: str):
            self._last = CalcResult(
                converged=False, backend="cp2k", scratch_dir=self._wkdir,
                natoms=len(atoms), warnings=[message],
            )

        # Run inside the scratch directory so that the wavefunction restart
        # file is private to this calculator.
        def run():
            with open(out_path, "w") as of, open(err_path, "w") as ef:
                return subprocess.run(self._argv, cwd=self._wkdir, stdout=of, stderr=ef)

        retried = ""
        try:
            proc = run()
            restarts = [p for pattern in ("*RESTART.wfn*", "*RESTART.kp*")
                        for p in Path(self._wkdir).glob(pattern)]
            if (proc.returncode != 0 and restarts and "SCF run NOT converged"
                    in Path(out_path).read_text(errors="replace")):
                # The previous geometry's wavefunction can be a bad start after a
                # large step. Same geometry, same settings, fresh atomic guess.
                for old in restarts:
                    old.unlink()
                retried = ("SCF did not converge from the previous wavefunction; "
                           "repeated this geometry from a fresh guess")
                proc = run()
        except FileNotFoundError as exc:
            fail(f"CP2K binary not found: {exc}. Configure with cp2k_binary=...")
            raise
        if proc.returncode != 0:
            # The scratch directory may be deleted, so carry the reason along.
            text = Path(out_path).read_text(errors="replace")
            reason = parse_cp2k_abort(text) or (
                Path(err_path).read_text(errors="replace") or text
            )[-500:].strip()
            message = f"CP2K exited with code {proc.returncode}: {reason}"
            fail(message)
            raise CP2KError(message)

        self._last = res = self._parse_output(out_path, natoms=len(atoms))
        if retried:
            res.warnings.append(retried)
            self._retries = getattr(self, "_retries", 0) + 1
        if res.energy is None or res.forces is None:
            raise CP2KError("; ".join(res.warnings))
        # Store everything we got: withholding a property would make ASE rerun
        # CP2K to obtain it.
        self.results["energy"] = res.energy
        self.results["forces"] = np.asarray(res.forces, dtype=float)
        if res.stress is not None and all(atoms.get_pbc()):
            self.results["stress"] = np.asarray(res.stress, dtype=float)


# --------------------------------------------------------------------------- #
#  xtb
# --------------------------------------------------------------------------- #
def xtb_method_flags(method: str) -> List[str]:
    """The xtb command-line flags selecting ``method``."""
    m = method.lower()
    if "gfn2" in m or "gfn-2" in m:
        return ["--gfn", "2"]
    if "gfn1" in m or "gfn-1" in m:
        return ["--gfn", "1"]
    if "gfn0" in m or "gfn-0" in m:
        return ["--gfn", "0"]
    if "gfnff" in m:
        return ["--gfnff"]
    raise CalculatorSetupError(
        f"unknown xtb method '{method}' (expected GFN2-xTB, GFN1-xTB, "
        "GFN0-xTB or GFNFF)"
    )


def xtb_command(coord_file: str, *, method: str, charge: int = 0,
                multiplicity: int = 1, binary: Optional[str] = None,
                extra_args: Optional[List[str]] = None) -> List[str]:
    """The exact xtb command line run for one energy and gradient."""
    cmd = [binary or get_config().xtb_binary, coord_file, *xtb_method_flags(method),
           "--chrg", str(charge),
           "--grad",  # writes energy + gradient (engrad) files
           "--namespace", "xtbjob"]
    if multiplicity and multiplicity != 1:
        cmd += ["--uhf", str(multiplicity - 1)]
    return cmd + list(extra_args or [])


class XTBCalculator(_SubprocessCalculator):
    """Drives the ``xtb`` binary (expected on ``$PATH``).

    Uses xtb's machine-readable ``*.engrad`` output for energy (Eh) and
    gradients (Eh/Bohr) and converts everything to eV / eV-per-Angstrom.

    Isolated molecules only. Periodic systems are refused: the xtb program has
    no periodic GFN2 ("Multipoles not available with PBC"), and the XYZ file it
    is given here carries no lattice, so a crystal would silently be computed
    as a cluster. Settings xtb does not have (cutoff, k-points, ...) are
    refused too.
    """

    implemented_properties = ["energy", "forces"]
    _prefix = "xtb_"
    backend_name = "xtb"

    def __init__(
        self,
        atoms=None,
        *,
        method: Optional[str] = None,
        charge: int = 0,
        multiplicity: int = 1,
        binary: Optional[str] = None,
        extra_args: Optional[List[str]] = None,
        workdir_root: Optional[str] = None,
        keep_scratch: Optional[bool] = None,
        **kwargs,
    ):
        cfg = get_config()
        self.method = method or cfg.default_xtb_method
        self._wkdir = None  # nothing to clean up if a check below fails
        _reject_unknown(
            "xtb", kwargs,
            hint="xtb has no plane-wave cutoff or k-points; use backend='cp2k'",
        )
        self._gfn_flag()
        self._check_supported(atoms)
        super().__init__(workdir_root=workdir_root, keep_scratch=keep_scratch)
        self.charge = charge
        self.multiplicity = multiplicity
        self._binary = binary or cfg.xtb_binary
        self._extra_args = list(extra_args or [])
        if atoms is not None:
            self.atoms = atoms

    def _gfn_flag(self) -> List[str]:
        return xtb_method_flags(self.method)

    @staticmethod
    def _check_supported(atoms) -> None:
        if atoms is not None and any(atoms.get_pbc()):
            raise CalculatorSetupError(
                "the xtb backend handles isolated molecules only, but this "
                f"structure has pbc={[bool(p) for p in atoms.get_pbc()]}. Use "
                "backend='cp2k' for crystals and slabs; if this really is an "
                "isolated molecule, set pbc to [False, False, False]"
            )

    def _build_command(self, coord_file: str) -> List[str]:
        return xtb_command(coord_file, method=self.method, charge=self.charge,
                           multiplicity=self.multiplicity, binary=self._binary,
                           extra_args=self._extra_args)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if atoms is None:
            atoms = self.atoms
        if atoms is None:
            raise CalculatorSetupError("XTBCalculator requires an Atoms object")
        self._check_supported(atoms)
        properties = tuple(properties or ("energy",))
        Calculator.calculate(self, atoms, properties, system_changes)

        from ase.io import write as ase_write

        coord = os.path.join(self._wkdir, "coord.xyz")
        ase_write(coord, atoms)
        cmd = self._build_command(coord)
        # A leftover file must never be mistaken for this run's result.
        for old in Path(self._wkdir).glob("*.engrad"):
            old.unlink()

        try:
            proc = subprocess.run(
                cmd, cwd=self._wkdir,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
        except FileNotFoundError:
            self._last = CalcResult(
                converged=False, backend="xtb", scratch_dir=self._wkdir,
                natoms=len(atoms),
                warnings=[f"xtb binary '{self._binary}' not found on $PATH"],
            )
            raise

        out_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        Path(os.path.join(self._wkdir, "xtb.out")).write_text(out_text)

        engrad = self._find_engrad()
        self._last = self._parse_engrad(atoms, engrad)

        if (proc.returncode != 0 or self._last.energy is None
                or self._last.forces is None):
            # xtb failed (bad geometry, SCF failure, etc.). Leaving 'forces'
            # out of self.results would make ASE raise a confusing
            # PropertyNotImplementedError inside optimizers/NEB, so surface a
            # clear error instead (the caller can catch it and report).
            tail = (proc.stderr or proc.stdout or "")[-500:]
            warnings = list(self._last.warnings) or [
                f"xtb produced no energy/gradient (exit code {proc.returncode})"
            ]
            self._last.converged = False
            self._last.warnings = warnings
            raise XTBError(
                "xtb did not produce energy/forces "
                f"(exit code {proc.returncode}). Tail of output:\n{tail}"
            )

        self.results["energy"] = self._last.energy
        if self._last.forces is not None:
            self.results["forces"] = np.asarray(self._last.forces, dtype=float)

    def _find_engrad(self) -> Optional[str]:
        """Return the path to xtb's ``*.engrad`` file, if present.

        xtb names it ``<namespace>.<input>.engrad`` (e.g. ``xtbjob.coord.engrad``),
        so we just glob for the extension rather than guessing the exact name.
        """
        preferred = os.path.join(self._wkdir, "xtbjob.engrad")
        if os.path.exists(preferred):
            return preferred
        candidates = sorted(Path(self._wkdir).glob("*.engrad"))
        return str(candidates[0]) if candidates else None

    def _parse_engrad(self, atoms, engrad: Optional[str] = None) -> CalcResult:
        """Parse xtb's ``*.engrad`` file (energy in Eh, gradients in Eh/Bohr).

        The xtb format interleaves ``#``-comment headers with data blocks::

            #
            # Number of atoms
            #
                     3
            #
            # The current total energy in Eh
            #
               -5.070222286790
            #
            # The current gradient in Eh/bohr
            #
              <3*natoms floats, one per line>
            #
            # The atomic numbers and current coordinates in Bohr
            #
               ...
        """
        result = CalcResult(natoms=len(atoms), backend="xtb", scratch_dir=self._wkdir)
        if engrad is None:
            engrad = self._find_engrad()
        if not engrad or not os.path.exists(engrad):
            result.warnings.append("No .engrad file produced by xtb")
            return result

        # Strip comment lines, then read the data blocks in order.
        data = [
            line.strip()
            for line in Path(engrad).read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        # data[0] = natoms, data[1] = energy (Eh), data[2:2+3N] = gradient.
        energy_h = None
        grad = None
        try:
            natoms = int(data[0])
            if len(data) >= 2:
                energy_h = float(data[1])
            grad_flat = data[2:2 + 3 * natoms]
            if len(grad_flat) == 3 * natoms:
                grad = np.array([float(x) for x in grad_flat]).reshape(natoms, 3)
        except (ValueError, IndexError) as exc:
            result.warnings.append(f"Could not parse engrad file: {exc}")
            return result

        if energy_h is not None:
            result.energy = energy_h * _HARTREE_EV
            result.extra["energy_hartree"] = energy_h
        if grad is not None:
            # Gradient is dE/dx in Eh/Bohr; force = -gradient, converted to eV/A.
            forces = -grad * (_HARTREE_EV / _BOHR_ANG)
            result.forces = forces.tolist()
        result.converged = energy_h is not None
        return result


# --------------------------------------------------------------------------- #
#  Factory
# --------------------------------------------------------------------------- #
def make_calculator(atoms, backend: Optional[str] = None, **kwargs):
    """Return the calculator for ``backend``: ``mock`` | ``xtb`` (standalone,
    molecules) | ``cp2k`` (DFT) | ``cp2k-tb`` (tight binding in CP2K, periodic).

    Defaults to the global configuration's backend.
    """
    backend = (backend or get_config().backend).lower()
    if backend in ("xtb",):
        return XTBCalculator(atoms, **kwargs)
    if backend in ("cp2k",):
        return CP2KCalculator(atoms, **kwargs)
    if backend in ("cp2k-tb",):
        kwargs.setdefault("method", "GFN2")
        return CP2KCalculator(atoms, **kwargs)
    if backend in ("mock",):
        return MockCalculator(atoms, **kwargs)
    raise ValueError(f"Unknown backend '{backend}' (expected mock, xtb, or cp2k)")
