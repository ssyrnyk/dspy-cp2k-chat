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
import os
import random
import re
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

# Vendored CP2K output parser (``cp2k_tools`` at repo root). Imported lazily
# with a regex fallback so the package works even without it on the path.
try:  # pragma: no cover - import guard
    from cp2k_tools.cp2k_output_tools import parse_iter as _cp2k_parse_iter
except Exception:  # noqa: BLE001
    _cp2k_parse_iter = None

# Hartree -> eV
_HARTREE_EV = 27.211386245988
# Bohr -> Angstrom
_BOHR_ANG = 0.529177210903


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


class XTBError(RuntimeError):
    """Raised when the xtb binary runs but yields no usable energy/gradient."""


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
    allocation. Results are *not* physical.
    """

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, atoms=None, *, seed: Optional[int] = None, **kwargs):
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
    """

    implemented_properties = ["energy", "forces", "stress"]
    _prefix = "cp2k_"
    backend_name = "cp2k"

    params = [
        "{{PRINT_LEVEL}}", "{{PROJECT_NAME}}", "{{CELL_PERIODIC}}", "{{ABC}}",
        "{{COORD_FILE_NAME}}", "{{POTENTIAL_FILE_NAME}}",
        "{{SURFACE_DIPOLE_CORRECTION}}", "{{SURF_DIP_DIR_ENABLE_AND_DIRECTION}}",
        "{{SURF_DIP_SWITCH}}", "{{UKS}}", "{{CHARGE}}", "{{MULTIPLICITY}}",
        "{{BASIS_SET_FILE_NAME}}", "{{NGRIDS}}", "{{CUTOFF}}", "{{EPS_DEFAULT}}",
        "{{REFERENCE_FUNCTIONAL}}", "{{PARAMETER_FILE_NAME}}", "{{KPOINTS_SECTION}}",
        "{{POISSONBLOCK}}", "{{MAX_SCF}}", "{{EPS_SCF}}", "{{OUTER_SCF}}",
        "{{OUTER_SCF_MAX_SCF}}", "{{SCF_OPTIMIZER}}", "{{OT_PRECONDITIONER}}",
        "{{OT}}", "{{KINDSECTION}}", "{{CALC_ID}}", "{{SMEARSECTION}}",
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
        **kwargs,
    ):
        cfg = get_config()
        self._calc_id = str(random.randint(1, 1_000_000))
        self._natoms = len(atoms) if atoms is not None else 0
        # Set up our own scratch bookkeeping that does NOT depend on the
        # FileIOCalculator machinery (so it is available during init).
        root = Path(workdir_root).expanduser() if workdir_root else cfg.resolved_workdir()
        self._keep_scratch = cfg.keep_scratch if keep_scratch is None else keep_scratch
        self._wkdir = tempfile.mkdtemp(prefix=self._prefix, dir=str(root))
        self._last = CalcResult(backend=self.backend_name, scratch_dir=self._wkdir)

        self._default_parameters = self._build_default_parameters(
            atoms=atoms, cutoff=cutoff, charge=charge, multiplicity=multiplicity,
            project_name=project_name, kinds=kinds, kwargs=kwargs,
        )
        self._binary = binary or cfg.cp2k_command()
        self._template = self._resolve_template(template, kwargs)
        if command is not None:
            self.cmd = command
        else:
            self.cmd = " ".join([*self._binary, os.path.join(self._wkdir, "cp2k.inp")])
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
    def _build_default_parameters(self, *, atoms, cutoff, charge, multiplicity,
                                   project_name, kinds, kwargs) -> Dict:
        self._kinds = kinds  # stored; &KIND blocks are built lazily on write
        defaults = {
            "print_level": "MEDIUM",
            "project_name": project_name,
            "cell_periodic": "",
            "abc": "",
            "coord_file_name": os.path.join(self._wkdir, "cp2k.xyz"),
            "potential_file_name": "GTH_POTENTIALS",
            "surface_dipole_correction": ".FALSE.",
            "surf_dip_dir_enable_and_direction": "",
            "surf_dip_switch": "",
            "uks": ".TRUE.",
            "charge": str(int(charge)) if charge is not None else "0",
            "multiplicity": str(multiplicity),
            "basis_set_file_name": "BASIS_MOLOPT",
            "ngrids": "4",
            "cutoff": str(cutoff if cutoff is not None else get_config().default_cutoff),
            "eps_default": "1e-12",
            "reference_functional": "PBE",
            "parameter_file_name": "dftd3.dat",
            "kpoints_section": "",
            "poissonblock": "\n&POISSON\n  PERIODIC XYZ\n&END POISSON\n",
            "max_scf": "100",
            "eps_scf": "1e-7",
            "outer_scf": ".TRUE.",
            "outer_scf_max_scf": "50",
            "scf_optimizer": "NONE",
            "ot_preconditioner": "FULL_KINETIC",
            "ot": ".TRUE.",
            "kindsection": "",
            "smearsection": "",
            "calc_id": self._calc_id,
        }
        if atoms is not None:
            pbc = atoms.get_pbc()
            periodic, abc = "", ""
            for i, axis in enumerate("XYZ"):
                if pbc[i]:
                    periodic += axis
                abc += f"{sum(atoms.cell[i])} "
            defaults["cell_periodic"] = periodic
            defaults["abc"] = abc
            # Match the Poisson solver to the actual periodicity. A slab that is
            # periodic in x,y but not z must use PERIODIC XY (not XYZ, which
            # would wrongly couple periodic images in z). Same for wires/2D/1D/0D.
            poisson_dims = periodic if periodic else "NONE"
            defaults["poissonblock"] = (
                "\n&POISSON\n"
                f"  PERIODIC {poisson_dims}\n"
                "&END POISSON\n"
            )
            # For a slab/vacuum geometry (any axis non-periodic) enable the
            # surface-dipole correction so the non-periodic direction is stable
            # and energies do not drift with the vacuum size.
            if not all(pbc):
                defaults["surface_dipole_correction"] = ".TRUE."
                # Point the correction along the non-periodic axis (first one).
                nonperiodic = [a for a, on in zip("XYZ", pbc) if not on]
                if nonperiodic:
                    defaults["surf_dip_dir_enable_and_direction"] = (
                        "\n    &SURFACE_DIPOLE_CORRECTION\n"
                        f"      DIRECTION {nonperiodic[0]}\n"
                        "    &END SURFACE_DIPOLE_CORRECTION\n"
                    )
            if self._kinds is None:
                self._kinds = sorted(set(atoms.get_chemical_symbols()))
        # NOTE: &KIND blocks are intentionally built lazily in prepInputFile so
        # that an unsupported element only errors when a real CP2K input is
        # generated (not at calculator construction).
        for key, value in kwargs.items():
            if key in defaults:
                defaults[key] = str(value)
        return defaults

    def _resolve_template(self, template: Optional[str], kwargs: Dict) -> str:
        if template is not None:
            return template
        if "cp2kinp" in kwargs:
            return kwargs["cp2kinp"]
        cfg = get_config()
        path = Path(cfg.template_dir) / "template.inp"
        if not path.exists():
            alt = Path(__file__).resolve().parent.parent / "template.inp"
            path = alt if alt.exists() else path
        return path.read_text() if path.exists() else ""

    def prepInputFile(self, text: str) -> str:
        # Build the &KIND section on demand (raises only if an element is
        # genuinely unsupported for a real CP2K run).
        if not self._default_parameters.get("kindsection") and self._kinds:
            self._default_parameters["kindsection"] = CP2KSECTIONS.kinds_for(self._kinds)
        for token in self.params:
            key = token.replace("{{", "").replace("}}", "").lower()
            text = text.replace(token, str(self._default_parameters.get(key, "")))
        return text

    def write_input(self, atoms, properties=None, system_changes=None):
        from ase.io import write as ase_write

        ase_write(os.path.join(self._wkdir, "cp2k.xyz"), atoms)
        with open(os.path.join(self._wkdir, "cp2k.inp"), "w") as fh:
            fh.write(self.prepInputFile(self._template))

    def read_results(self):
        self._last = self._parse_output(os.path.join(self._wkdir, "cp2k.out-001"))

    def _parse_output(self, outputfile: str) -> CalcResult:
        result = CalcResult(natoms=self._natoms, backend="cp2k", scratch_dir=self._wkdir)
        if not os.path.exists(outputfile):
            result.warnings.append(f"Output file not found: {outputfile}")
            return result
        text = Path(outputfile).read_text()
        energy, forces, warnings = None, None, []
        if _cp2k_parse_iter is not None:
            for match in _cp2k_parse_iter(text):
                keys = match.keys()
                if "energies" in keys:
                    try:
                        energy = match["energies"]["total force_eval"]  # Hartree
                    except (KeyError, TypeError):
                        pass
                if "forces" in keys:
                    try:
                        per_atom = match["forces"]["atomic"]["per_atom"]
                        forces = np.array([[a["x"], a["y"], a["z"]] for a in per_atom])
                    except (KeyError, TypeError):
                        pass
        else:
            m = re.search(r"ENERGY\| Total FORCE_EVAL.*?:\s*([-0-9.Ee+]+)", text)
            if m:
                energy = float(m.group(1))
        if "SCF run NOT converged" in text:
            warnings.append("SCF did not converge")
        if energy is None:
            warnings.append("No energy found in CP2K output")
        # CP2K reports Hartree; ASE expects eV.
        result.energy = energy * _HARTREE_EV if energy is not None else None
        result.forces = forces
        result.warnings = warnings
        result.converged = energy is not None and "SCF run NOT converged" not in text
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
        try:
            with open(out_path, "w") as of, open(err_path, "w") as ef:
                proc = subprocess.run(self.cmd.split(), stdout=of, stderr=ef)
        except FileNotFoundError as exc:
            self._last = CalcResult(
                converged=False, backend="cp2k", scratch_dir=self._wkdir,
                natoms=len(atoms),
                warnings=[f"CP2K binary not found: {exc}. Configure with cp2k_binary=..."],
            )
            raise
        if proc.returncode != 0:
            self._last = CalcResult(
                converged=False, backend="cp2k", scratch_dir=self._wkdir,
                natoms=len(atoms),
                warnings=[f"CP2K exited with code {proc.returncode}; see {err_path}"],
            )
        else:
            self._last = self._parse_output(out_path)

        res = self._last
        if "energy" in properties and res.energy is not None:
            self.results["energy"] = res.energy
        if "forces" in properties and res.forces is not None:
            self.results["forces"] = np.asarray(res.forces, dtype=float)
        if "stress" in properties and res.stress is not None:
            self.results["stress"] = np.asarray(res.stress, dtype=float)


# --------------------------------------------------------------------------- #
#  xtb
# --------------------------------------------------------------------------- #
class XTBCalculator(_SubprocessCalculator):
    """Drives the ``xtb`` binary (expected on ``$PATH``).

    Uses xtb's machine-readable ``*.engrad`` output for energy (Eh) and
    gradients (Eh/Bohr) and converts everything to eV / eV-per-Angstrom.
    """

    implemented_properties = ["energy", "forces"]
    _prefix = "xtb_"
    backend_name = "xtb"

    def __init__(
        self,
        atoms=None,
        *,
        method: str = "GFN2-xTB",
        charge: int = 0,
        multiplicity: int = 1,
        binary: Optional[str] = None,
        extra_args: Optional[List[str]] = None,
        workdir_root: Optional[str] = None,
        keep_scratch: Optional[bool] = None,
        **kwargs,
    ):
        super().__init__(workdir_root=workdir_root, keep_scratch=keep_scratch)
        cfg = get_config()
        self.method = method
        self.charge = charge
        self.multiplicity = multiplicity
        self._binary = binary or cfg.xtb_binary
        self._extra_args = list(extra_args or [])
        if atoms is not None:
            self.atoms = atoms

    def _gfn_flag(self) -> List[str]:
        m = self.method.lower()
        if "gfn2" in m or "gfn-2" in m:
            return ["--gfn", "2"]
        if "gfn1" in m or "gfn-1" in m:
            return ["--gfn", "1"]
        if "gfn0" in m or "gfn-0" in m:
            return ["--gfn", "0"]
        if "gfnff" in m:
            return ["--gfnff"]
        return ["--gfn", "2"]

    def _build_command(self, coord_file: str) -> List[str]:
        cmd = [
            self._binary, coord_file,
            *self._gfn_flag(),
            "--chrg", str(self.charge),
            "--grad",  # writes energy + gradient (engrad) files
            "--namespace", "xtbjob",
        ]
        if self.multiplicity and self.multiplicity != 1:
            cmd += ["--uhf", str(self.multiplicity - 1)]
        cmd += self._extra_args
        return cmd

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if atoms is None:
            atoms = self.atoms
        if atoms is None:
            raise CalculatorSetupError("XTBCalculator requires an Atoms object")
        properties = tuple(properties or ("energy",))
        Calculator.calculate(self, atoms, properties, system_changes)

        from ase.io import write as ase_write

        coord = os.path.join(self._wkdir, "coord.xyz")
        ase_write(coord, atoms)
        cmd = self._build_command(coord)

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

        if self._last.energy is None or self._last.forces is None:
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
    """Return the calculator for ``backend`` (``mock`` | ``xtb`` | ``cp2k``).

    Defaults to the global configuration's backend.
    """
    backend = (backend or get_config().backend).lower()
    if backend in ("xtb",):
        return XTBCalculator(atoms, **kwargs)
    if backend in ("cp2k",):
        return CP2KCalculator(atoms, **kwargs)
    if backend in ("mock",):
        return MockCalculator(atoms, **kwargs)
    raise ValueError(f"Unknown backend '{backend}' (expected mock, xtb, or cp2k)")
