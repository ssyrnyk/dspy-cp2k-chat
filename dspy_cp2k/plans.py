"""Calculation plans: what the agent proposes and the human signs off.

A plan holds a snapshot of the geometry, every setting, and the agent's reason
and source for each choice. :func:`build_plan` does not choose anything; it only
refuses what cannot be right. The final input is also parsed by the installed
CP2K (``cp2k --check``) before anyone is asked to approve it.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ase import Atoms
from ase.data import atomic_numbers

from . import cp2k_library as library
from .calculator import CP2KCalculator, CP2KSECTIONS, parse_cp2k_abort
from .config import get_config

TASKS = ("single_point", "optimize_geometry", "optimize_cell", "neb",
         "converge_cutoff", "converge_kpoints")
DISPERSIONS = {"none": None, "D3": "DFTD3", "D3BJ": "DFTD3(BJ)"}
# Functionals rendered here; anything else goes in extra["xc"] verbatim.
_XC = {
    "PBE": "&XC_FUNCTIONAL PBE\n      &END XC_FUNCTIONAL",
    "REVPBE": "&XC_FUNCTIONAL\n        &PBE\n          PARAMETRIZATION REVPBE\n"
              "        &END PBE\n      &END XC_FUNCTIONAL",
    "PBESOL": "&XC_FUNCTIONAL\n        &PBE\n          PARAMETRIZATION PBESOL\n"
              "        &END PBE\n      &END XC_FUNCTIONAL",
    "BLYP": "&XC_FUNCTIONAL BLYP\n      &END XC_FUNCTIONAL",
    "BP": "&XC_FUNCTIONAL BP\n      &END XC_FUNCTIONAL",
}
_D3_NAME = {"PBE": "PBE", "REVPBE": "revPBE", "PBESOL": "PBEsol",
            "BLYP": "BLYP", "BP": "BP"}
_EXTRA_KEYS = ("xc", "dft", "scf", "properties")
_METALS = set(
    "Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc Ru "
    "Rh Pd Ag Cd In Sn Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta "
    "W Re Os Ir Pt Au Hg Tl Pb Bi".split())


@dataclass
class Plan:
    id: str
    title: str
    task: str
    backend: str
    structure_id: str
    atoms: Atoms
    settings: Dict[str, Any]
    rationale: List[Dict[str, str]]
    warnings: List[str] = field(default_factory=list)
    calc_kwargs: Dict[str, Any] = field(default_factory=dict)
    task_kwargs: Dict[str, Any] = field(default_factory=dict)
    final_atoms: Optional[Atoms] = None
    input_text: str = ""
    input_check: str = "not applicable"
    status: str = "proposed"     # proposed | running | done | failed
    workspace: Optional[str] = None

    def render(self) -> str:
        """The full plan as shown to the human."""
        a = self.atoms
        out = [f"PLAN {self.id}: {self.title}",
               f"  task      : {self.task}   backend: {self.backend}",
               f"  structure : {self.structure_id}  {a.get_chemical_formula()} "
               f"({len(a)} atoms), pbc={[bool(x) for x in a.get_pbc()]}",
               "  settings:"]
        for key, value in self.settings.items():
            if value in (None, "", {}, []):
                continue
            if key == "kinds":
                for el, k in value.items():
                    out.append(f"    {el:<2}: {k['basis']} / {k['potential']} "
                               f"({k['potential_file']})")
            elif key == "extra":
                for name, text in value.items():
                    out.append(f"    raw {name} input:")
                    out += ["      | " + ln for ln in text.splitlines()]
            else:
                out.append(f"    {key}: {value}")
        out.append("  why:")
        for r in self.rationale:
            out.append(f"    - {r['choice']}: {r['reason']}  [{r['source']}]")
        if self.warnings:
            out.append("  warnings:")
            out += [f"    ! {w}" for w in self.warnings]
        out.append(f"  input check: {self.input_check}")
        return "\n".join(out)


def _check_snippet(name: str, text: str) -> List[str]:
    """Raw input must stay inside the section it is inserted into."""
    stack: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("@") or "${" in line:
            return [f"extra['{name}']: preprocessor directives are not allowed"]
        if re.match(r"&END\b", line, re.I):
            if not stack:
                return [f"extra['{name}']: unmatched &END"]
            stack.pop()
        elif line.startswith("&"):
            stack.append(line)
    return [f"extra['{name}']: section {stack[-1]} is not closed"] if stack else []


def _d3(functional: str, dispersion: str) -> str:
    kind = DISPERSIONS[dispersion]
    if kind is None:
        return ""
    return ("\n      &VDW_POTENTIAL\n        POTENTIAL_TYPE PAIR_POTENTIAL\n"
            "        &PAIR_POTENTIAL\n"
            f"          TYPE {kind}\n"
            "          PARAMETER_FILE_NAME dftd3.dat\n"
            f"          REFERENCE_FUNCTIONAL {_D3_NAME[functional.upper()]}\n"
            "        &END PAIR_POTENTIAL\n      &END VDW_POTENTIAL")


REQUIRED_REASONS = {
    "cp2k": ("functional", "kinds", "cutoff", "spin"),
    "cp2k-tb": ("method", "spin"),
    "xtb": ("method",),
    "mock": (),
}


def build_plan(*, title: str, task: str, backend: str, structure_id: str,
               atoms: Atoms, rationale: List[Dict[str, str]], docs,
               read_refs=(),
               functional: str = "", kinds: Optional[Dict[str, Dict]] = None,
               cutoff: float = 0, rel_cutoff: float = 0,
               kpoints: Optional[List[int]] = None,
               smearing_temperature: float = 0, dispersion: str = "none",
               charge: int = 0, multiplicity: int = 1,
               spin_polarized: Optional[bool] = None,
               fmax: float = 0.05, max_steps: int = 200, optimizer: str = "",
               freeze_indices: Optional[List[int]] = None,
               final_atoms: Optional[Atoms] = None, nimages: int = 5,
               scan: Optional[List[float]] = None,
               extra: Optional[Dict[str, str]] = None,
               eps_scf: float = 1e-7, max_scf: int = 100,
               electrostatics: Optional[Dict[str, Any]] = None,
               method: str = ""
               ) -> Tuple[Optional[Plan], List[str]]:
    """Return ``(plan, [])`` or ``(None, problems)``. Never runs a calculation."""
    errors: List[str] = []
    warnings: List[str] = []
    kinds = {k: dict(v) for k, v in (kinds or {}).items()}
    extra = dict(extra or {})

    if task not in TASKS:
        errors.append(f"task must be one of {TASKS}")
    if backend not in REQUIRED_REASONS:
        return None, errors + ["backend must be 'cp2k', 'cp2k-tb', 'xtb' or 'mock'"]
    if task == "neb":
        if final_atoms is None:
            errors.append("a neb needs final_structure_id")
        elif (final_atoms.get_chemical_symbols() != atoms.get_chemical_symbols()):
            errors.append("the two neb endpoints need the same atoms in the same order")
        elif (final_atoms.get_pbc() != atoms.get_pbc()).any() or abs(
                final_atoms.cell.array - atoms.cell.array).max() > 1e-6:
            errors.append("the two neb endpoints need the same cell and periodicity")
    bad = [i for i in (freeze_indices or []) if not 0 <= i < len(atoms)]
    if bad:
        errors.append(f"freeze_indices out of range: {bad}")

    # --- reasons ----------------------------------------------------------
    reasons: List[Dict[str, str]] = []
    for r in rationale or []:
        if not (isinstance(r, dict) and r.get("choice") and r.get("reason")):
            errors.append("each rationale entry needs 'choice', 'reason' and 'source'")
            continue
        source = str(r.get("source") or "agent judgement")
        if source.startswith(("guide:", "input:", "xtb:")) and not docs.exists(source):
            errors.append(f"rationale cites '{source}', which does not exist; "
                          "use a ref returned by search_cp2k_docs")
        elif source.startswith(("guide:", "input:", "xtb:")) and source not in read_refs:
            errors.append(f"rationale cites '{source}', which you have not read; "
                          "read it with read_cp2k_doc or say 'agent judgement'")
        reasons.append({"choice": str(r["choice"]), "reason": str(r["reason"]),
                        "source": source})
    needed = list(REQUIRED_REASONS[backend])
    if backend in ("cp2k", "cp2k-tb") and any(atoms.get_pbc()):
        needed.append("kpoints")
    if backend == "cp2k" and smearing_temperature:
        needed.append("smearing")
    if backend == "cp2k-tb" and any(atoms.get_pbc()):
        needed.append("smearing")
    if backend == "cp2k" and extra:
        needed.append("extra")
    given = {r["choice"].lower() for r in reasons}
    for name in needed:
        if name not in given:
            errors.append(f"rationale is missing a reason for '{name}'")

    settings: Dict[str, Any] = {"charge": charge, "multiplicity": multiplicity}
    if task in ("optimize_geometry", "optimize_cell", "neb"):
        optimizer = (optimizer or ("FIRE" if task == "neb" else "BFGS")).upper()
        if optimizer not in ("BFGS", "FIRE"):
            errors.append(f"optimizer must be BFGS or FIRE, not {optimizer!r}")
        settings.update(optimizer=optimizer, fmax=fmax, max_steps=max_steps)
    if freeze_indices:
        settings["frozen atoms"] = f"{len(freeze_indices)}: {list(freeze_indices)}"
    if task == "neb":
        settings["moving images"] = nimages
    if scan:
        settings["scan"] = list(scan)
    calc_kwargs: Dict[str, Any] = {}

    if backend == "cp2k-tb":
        errors += _tight_binding(atoms, task, method, kpoints, smearing_temperature,
                                 charge, multiplicity, kinds, extra, cutoff,
                                 functional, dispersion, electrostatics, settings,
                                 calc_kwargs, warnings)
    elif backend != "cp2k":
        if kinds or extra or kpoints or smearing_temperature or cutoff:
            errors.append(f"{backend} takes no kinds, cutoff, kpoints, smearing or extra")
        if backend == "xtb" and any(atoms.get_pbc()):
            errors.append("xtb handles isolated molecules only; use cp2k")
        if backend == "xtb" and task in ("optimize_cell", "converge_cutoff",
                                         "converge_kpoints"):
            errors.append(f"xtb cannot do {task}")
        if backend == "xtb":
            settings["method"] = get_config().default_xtb_method
        if backend == "mock":
            warnings.append("mock results are synthetic and mean nothing physically")
    else:
        errors += _cp2k_settings(
            atoms=atoms, task=task, functional=functional, kinds=kinds,
            cutoff=cutoff, rel_cutoff=rel_cutoff, kpoints=kpoints,
            smearing_temperature=smearing_temperature, dispersion=dispersion,
            charge=charge, multiplicity=multiplicity,
            spin_polarized=spin_polarized, extra=extra, settings=settings,
            calc_kwargs=calc_kwargs, warnings=warnings)
        calc_kwargs.update(eps_scf=f"{eps_scf:g}", max_scf=int(max_scf))
        settings["scf"] = f"EPS_SCF {eps_scf:g}, MAX_SCF {max_scf}"
        errors += _electrostatics(atoms, task, charge, dict(electrostatics or {}),
                                  settings, calc_kwargs, warnings)
    if errors:
        return None, errors

    task_kwargs: Dict[str, Any] = {}
    if task in ("optimize_geometry", "neb"):
        task_kwargs.update(optimizer=optimizer, fmax=fmax, max_steps=max_steps,
                           freeze_indices=list(freeze_indices or []))
    elif task == "optimize_cell":
        task_kwargs.update(optimizer=optimizer, fmax=fmax, max_steps=max_steps)
        if freeze_indices:
            return None, ["optimize_cell cannot freeze atoms"]
    if task == "neb":
        task_kwargs["nimages"] = nimages
    if task == "converge_cutoff":
        calc_kwargs.pop("cutoff", None)
        if scan:
            task_kwargs["cutoffs"] = [float(x) for x in scan]
    if task == "converge_kpoints":
        calc_kwargs.pop("kpoints_section", None)
        if scan:
            task_kwargs["grids"] = [int(x) for x in scan]

    plan = Plan(id="plan-" + uuid.uuid4().hex[:6], title=title, task=task,
                backend=backend, structure_id=structure_id, atoms=atoms.copy(),
                settings=settings, rationale=reasons, warnings=warnings,
                calc_kwargs=calc_kwargs, task_kwargs=task_kwargs,
                final_atoms=final_atoms.copy() if final_atoms is not None else None)
    if backend in ("cp2k", "cp2k-tb"):
        problem = _render_and_check(plan)
        if problem:
            return None, [problem]
    return plan, []


def _cp2k_settings(*, atoms, task, functional, kinds, cutoff, rel_cutoff, kpoints,
                   smearing_temperature, dispersion, charge, multiplicity,
                   spin_polarized, extra, settings, calc_kwargs, warnings
                   ) -> List[str]:
    errors: List[str] = []
    symbols = atoms.get_chemical_symbols()
    elements = sorted(set(symbols), key=lambda s: atomic_numbers[s])

    # --- functional -------------------------------------------------------
    func = functional.strip()
    if not func:
        errors.append("functional is required")
    if "xc" not in extra and func.upper() not in _XC:
        errors.append(f"'{func}' is not built in ({', '.join(_XC)}); give the "
                      "contents of the &XC section in extra['xc']")
    if dispersion not in DISPERSIONS:
        errors.append(f"dispersion must be one of {list(DISPERSIONS)}")
    elif "xc" in extra and dispersion != "none":
        errors.append("with extra['xc'], put the dispersion correction in it too "
                      "and set dispersion='none'")

    # --- raw input --------------------------------------------------------
    for name, text in extra.items():
        if name not in _EXTRA_KEYS and not (
                name.startswith("kind:") and name[5:] in elements):
            errors.append(f"extra key '{name}' is not one of {_EXTRA_KEYS} "
                          "or 'kind:<Element>'")
        errors += _check_snippet(name, text)

    # --- kinds ------------------------------------------------------------
    if set(kinds) != set(elements):
        errors.append(f"kinds must cover exactly the elements {elements}")
        return errors
    blocks, files, electrons, max_exp, chosen = [], [], 0, 0.0, {}
    try:
        for el in elements:
            choice = kinds[el]
            basis, pot, errs, warns = library.check_kind(
                el, str(choice.get("basis", "")), str(choice.get("potential", "")),
                str(choice.get("potential_file", "")), func)
            errors += errs
            warnings += warns
            if basis is None or pot is None:
                continue
            electrons += pot.q * symbols.count(el)
            max_exp = max(max_exp, basis.max_exponent)
            if basis.file not in files:
                files.append(basis.file)
            chosen[el] = {"basis": choice["basis"], "basis_file": basis.file,
                          "potential": choice["potential"],
                          "potential_file": pot.file}
            body = extra.get(f"kind:{el}", "")
            blocks.append(
                f"\n    &KIND {el}\n      ELEMENT {el}\n"
                f"      BASIS_SET {choice['basis']}\n"
                f"      POTENTIAL {choice['potential']}\n"
                f"      POTENTIAL_FILE_NAME {pot.file}\n"
                + ("      " + body.strip() + "\n" if body else "")
                + "    &END KIND")
        # CP2K takes the first match over all basis files.
        for el, c in chosen.items():
            hits = {b.file for b in library.bases_for(el)
                    if c["basis"] in b.names and b.file in files}
            if len(hits) > 1:
                errors.append(f"{el}: '{c['basis']}' exists in several of the basis "
                              f"files used ({sorted(hits)}); pick another")
    except library.LibraryError as exc:
        return errors + [str(exc)]
    if errors:
        return errors
    settings.update(functional=func, dispersion=dispersion, kinds=chosen)

    # --- electrons and spin -----------------------------------------------
    n = electrons - charge
    if n <= 0:
        errors.append(f"{n} electrons left with charge {charge}")
    if multiplicity < 1 or (n - (multiplicity - 1)) % 2:
        errors.append(f"{n} valence electrons cannot have multiplicity {multiplicity}")
    uks = multiplicity != 1 if spin_polarized is None else bool(spin_polarized)
    if multiplicity != 1 and not uks:
        errors.append("multiplicity > 1 needs spin_polarized")
    settings.update({"valence electrons": n, "spin polarized": uks})

    # --- cutoff -----------------------------------------------------------
    if cutoff <= 0 or rel_cutoff <= 0:
        errors.append("cutoff and rel_cutoff (Ry) are required")
    elif cutoff < max_exp * rel_cutoff:
        warnings.append(
            f"cutoff {cutoff:g} Ry is below largest basis exponent x rel_cutoff = "
            f"{max_exp:.2f} x {rel_cutoff:g} = {max_exp * rel_cutoff:.0f} Ry")
    settings.update({"cutoff (Ry)": cutoff, "rel_cutoff (Ry)": rel_cutoff})

    # --- k-points and smearing --------------------------------------------
    pbc = atoms.get_pbc()
    if kpoints:
        if len(kpoints) != 3 or any(int(k) < 1 for k in kpoints):
            errors.append("kpoints must be three positive integers")
        elif any(int(k) > 1 and not p for k, p in zip(kpoints, pbc)):
            errors.append("kpoints must be 1 along non-periodic axes")
        elif any(int(k) > 1 for k in kpoints):
            calc_kwargs["kpoints_section"] = CP2KSECTIONS.kpoints_section(
                "MONKHORST-PACK", tuple(int(k) for k in kpoints))
    if any(pbc) and "kpoints_section" not in calc_kwargs and task != "converge_kpoints":
        short = min(L for L, p in zip(atoms.cell.lengths(), pbc) if p)
        if short < 10:
            warnings.append(f"Gamma point only, with a {short:.1f} A periodic axis")
    settings["kpoints"] = list(kpoints) if kpoints else "Gamma"
    metallic = any(pbc) and all(s in _METALS for s in elements)
    if smearing_temperature > 0:
        added = max(10, math.ceil(0.1 * n))
        calc_kwargs["smearsection"] = (
            f"ADDED_MOS {added}{f' {added}' if uks else ''}\n      &SMEAR ON\n"
            "        METHOD FERMI_DIRAC\n"
            f"        ELECTRONIC_TEMPERATURE [K] {smearing_temperature:g}\n"
            "      &END SMEAR")
        settings["smearing"] = f"Fermi-Dirac, {smearing_temperature:g} K"
    elif metallic:
        warnings.append("this is a metal but there is no smearing")
    if errors:
        return errors

    if extra:
        settings["extra"] = extra
    xc = extra.get("xc") or _XC[func.upper()] + _d3(func, dispersion)
    calc_kwargs.update(
        cutoff=cutoff, rel_cutoff=rel_cutoff, uks=".TRUE." if uks else ".FALSE.",
        kindsection="".join(blocks), xc_section=xc,
        basis_set_file_name="\n    BASIS_SET_FILE_NAME ".join(files),
        dft_extra=extra.get("dft", ""), scf_extra=extra.get("scf", ""),
        properties=(f"&PROPERTIES\n{extra['properties']}\n  &END PROPERTIES"
                    if "properties" in extra else ""))
    return errors


def _tight_binding(atoms, task, method, kpoints, temperature, charge, multiplicity,
                   kinds, extra, cutoff, functional, dispersion, electrostatics,
                   settings, calc_kwargs, warnings) -> List[str]:
    """Check a CP2K tight-binding (tblite) plan and fill the calculator input."""
    from .calculator import TBLITE_METHODS, tblite_smearing
    errors: List[str] = []
    if kinds or extra or cutoff or functional or dispersion not in ("", "none"):
        errors.append("tight binding takes no basis sets, potentials, cutoff, "
                      "functional, dispersion or raw input")
    if electrostatics and electrostatics.get("model") not in (None, "none"):
        errors.append("tight binding has no electrostatics options")
    name = (method or "GFN2").upper()
    if name not in TBLITE_METHODS:
        errors.append(f"method must be one of {list(TBLITE_METHODS)}")
    periodic = any(atoms.get_pbc())
    if periodic and charge != 0:
        errors.append("tight binding here takes neutral periodic cells only")
    if task in ("neb", "converge_cutoff", "optimize_cell"):
        errors.append(f"tight binding is not set up for {task} here")
    calc_kwargs["method"] = name
    settings["method"] = f"{name}-xTB (tblite in CP2K)"
    settings["electrostatics"] = ("3D periodic cell (a slab keeps its vacuum; no "
                                  "dipole correction)" if periodic else
                                  "isolated molecule in a box")
    if kpoints:
        grid = [int(k) for k in kpoints]
        if len(grid) != 3 or min(grid) < 1 or any(
                k > 1 and not p for k, p in zip(grid, atoms.get_pbc())):
            errors.append("kpoints: three positive integers, 1 along vacuum")
        elif max(grid) > 1:
            calc_kwargs["kpoints_section"] = CP2KSECTIONS.kpoints_section(
                "MONKHORST-PACK", tuple(grid))
            settings["kpoints"] = grid
    temperature = float(temperature)
    if temperature < 0:
        errors.append("smearing temperature must be >= 0")
    calc_kwargs["smearsection"] = tblite_smearing(temperature, len(atoms))
    settings["electronic temperature"] = f"{temperature:g} K"
    calc_kwargs["uks"] = ".TRUE." if multiplicity != 1 else ".FALSE."
    return errors


def _electrostatics(atoms, task, charge, value, settings, calc_kwargs,
                    warnings) -> List[str]:
    """Check the electrostatic model and pass it to the calculator."""
    n = int(sum(bool(p) for p in atoms.get_pbc()))
    model = value.get("model")
    if n == 0:
        return [] if model in (None, "mt") else [f"'{model}' is not for a molecule"]
    if n == 3:
        if model not in (None, "background"):
            return [f"electrostatics '{model}' is for slabs; bulk uses 'background'"]
        if charge == 0:
            return []
        corr = value.get("correction", "none")
        calc_kwargs["electrostatics"] = "background"
        settings["electrostatics"] = "3D periodic, compensating background"
        if corr == "makov_payne":
            eps = float(value.get("epsilon", 0))
            if eps < 1:
                return ["makov_payne needs 'epsilon' >= 1"]
            if task == "optimize_cell":
                return ["the Makov-Payne correction cannot be used for optimize_cell"]
            settings["charge correction"] = {"method": "makov_payne", "epsilon": eps}
        elif corr == "none":
            warnings.append(f"charge {charge:+d} in a periodic cell without a "
                            "finite-size correction: energies depend on the cell "
                            "size (error of order q^2/(2 eps L))")
        else:
            return ["correction must be 'none' or 'makov_payne'"]
        return []
    model = model or ("dipole_correction" if charge == 0 else None)
    if charge != 0 and model != "electrode":
        return ["a charged slab needs electrostatics model 'electrode' (a "
                "countercharge); without one its energy depends on the vacuum"]
    if model not in ("dipole_correction", "none", "analytic", "electrode"):
        return [f"electrostatics '{model}' does not apply to a slab"]
    calc_kwargs["electrostatics"] = model
    settings["electrostatics"] = model
    if model == "electrode":
        gap = float(value.get("electrode_gap_A", 0))
        pot = float(value.get("electrode_potential_V", 0.0))
        if gap < 2.0:
            return ["electrode_gap_A must be at least 2 A"]
        calc_kwargs.update(electrode_gap=gap, electrode_potential=pot)
        settings["electrostatics"] = (f"electrode {gap:g} A above the top layer at "
                                      f"{pot:g} V")
    return []


def _render_and_check(plan: Plan) -> Optional[str]:
    """Render the input and let CP2K parse it. Returns a problem or None."""
    calc = None
    try:
        kw = dict(plan.calc_kwargs)
        kw.setdefault("cutoff", 300)
        calc = CP2KCalculator(plan.atoms, charge=plan.settings["charge"],
                              multiplicity=plan.settings["multiplicity"], **kw)
        calc.write_input(plan.atoms)
        plan.input_text = Path(calc._wkdir, "cp2k.inp").read_text()
        argv = calc._argv
        if not shutil.which(argv[0]):
            plan.input_check = f"not checked ({argv[0]} not found)"
            plan.warnings.append(f"CP2K executable '{argv[0]}' was not found")
            return None
        try:
            proc = subprocess.run([*argv[:-1], "--check", argv[-1]], cwd=calc._wkdir,
                                  capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            plan.input_check = f"not checked ({type(exc).__name__})"
            return None
        if "SUCCESS" not in proc.stdout:
            reason = parse_cp2k_abort(proc.stdout) or proc.stdout[-400:]
            return f"CP2K rejects the input: {reason}"
        plan.input_check = "parsed by cp2k --check"
        return None
    except Exception as exc:  # noqa: BLE001 - reported to the agent
        return f"{type(exc).__name__}: {exc}"
    finally:
        if calc is not None:
            keep, calc._keep_scratch = calc._keep_scratch, False
            calc.cleanup()
            calc._keep_scratch = keep
