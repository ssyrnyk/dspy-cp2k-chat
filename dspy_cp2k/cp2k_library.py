"""What the installed CP2K offers for each element: basis sets and potentials.

The agent chooses; this module lists what exists (read from CP2K's own data
files) and refuses combinations that cannot be right, so a plausible-sounding
but invented basis-set name never reaches a calculation.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASIS_FILES = ("BASIS_MOLOPT", "BASIS_MOLOPT_UZH", "BASIS_MOLOPT_UCL",
               "BASIS_MOLOPT_LnPP1", "BASIS_MOLOPT_LnPP2", "BASIS_MOLOPT_AcPP1",
               "BASIS_MOLOPT_AcPP2", "BASIS_AUG_MOLOPT", "BASIS_ccGRB_UZH",
               "GTH_BASIS_SETS", "BASIS_ADMM", "BASIS_ADMM_MOLOPT",
               "BASIS_ADMM_UZH")
POTENTIAL_FILES = ("GTH_POTENTIALS", "POTENTIAL_UZH", "GTH_SOC_POTENTIALS",
                   "LnPP1_POTENTIALS", "LnPP2_POTENTIALS", "AcPP1_POTENTIALS",
                   "AcPP2_POTENTIALS")
_SHELLS = "spdfghi"


class LibraryError(RuntimeError):
    """CP2K's data files cannot be found or read."""


@dataclass(frozen=True)
class Basis:
    element: str
    names: Tuple[str, ...]
    file: str
    q: Optional[int]          # valence electrons it was made for, if stated
    shells: str               # e.g. "2s2p2d1f"
    nfunctions: int
    max_exponent: float
    auxiliary: bool           # not an orbital basis for GTH calculations

    @property
    def name(self) -> str:
        """The least ambiguous name (the one stating the valence charge)."""
        return next((n for n in self.names if re.search(r"-q\d+$", n)), self.names[0])


@dataclass(frozen=True)
class Potential:
    element: str
    names: Tuple[str, ...]
    file: str
    q: int
    valence: Tuple[int, ...]  # electrons per l
    soc: bool

    @property
    def functional(self) -> str:
        m = re.match(r"(?:GTH|LnPP\d|AcPP\d)-([A-Za-z0-9]+)", self.names[0])
        return m.group(1).upper() if m else ""


def data_dir() -> Path:
    path = os.environ.get("CP2K_DATA_DIR")
    if not path:
        raise LibraryError(
            "CP2K_DATA_DIR is not set; point it at CP2K's 'data' directory")
    if not (Path(path) / "GTH_POTENTIALS").exists():
        raise LibraryError(f"no GTH_POTENTIALS in CP2K_DATA_DIR={path}")
    return Path(path)


_HEADER = re.compile(r"^\s*([A-Z][a-z]?)\s+([A-Za-z]\S*(?:\s+\S+)*)\s*$")


def _charge_in_name(names) -> Optional[int]:
    for name in names:
        m = re.search(r"-q(\d+)$", name)
        if m:
            return int(m.group(1))
    return None


def _lines(path: Path) -> List[str]:
    return [ln.split("#", 1)[0].rstrip()
            for ln in path.read_text(errors="replace").splitlines()]


def _parse_basis_file(path: Path) -> List[Basis]:
    lines = [ln for ln in _lines(path) if ln.strip()]
    out, i = [], 0
    while i < len(lines):
        m = _HEADER.match(lines[i])
        i += 1
        if not m:
            continue
        element, names = m.group(1), tuple(m.group(2).split())
        try:
            nsets = int(lines[i].split()[0])
            i += 1
            shells, exps = {}, []
            for _ in range(nsets):
                head = [int(x) for x in lines[i].split()]
                _, lmin, lmax, nexp, *counts = head
                for off, count in enumerate(counts[: lmax - lmin + 1]):
                    shells[lmin + off] = shells.get(lmin + off, 0) + count
                exps += [float(ln.split()[0]) for ln in lines[i + 1:i + 1 + nexp]]
                i += 1 + nexp
        except (ValueError, IndexError):
            continue  # not a basis block we understand
        out.append(Basis(
            element, names, path.name, _charge_in_name(names),
            "".join(f"{n}{_SHELLS[l]}" for l, n in sorted(shells.items()) if n),
            sum(n * (2 * l + 1) for l, n in shells.items()),
            max(exps) if exps else 0.0,
            # ADMM sets, all-electron sets and diffuse-only supplements cannot
            # serve as the orbital basis of a pseudopotential calculation.
            path.name.startswith("BASIS_ADMM")
            or any(re.search(r"-ae(-|$)", n) for n in names)
            or names[0].startswith("aug-cc"),
        ))
    return out


def _parse_potential_file(path: Path) -> List[Potential]:
    lines = [ln for ln in _lines(path) if ln.strip()]
    out = []
    for i, line in enumerate(lines[:-1]):
        m = _HEADER.match(line)
        if not m or not re.fullmatch(r"[\s\d]+", lines[i + 1]):
            continue
        valence = tuple(int(x) for x in lines[i + 1].split())
        soc = i + 3 < len(lines) and lines[i + 3].split()[-1:] == ["SOC"]
        out.append(Potential(m.group(1), tuple(m.group(2).split()), path.name,
                             sum(valence), valence, soc))
    return out


@lru_cache(maxsize=4)
def _library(root: str) -> Tuple[Tuple[Basis, ...], Tuple[Potential, ...]]:
    bases: List[Basis] = []
    pots: List[Potential] = []
    for name in BASIS_FILES:
        if (Path(root) / name).exists():
            bases += _parse_basis_file(Path(root) / name)
    for name in POTENTIAL_FILES:
        if (Path(root) / name).exists():
            pots += _parse_potential_file(Path(root) / name)
    return tuple(bases), tuple(pots)


def bases_for(element: str) -> List[Basis]:
    return [b for b in _library(str(data_dir()))[0] if b.element == element]


def potentials_for(element: str) -> List[Potential]:
    return [p for p in _library(str(data_dir()))[1] if p.element == element]


def options(element: str, functional: str = "", include_auxiliary: bool = False
            ) -> Dict:
    """Everything usable for ``element``, optionally for one functional family."""
    family = _family(functional)
    pots = [p for p in potentials_for(element)
            if not family or p.functional in family]
    charges = {p.q for p in pots}
    return {
        "element": element,
        "potentials": [
            {"name": p.names[0], "file": p.file, "valence_electrons": p.q,
             "electrons_per_l": dict(zip(_SHELLS, p.valence)), "spin_orbit": p.soc}
            for p in pots],
        "bases": [
            {"name": b.name, "file": b.file, "for_valence_electrons": b.q,
             "shells": b.shells, "functions_per_atom": b.nfunctions,
             "largest_exponent": round(b.max_exponent, 2),
             **({"auxiliary": True} if b.auxiliary else {})}
            for b in bases_for(element)
            if (include_auxiliary or not b.auxiliary)
            and (b.q is None or b.q in charges)],
    }


def _family(functional: str) -> Tuple[str, ...]:
    """Potential families consistent with a functional ('' = no filter)."""
    f = functional.upper().replace("-", "")
    if f in ("PBE", "REVPBE", "PBESOL", "RPBE"):
        return ("PBE", "GGA")
    if f in ("PBE0", "HSE06", "HSE"):
        return ("PBE0", "HYB", "PBE", "GGA")
    if f in ("SCAN", "R2SCAN", "RSCAN"):
        return ("SCAN", "MGGA", "PBE")
    if f in ("BLYP", "B3LYP"):
        return ("BLYP",)
    if f in ("BP", "BP86"):
        return ("BP",)
    if f in ("LDA", "PADE"):
        return ("PADE", "LDA")
    return ()


def check_kind(element: str, basis: str, potential: str, potential_file: str = "",
               functional: str = ""
               ) -> Tuple[Optional[Basis], Optional[Potential], List[str], List[str]]:
    """Return (basis, potential, errors, warnings) for one element's choice."""
    errors: List[str] = []
    warnings: List[str] = []
    found_b = [b for b in bases_for(element) if basis in b.names]
    found_p = [p for p in potentials_for(element) if potential in p.names
               and (not potential_file or p.file == potential_file)]
    if not found_b:
        errors.append(f"{element}: no basis set named '{basis}' is installed")
    if not found_p:
        where = f" in {potential_file}" if potential_file else ""
        errors.append(f"{element}: no potential named '{potential}'{where}")
    b = found_b[0] if found_b else None
    p = found_p[0] if found_p else None
    if b and b.auxiliary:
        errors.append(f"{element}: '{basis}' is an auxiliary, all-electron or "
                      "diffuse-only set, not an orbital basis for GTH potentials")
    if b and p:
        if b.q is not None and b.q != p.q:
            errors.append(f"{element}: basis '{basis}' is for {b.q} valence "
                          f"electrons but '{potential}' has {p.q}")
        family = _family(functional)
        if family and p.functional not in family:
            warnings.append(f"{element}: potential '{potential}' was made for "
                            f"{p.functional}, not {functional}")
    return b, p, errors, warnings
