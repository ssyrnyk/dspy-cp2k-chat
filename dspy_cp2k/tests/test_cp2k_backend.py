"""Tests for the CP2K backend.

The first half checks parsing and input generation and needs no CP2K. The second
half runs a real CP2K and checks forces and stress against finite differences of
the energy; it is skipped unless a binary is found (``$DSPY_CP2K_BINARY``,
``cp2k.psmp``, ``cp2k.ssmp`` or ``cp2k``). CP2K must be able to find its data
files, so set ``$CP2K_DATA_DIR`` if your build needs it.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import numpy as np
import sys

import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import CalculatorSetupError
from ase.units import Bohr, Hartree, bar

from dspy_cp2k import calculator as C
from dspy_cp2k import structure_sources as sources
from dspy_cp2k.calculator import CP2KCalculator, CP2KError

OLD_OUTPUTS = (Path(__file__).resolve().parents[2] / "cp2k_tools" / "tests" / "outputs")


def find_cp2k():
    for name in (os.environ.get("DSPY_CP2K_BINARY"), "cp2k.psmp", "cp2k.ssmp", "cp2k"):
        if name and shutil.which(name.split()[0]):
            return name.split()
    return None


CP2K = find_cp2k()
needs_cp2k = pytest.mark.skipif(CP2K is None, reason="no CP2K binary found")

NEW_OUTPUT = """
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]             -1.157772547330537

 FORCES| Atomic forces [hartree/bohr]
 FORCES|   Atom     x               y               z               |f|
 FORCES|      1  5.69958844E-02 -5.18982238E-12 -5.18950721E-12   5.69958844E-02
 FORCES|      2 -5.69958844E-02  5.15042143E-12  5.15078501E-12   5.69958844E-02
 FORCES| Sum    -2.66375810E-12 -3.94009506E-14 -3.87222012E-14
 FORCES| Total atomic force                                       2.66433089E-12

 STRESS| Analytical stress tensor [bar]
 STRESS|                        x                   y                   z
 STRESS|      x       -1.74122902754E+04  -3.90091899677E-06  -3.90092196058E-06
 STRESS|      y       -3.90091899677E-06  -5.73295573150E+02  -1.47789689853E-05
 STRESS|      z       -3.90092196058E-06  -1.47789689853E-05  -5.73295573150E+02
 STRESS| 1/3 Trace                                            -6.18629380725E+03
"""

OLD_OUTPUT = """
 ENERGY| Total FORCE_EVAL ( QS ) energy [a.u.]:              -31.297885372784119

 ATOMIC FORCES in [a.u.]

 # Atom   Kind   Element          X              Y              Z
      1      1      Si          0.01000000     0.02000000     0.03000000
      2      1      Si         -0.01000000    -0.02000000    -0.03000000
 SUM OF ATOMIC FORCES           0.00000000     0.00000000     0.00000000     0.0

 STRESS TENSOR [GPa]

            X               Y               Z
  X       1.00000000      0.00000000      0.00000000
  Y       0.00000000      2.00000000      0.00000000
  Z       0.00000000      0.00000000      3.00000000
"""


def make(atoms, tmp_path, **kwargs):
    return CP2KCalculator(atoms, workdir_root=str(tmp_path), keep_scratch=True,
                          **kwargs)


def render(atoms, tmp_path, **kwargs):
    calc = make(atoms, tmp_path, **kwargs)
    calc.write_input(atoms)
    return calc, Path(calc._wkdir, "cp2k.inp").read_text()


def cell_from_input(text):
    block = text[text.index("&CELL"):text.index("&END CELL")]
    return np.array([[float(x) for x in m.split()]
                     for m in re.findall(r"^\s*[ABC] (.*)$", block, re.M)])


# --------------------------------------------------------------------------- #
#  Parsing
# --------------------------------------------------------------------------- #
def test_parse_new_format_converts_units(tmp_path):
    out = tmp_path / "out"
    out.write_text(NEW_OUTPUT)
    res = make(Atoms("H2"), tmp_path)._parse_output(str(out), natoms=2)
    assert res.energy == pytest.approx(-1.157772547330537 * Hartree, rel=1e-6)
    assert res.forces[0][0] == pytest.approx(5.69958844e-2 * Hartree / Bohr, rel=1e-6)
    # Opposite sign convention, bar -> eV/A^3.
    assert res.stress[0] == pytest.approx(1.74122902754e4 * bar, rel=1e-6)
    assert res.converged and res.warnings == []


def test_parse_old_format():
    assert C.parse_cp2k_energy(OLD_OUTPUT) == pytest.approx(-31.297885372784119)
    np.testing.assert_allclose(C.parse_cp2k_forces(OLD_OUTPUT),
                               [[.01, .02, .03], [-.01, -.02, -.03]])
    np.testing.assert_allclose(np.diag(C.parse_cp2k_stress(OLD_OUTPUT)),
                               np.array([1, 2, 3]) * 1e4 * bar, rtol=1e-6)


@pytest.mark.parametrize("name, energy, natoms", [
    ("BANDS_output_v5.1.out", -7.944253454494698, 2),
    ("BANDS_output_v8.1.out", -7.944253454478329, 2),
    ("Si_bulk8.out", -31.297885372784119, 8),
])
def test_parse_real_old_outputs(name, energy, natoms):
    path = OLD_OUTPUTS / name
    if not path.exists():
        pytest.skip("vendored outputs not available")
    text = path.read_text(errors="replace")
    assert C.parse_cp2k_energy(text) == pytest.approx(energy)
    assert C.parse_cp2k_forces(text).shape == (natoms, 3)


def test_parse_uses_last_block():
    later = NEW_OUTPUT.replace("-1.157772547330537", "-2.000000000000000")
    assert C.parse_cp2k_energy(NEW_OUTPUT + later) == -2.0


def test_parse_abort_reason():
    border = " " + "*" * 79
    below = "\n".join([
        border,
        " *  /   \\" + " " * 70 + "*",
        " * [ABORT]" + " " * 69 + "*",
        " *  \\___/                LSD: try to use a different multiplicity              *",
        " *  O/|      path: /opt/data" + " " * 50 + " *",
        border, " ===== Routine Calling Stack ====="])
    assert C.parse_cp2k_abort(below) == (
        "LSD: try to use a different multiplicity path: /opt/data")
    beside = border + "\n * [ABORT]        no value was given, File:      *\n" + border
    assert C.parse_cp2k_abort(beside) == "no value was given, File:"
    assert C.parse_cp2k_abort("all fine") == ""


def test_unknown_unit_is_an_error_not_a_guess():
    with pytest.raises(CP2KError):
        C.parse_cp2k_forces(NEW_OUTPUT.replace("hartree/bohr", "eV/angstrom"))


def test_wrong_number_of_forces_is_rejected(tmp_path):
    out = tmp_path / "out"
    out.write_text(NEW_OUTPUT)
    res = make(Atoms("H2"), tmp_path)._parse_output(str(out), natoms=3)
    assert res.forces is None and res.warnings


# --------------------------------------------------------------------------- #
#  Input generation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["Si", "GaN", "TiO2"])
def test_cell_is_written_exactly(name, tmp_path):
    atoms = sources.fetch_sample(name).atoms
    _, text = render(atoms, tmp_path)
    np.testing.assert_allclose(cell_from_input(text), atoms.cell.array, atol=1e-9)
    assert "{{" not in text


def test_cell_follows_the_atoms(tmp_path):
    atoms = bulk("Si")
    calc = make(atoms, tmp_path)
    strained = atoms.copy()
    strained.set_cell(atoms.cell * 1.1, scale_atoms=True)
    calc.write_input(strained)
    text = Path(calc._wkdir, "cp2k.inp").read_text()
    np.testing.assert_allclose(cell_from_input(text), strained.cell.array, atol=1e-9)


def test_neutral_slab_uses_dipole_correction_not_2d_poisson(tmp_path):
    atoms = Atoms("HCl", [[2, 2, 8], [2, 2, 9.28]], cell=[5, 5, 18], pbc=(1, 1, 0))
    _, text = render(atoms, tmp_path)
    assert "SURFACE_DIPOLE_CORRECTION .TRUE." in text
    assert "SURF_DIP_DIR Z" in text
    assert "PERIODIC XYZ" in text and "PERIODIC XY\n" not in text
    assert "STRESS_TENSOR NONE" in text


def test_charged_slab_needs_a_countercharge(tmp_path):
    atoms = Atoms("HCl", [[2, 2, 8], [2, 2, 9.28]], cell=[5, 5, 18], pbc=(1, 1, 0))
    with pytest.raises(C.CalculatorSetupError, match="countercharge"):
        render(atoms, tmp_path, charge=1)
    for model in ("dipole_correction", "none", "analytic"):
        with pytest.raises(C.CalculatorSetupError, match="countercharge"):
            render(atoms, tmp_path, charge=1, electrostatics=model)


def test_electrode_holds_the_countercharge(tmp_path):
    atoms = Atoms("HCl", [[2, 2, 8], [2, 2, 9.28]], cell=[5, 5, 18], pbc=(1, 1, 0))
    _, text = render(atoms, tmp_path, charge=1, electrostatics="electrode",
                     electrode_gap=4.0, electrode_potential=0.5)
    assert "POISSON_SOLVER IMPLICIT" in text and "MIXED_PERIODIC" in text
    assert "INTERCEPT 13.280000" in text and "V_D 0.500000" in text
    assert "X_XTNT 0.0 5.00000" in text and "Y_XTNT 0.0 5.00000" in text
    assert "SURFACE_DIPOLE_CORRECTION .FALSE." in text
    _, wrapped = render(atoms, tmp_path, charge=1, electrostatics="electrode",
                        electrode_gap=9.0)        # past the top: wraps below
    assert "INTERCEPT 0.280000" in wrapped
    with pytest.raises(C.CalculatorSetupError, match="at least 2 A"):
        render(atoms, tmp_path, charge=1, electrostatics="electrode",
               electrode_gap=15.0)
    from ase.build import fcc111
    slab = fcc111("Cu", (1, 2, 3), a=3.61, vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    _, cu = render(slab, tmp_path, charge=-2, electrostatics="electrode")
    b = slab.cell[1, 1]
    y_extent = float(cu.split("Y_XTNT 0.0 ")[1].split()[0])
    assert y_extent <= b and b - y_extent < 1e-4      # never past the cell edge
    hexagonal = Atoms("HCl", [[0, 0, 6], [0.3, 0, 7.45]], cell=HEX, pbc=(1, 1, 0))
    with pytest.raises(C.CalculatorSetupError, match="rectangular"):
        render(hexagonal, tmp_path, charge=1, electrostatics="electrode")


@pytest.mark.parametrize("model, expect", [
    ("none", ["SURFACE_DIPOLE_CORRECTION .FALSE.", "POISSON_SOLVER PERIODIC"]),
    ("analytic", ["SURFACE_DIPOLE_CORRECTION .FALSE.", "PERIODIC XY\n",
                  "POISSON_SOLVER ANALYTIC"]),
    ("dipole_correction", ["SURFACE_DIPOLE_CORRECTION .TRUE.", "SURF_DIP_DIR Z"]),
])
def test_neutral_slab_models(tmp_path, model, expect):
    atoms = Atoms("HCl", [[2, 2, 8], [2, 2, 9.28]], cell=[5, 5, 18], pbc=(1, 1, 0))
    _, text = render(atoms, tmp_path, electrostatics=model)
    for e in expect:
        assert e in text


def test_slab_models_are_refused_elsewhere(tmp_path):
    with pytest.raises(C.CalculatorSetupError, match="for slabs"):
        render(bulk("Si"), tmp_path, electrostatics="dipole_correction")
    with pytest.raises(C.CalculatorSetupError, match="molecule"):
        render(Atoms("H2", [[0, 0, 0], [0, 0, 0.74]]), tmp_path,
               electrostatics="electrode")


def test_molecule_gets_a_large_enough_box(tmp_path):
    atoms = Atoms("HCl", [[0, 0, 0], [0, 0, 1.28]])
    calc, text = render(atoms, tmp_path)
    assert "PERIODIC NONE" in text and "POISSON_SOLVER MT" in text
    needed = 2 * (np.ptp(atoms.positions, axis=0) + 6)
    assert (np.diag(cell_from_input(text)) >= needed).all()
    # A small move must not change the box or the shift (grid noise).
    before = calc._box
    moved = atoms.copy()
    moved.positions[1, 2] += 0.05
    calc.write_input(moved)
    assert calc._box is before


@pytest.mark.parametrize("cell, pbc", [
    ([5, 5, 20], (1, 0, 0)),                          # wire
    ([5, 5, 0], (1, 1, 0)),                           # slab without vacuum
    ([5, 5, 2], (1, 1, 0)),                           # slab with too little
    ([[5, 0, 1], [0, 5, 0], [0, 0, 20]], (1, 1, 0)),  # normal not along z
    ([5, 5, 0], (1, 1, 1)),                           # zero volume
])
def test_unsupported_boundary_conditions_are_refused(cell, pbc, tmp_path):
    atoms = Atoms("H", [[0, 0, 0]], cell=cell, pbc=pbc)
    with pytest.raises(CalculatorSetupError):
        render(atoms, tmp_path)


def test_abc_template_refuses_skewed_cells(tmp_path):
    with pytest.raises(CalculatorSetupError):
        render(bulk("Si"), tmp_path, template="ABC {{ABC}}")


def test_kpoints_switch_off_ot(tmp_path):
    section = C.CP2KSECTIONS.kpoints_section("MONKHORST-PACK", (2, 2, 2))
    _, text = render(bulk("Si"), tmp_path, kpoints_section=section)
    assert "&OT  .FALSE." in text and "&DIAGONALIZATION ON" in text


def test_own_mixing_replaces_the_default(tmp_path):
    section = C.CP2KSECTIONS.kpoints_section("MONKHORST-PACK", (2, 2, 2))
    _, text = render(bulk("Si"), tmp_path, kpoints_section=section,
                     scf_extra="&MIXING\n ALPHA 0.1\n&END MIXING")
    assert text.count("&MIXING") == 1 and "ALPHA 0.1" in text


def test_user_overrides_win(tmp_path):
    atoms = Atoms("HCl", [[2, 2, 8], [2, 2, 9.28]], cell=[5, 5, 18], pbc=(1, 1, 0))
    _, text = render(atoms, tmp_path, surface_dipole_correction=".FALSE.")
    assert "SURFACE_DIPOLE_CORRECTION .FALSE." in text


def test_failure_raises_with_reason(tmp_path):
    script = tmp_path / "fake cp2k"
    script.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    script.chmod(0o755)
    atoms = bulk("Si")
    atoms.calc = make(atoms, tmp_path, binary=[str(script)])
    with pytest.raises(CP2KError, match="code 3: boom"):
        atoms.get_potential_energy()


# --------------------------------------------------------------------------- #
#  Real CP2K
# --------------------------------------------------------------------------- #
def run(atoms, tmp_path, **kwargs):
    kwargs.setdefault("cutoff", 300)
    atoms = atoms.copy()
    atoms.calc = make(atoms, tmp_path, binary=CP2K, **kwargs)
    return atoms


def check_force(atoms, index, axis, h=0.01, tol=0.01):
    force = atoms.get_forces()[index, axis]
    energies = []
    x0 = atoms.positions[index, axis]
    for sign in (1, -1):
        atoms.positions[index, axis] = x0 + sign * h
        energies.append(atoms.get_potential_energy())
    atoms.positions[index, axis] = x0
    numeric = -(energies[0] - energies[1]) / (2 * h)
    assert abs(force) > 0.2  # otherwise the check proves nothing
    assert force == pytest.approx(numeric, abs=tol)


@needs_cp2k
def test_real_forces_skewed_crystal(tmp_path):
    atoms = bulk("Si")
    atoms.positions[1] += [0.12, 0.05, 0.0]
    check_force(run(atoms, tmp_path), 1, 0)


@needs_cp2k
def test_real_forces_with_kpoints(tmp_path):
    atoms = bulk("Si")
    atoms.positions[1] += [0.12, 0.05, 0.0]
    section = C.CP2KSECTIONS.kpoints_section("MONKHORST-PACK", (2, 2, 2))
    check_force(run(atoms, tmp_path, kpoints_section=section), 1, 0)


@needs_cp2k
def test_real_forces_molecule(tmp_path):
    check_force(run(Atoms("H2", [[0, 0, 0], [0, 0, 0.9]]), tmp_path, cutoff=200), 0, 2)


HEX = [[4, 0, 0], [-2, 2 * 3 ** 0.5, 0], [0, 0, 14]]


@needs_cp2k
def test_real_forces_neutral_slab(tmp_path):
    atoms = Atoms("HCl", [[0, 0, 6], [0.3, 0, 7.45]], cell=HEX, pbc=(1, 1, 0))
    check_force(run(atoms, tmp_path), 0, 2)


@needs_cp2k
def test_real_forces_charged_slab_with_electrode(tmp_path):
    # Closed-shell H3O+ with one bond stretched, below a grounded electrode.
    atoms = Atoms("OH3", [[2, 2, 7], [2.94, 2, 7.3], [1.53, 2.81, 7.3],
                          [1.48, 1.10, 7.35]], cell=[4, 4, 16], pbc=(1, 1, 0))
    check_force(run(atoms, tmp_path, charge=1, electrostatics="electrode",
                    electrode_gap=4.0), 3, 1)


@needs_cp2k
@pytest.mark.parametrize("name, a", [("Cu", 3.61), ("Pt", 3.92)])
def test_real_forces_metal_with_smearing(name, a, tmp_path):
    # Two-atom body-centred tetragonal description of fcc, one atom displaced.
    b = a / 2 ** 0.5
    atoms = Atoms([name] * 2, [[0, 0, 0], [b / 2 + 0.15, b / 2, a / 2]],
                  cell=[b, b, a], pbc=True)
    smear = ("ADDED_MOS 20 20\n      &SMEAR ON\n        METHOD FERMI_DIRAC\n"
             "        ELECTRONIC_TEMPERATURE [K] 1000\n      &END SMEAR")
    section = C.CP2KSECTIONS.kpoints_section("MONKHORST-PACK", (2, 2, 2))
    check_force(run(atoms, tmp_path, cutoff=500, smearsection=smear,
                    kpoints_section=section), 1, 0, tol=0.03)


@needs_cp2k
def test_real_stress(tmp_path):
    # Cheap and anisotropic: checks value, sign and Voigt order.
    cell = np.array([[4.2, 0, 0], [0.6, 4.4, 0], [0.2, 0.5, 4.6]])
    atoms = run(Atoms("HCl", [[0, 0, 0], [0.9, 0.5, 0.75]], cell=cell, pbc=True),
                tmp_path, cutoff=800)
    stress = atoms.get_stress()
    volume = atoms.get_volume()
    eps = 0.004
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
        energies = []
        for sign in (1, -1):
            strain = np.eye(3)
            strain[i, j] += sign * eps / 2
            strain[j, i] += sign * eps / 2
            strained = atoms.copy()
            strained.calc = atoms.calc
            strained.set_cell(cell @ strain, scale_atoms=True)
            energies.append(strained.get_potential_energy())
        numeric = (energies[0] - energies[1]) / (2 * eps * volume)
        assert stress[k] == pytest.approx(numeric, abs=0.0015), (i, j)
    assert np.abs(stress).max() > 0.01


@needs_cp2k
def test_real_wavefunction_stays_in_scratch(tmp_path, monkeypatch):
    here = tmp_path / "cwd"
    here.mkdir()
    monkeypatch.chdir(here)
    atoms = run(Atoms("H2", [[0, 0, 0], [0, 0, 0.8]], cell=[6, 6, 6], pbc=True),
                tmp_path)
    atoms.get_potential_energy()
    assert list(here.iterdir()) == []
    assert list(Path(atoms.calc._wkdir).glob("*.wfn"))


@needs_cp2k
def test_real_forces_need_no_second_run(tmp_path):
    atoms = run(Atoms("H2", [[0, 0, 0], [0, 0, 0.8]], cell=[6, 6, 6], pbc=True),
                tmp_path)
    atoms.get_potential_energy()
    atoms.calc._argv = ["/nonexistent"]
    assert atoms.get_forces().shape == (2, 3)


@needs_cp2k
def test_real_reuse_with_different_atoms(tmp_path):
    h2 = run(Atoms("H2", [[0, 0, 0], [0, 0, 0.8]], cell=[6, 6, 6], pbc=True), tmp_path)
    h2.get_potential_energy()
    hcl = Atoms("HCl", [[0, 0, 0], [0, 0, 1.3]], cell=[6, 6, 6], pbc=True)
    hcl.calc = h2.calc
    assert hcl.get_potential_energy() < h2.calc.results["energy"] + 1e-9
    assert hcl.get_forces().shape == (2, 3)


@needs_cp2k
def test_real_slab_energy_does_not_depend_on_vacuum(tmp_path):
    energies = []
    for height in (14, 20):
        z = height / 2
        atoms = Atoms("ClH", [[2.5, 2.5, z - .64], [2.5, 2.5, z + .64]],
                      cell=[5, 5, height], pbc=(1, 1, 0))
        energies.append(run(atoms, tmp_path).get_potential_energy())
    assert energies[0] == pytest.approx(energies[1], abs=0.002)


@needs_cp2k
def test_real_molecule_energy_does_not_depend_on_box(tmp_path):
    atoms = Atoms("H2", [[0, 0, 0], [0, 0, 0.74]])
    big = atoms.copy()
    big.set_cell([18, 18, 18])
    e = [run(a, tmp_path, cutoff=200).get_potential_energy() for a in (atoms, big)]
    assert e[0] == pytest.approx(e[1], abs=0.005)


@needs_cp2k
def test_real_abort_reason_is_reported(tmp_path):
    atoms = Atoms("H", [[0, 0, 0]], cell=[6, 6, 6], pbc=True)  # odd electrons
    with pytest.raises(CP2KError, match="(?i)multiplicity"):
        run(atoms, tmp_path).get_potential_energy()


# --------------------------------------------------------------------------- #
#  Tight binding (tblite) through CP2K
# --------------------------------------------------------------------------- #
def test_tight_binding_input(tmp_path):
    from ase.build import molecule
    _, text = render(molecule("H2O"), tmp_path, method="gfn2")
    assert "GFN_TYPE TBLITE" in text and "METHOD GFN2" in text
    assert "PERIODIC NONE" in text and "&KIND" not in text and "&MGRID" not in text
    assert "ELECTRONIC_TEMPERATURE [K] 300" in text and "DAMPING 0.1" in text
    with pytest.raises(C.CalculatorSetupError, match="neutral periodic"):
        render(bulk("Si"), tmp_path, method="GFN1", charge=1)
    with pytest.raises(C.CalculatorSetupError, match="DFT option"):
        render(bulk("Si"), tmp_path, method="GFN1", electrostatics="electrode")
    with pytest.raises(C.CalculatorSetupError, match="method must be"):
        render(bulk("Si"), tmp_path, method="PM7")


@needs_cp2k
def test_real_tight_binding_water_matches_standalone_xtb(tmp_path):
    from ase.build import molecule
    atoms = molecule("H2O")
    atoms.calc = C.make_calculator(atoms, backend="cp2k-tb", workdir_root=str(tmp_path))
    # GFN2-xTB energy of ASE's water from the standalone xtb program, 6.7.1
    assert atoms.get_potential_energy() == pytest.approx(-137.968, abs=0.01)


@needs_cp2k
def test_real_forces_tight_binding_periodic(tmp_path):
    atoms = bulk("Si", "diamond", a=5.43, cubic=False)
    atoms.positions[1] += [0.08, 0.0, -0.05]
    section = C.CP2KSECTIONS.kpoints_section("MONKHORST-PACK", (3, 3, 3))
    check_force(run(atoms, tmp_path, method="GFN2", kpoints_section=section), 1, 0,
                tol=0.03)


_GOOD_OUTPUT = """\
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]             -8.394740017944203
 FORCES| Atomic forces [hartree/bohr]
 FORCES|   Atom     x               y               z               |f|
 FORCES|      1  4.74926877E-05 -5.05460597E-05  2.89187516E-03   2.89270676E-03
 FORCES|      2  2.49768896E-05  1.09936572E-05 -2.50793577E-03   2.50808423E-03
 FORCES|      3  1.78443126E-04 -1.32310864E-04  2.43188514E-03   2.44201013E-03
 FORCES|      4 -2.50912704E-04  1.71863266E-04 -2.81582453E-03   2.83220090E-03
 FORCES| Sum    -6.28837260E-18  1.87838026E-17  1.79543880E-16
"""
_STUCK_OUTPUT = """\
 *  \\\\___/            SCF run NOT converged. To continue the calculation          *
"""


def _fake_cp2k(tmp_path):
    """A stand-in for CP2K: stuck when started from a restart file, fine
    from a fresh guess; it leaves a restart file behind after each run."""
    script = tmp_path / "fake_cp2k.py"
    script.write_text(f"""import sys, pathlib
here = pathlib.Path('.')
stuck = any(here.glob('*RESTART.wfn*'))
(here / 'cp2k-RESTART.wfn').write_text('x')
sys.stdout.write({_STUCK_OUTPUT!r} if stuck else {_GOOD_OUTPUT!r})
sys.exit(6 if stuck else 0)
""")
    return [sys.executable, str(script)]


def test_unconverged_scf_is_repeated_from_a_fresh_guess(tmp_path):
    atoms = bulk("GaN", "wurtzite", a=3.19, c=5.19)
    calc = C.CP2KCalculator(atoms, workdir_root=str(tmp_path), keep_scratch=True,
                            method="GFN2", binary=_fake_cp2k(tmp_path))
    atoms.calc = calc
    e1 = atoms.get_potential_energy()                 # fresh: fine
    atoms.positions[0, 2] += 0.05
    e2 = atoms.get_potential_energy()                 # restart: stuck, then retried
    assert e1 == pytest.approx(e2)
    assert calc._retries == 1
    assert any("fresh guess" in w for w in calc.calc_result().warnings)
