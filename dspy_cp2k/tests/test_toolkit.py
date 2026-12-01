"""Tests for the dspy_cp2k toolkit.

These tests run entirely with the mock backend and the built-in sample
structures, so they need no network, no API key, and no CP2K binary. A couple of
tests are marked to use xtb only if it is available on ``$PATH``.
"""

from __future__ import annotations

import copy
import shutil

import numpy as np
import pytest

from dspy_cp2k import configure, tools
from dspy_cp2k.calculator import (
    CP2KCalculator,
    CP2KSECTIONS,
    MockCalculator,
    XTBCalculator,
    make_calculator,
)
from dspy_cp2k.harness import ScriptedAgent, Step, dspy_available, tool_manifest
from dspy_cp2k import structure_sources as sources

HAS_XTB = shutil.which("xtb") is not None


@pytest.fixture(autouse=True)
def _mock_backend():
    configure(backend="mock")
    yield
    configure(backend="mock")


# --------------------------------------------------------------------------- #
#  Config
# --------------------------------------------------------------------------- #
def test_configure_unknown_key_raises():
    with pytest.raises(TypeError):
        configure(not_a_real_key=1)


def test_configure_updates_backend():
    cfg = configure(backend="xtb")
    assert cfg.backend == "xtb"


# --------------------------------------------------------------------------- #
#  Factory / classes
# --------------------------------------------------------------------------- #
def test_make_calculator_selects_backend():
    atoms = sources.fetch_sample("Si").atoms
    assert isinstance(make_calculator(atoms, backend="mock"), MockCalculator)
    assert isinstance(make_calculator(atoms, backend="cp2k"), CP2KCalculator)
    assert isinstance(make_calculator(atoms, backend="xtb"), XTBCalculator)
    with pytest.raises(ValueError):
        make_calculator(atoms, backend="nonsense")


def test_cp2k_kinds_for_elements():
    section = CP2KSECTIONS.kinds_for(["Ga", "N", "H"])
    assert "&KIND Ga" in section
    assert "&KIND N" in section
    assert "&KIND H" in section


def test_cp2k_kinds_unknown_element():
    with pytest.raises(KeyError):
        CP2KSECTIONS.kinds_for(["Xx"])


def test_kpoints_section():
    s = CP2KSECTIONS.kpoints_section("MONKHORST-PACK", (2, 2, 2))
    assert "MONKHORST-PACK 2 2 2" in s


# --------------------------------------------------------------------------- #
#  Mock calculator
# --------------------------------------------------------------------------- #
def test_mock_calculator_energy_forces():
    atoms = sources.fetch_sample("Si").atoms
    calc = MockCalculator(atoms, seed=1)
    atoms.calc = calc
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    assert isinstance(e, float)
    assert f.shape == (len(atoms), 3)
    assert calc.calc_result().converged


def test_mock_calculator_is_deterministic():
    atoms = sources.fetch_sample("Si").atoms
    a = MockCalculator(atoms, seed=7)
    b = MockCalculator(atoms, seed=7)
    atoms.calc = a
    e1 = atoms.get_potential_energy()
    atoms.calc = b
    e2 = atoms.get_potential_energy()
    assert e1 == pytest.approx(e2)


# --------------------------------------------------------------------------- #
#  Structure sources
# --------------------------------------------------------------------------- #
def test_list_samples():
    samples = sources.list_builtin_samples()
    assert "Si" in samples and "GaN" in samples


@pytest.mark.parametrize("name", ["Si", "GaN", "Cu", "TiO2", "Pt"])
def test_fetch_sample_builds_atoms(name):
    rec = sources.fetch_sample(name)
    assert len(rec.atoms) > 0
    assert rec.source == "builtin_sample"


def test_fetch_unknown_sample_raises():
    with pytest.raises(sources.StructureSourceError):
        sources.fetch_sample("Unobtanium")


def test_fetch_mp_without_key_raises(monkeypatch):
    monkeypatch.delenv("MP_API_KEY", raising=False)
    configure(mp_api_key=None)
    # Either mp-api is missing or the key is missing; both raise the same type
    # through the tool boundary.
    res = tools.fetch_structure("mp-149")
    assert res["ok"] is False
    assert "error" in res


def test_structure_hash_stable():
    atoms = sources.fetch_sample("Si").atoms
    assert sources.structure_hash(atoms) == sources.structure_hash(atoms.copy())


# --------------------------------------------------------------------------- #
#  Tools
# --------------------------------------------------------------------------- #
def test_describe_capabilities():
    out = tools.describe_capabilities()
    assert out["ok"] and "mock" in out["backends"]


def test_set_backend_tool():
    assert tools.set_backend("xtb")["ok"]
    assert tools.set_backend("bogus")["ok"] is False


def test_fetch_and_summarize_tool():
    rec = tools.fetch_structure("Si", source="sample")
    assert rec["ok"] and rec["formula"] == "Si2"
    summ = tools.summarize_structure(rec)
    assert summ["ok"]
    assert summ["structure"]["natoms"] == 2
    assert "density_g_cm3" in summ["structure"]


def test_summarize_bad_payload_returns_error():
    out = tools.summarize_structure({"not": "a structure"})
    assert out["ok"] is False and "error" in out


def test_run_single_point_mock():
    rec = tools.fetch_structure("Si", source="sample")
    out = tools.run_single_point(rec, backend="mock")
    assert out["ok"]
    assert isinstance(out["energy_eV"], float)
    assert len(out["forces"]) == rec["natoms"]


def test_run_optimize_geometry_lowers_energy():
    rec = tools.fetch_structure("Si", source="sample")
    out = tools.run_optimize_geometry(rec, backend="mock", fmax=0.5, max_steps=100)
    assert out["ok"]
    assert out["energy_final_eV"] <= out["energy_initial_eV"] + 1e-6


def test_run_converge_cutoff_mock():
    rec = tools.fetch_structure("Si", source="sample")
    out = tools.run_converge_cutoff(rec, backend="mock", cutoffs=[300, 400],
                                    energy_tol_eV=1e9)
    assert out["ok"]
    assert out["recommended_cutoff_Ry"] in (300, 400)


def test_run_converge_kpoints_nonperiodic():
    molecule = {
        "symbols": ["O", "H", "H"],
        "positions": [[0, 0, 0], [0, 0, 1.0], [1.0, 0, 0]],
        "cell": None,
        "pbc": [False, False, False],
    }
    out = tools.run_converge_kpoints(molecule, backend="mock")
    assert out["ok"]
    assert out["converged"] is True


def test_run_neb_mock():
    init = tools.fetch_structure("Si", source="sample")
    fin = copy.deepcopy(init)
    pos = np.array(fin["positions"])
    pos[1] += 0.3
    fin["positions"] = pos.tolist()
    out = tools.run_neb_transition_state(init, fin, backend="mock", nimages=2,
                                         fmax=1.0, climb=False)
    assert out["ok"]
    assert out["nimages"] == 4
    assert 0 <= out["ts_index"] < out["nimages"]


def test_run_neb_mismatched_atoms_returns_error():
    a = tools.fetch_structure("Si", source="sample")
    b = tools.fetch_structure("Cu", source="sample")
    out = tools.run_neb_transition_state(a, b, backend="mock")
    assert out["ok"] is False


# --------------------------------------------------------------------------- #
#  NEB endpoint setup (user-supplied endpoints, two interactive rounds)
# --------------------------------------------------------------------------- #
def _ch3io_start():
    return {
        "symbols": ["C", "H", "H", "H", "I", "O"],
        "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                      [3, 0, 0], [5, 0, 0]],
        "cell": None,
        "pbc": [False, False, False],
    }


def test_reaction_guess_tool_is_not_exposed():
    from dspy_cp2k import tools as T
    names = [f.__name__ for f in T.get_tools()]
    assert "build_reaction_guess" not in names
    assert "review_reaction_frames" not in names
    assert "review_structure" in names
    assert "prepare_neb_endpoints" in names


def test_validate_endpoint_pair():
    from dspy_cp2k.tools import _validate_endpoint_pair
    from ase import Atoms

    P = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [3, 0, 0]]
    a = Atoms("CH3I", positions=P)
    b = Atoms("CH3I", positions=P)
    reordered = Atoms("ICH3", positions=P)
    differ = Atoms("CH3O", positions=P)
    assert _validate_endpoint_pair(a, b) is None
    assert "order" in _validate_endpoint_pair(a, reordered)
    assert "composition" in _validate_endpoint_pair(a, differ)


def test_prepare_neb_endpoints_requires_interactive(monkeypatch):
    # With no display, the interactive step must refuse (no silent fallback).
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    out = tools.prepare_neb_endpoints(_ch3io_start(), backend="mock")
    assert out["ok"] is False
    assert out.get("interactive_required") is True


def test_prepare_neb_endpoints_two_rounds(monkeypatch, tmp_path):
    # Simulate the human editing each round via a scripted prompter, then check
    # the full two-round flow produces a valid, order-preserved endpoint pair
    # with human-readable start.xyz / end.xyz filenames.
    from ase.io import read, write
    from dspy_cp2k import editor

    original_review = editor.review_structure
    seq = iter([
        lambda path: _nudge(read(path), 5, 0.4, write, path),   # round 1 (O)
        lambda path: _nudge(read(path), 4, -1.0, write, path),  # round 2 (I)
    ])

    def fake_review(atoms, **kw):
        nudge = next(seq)
        kw.pop("prompter", None)
        # Call the ORIGINAL (captured before patching) to avoid infinite
        # recursion: after monkeypatch, editor.review_structure is fake_review.
        return original_review(atoms, prompter=nudge, **kw)

    # Never pop up a real ASE-GUI window during tests.
    monkeypatch.setattr(editor, "_has_display", lambda: True)
    monkeypatch.setattr(editor, "open_in_ase_gui", lambda *a, **k: True)
    monkeypatch.setattr(editor, "review_structure", fake_review)

    out = tools.prepare_neb_endpoints(_ch3io_start(), backend="mock",
                                      relax=False, stage_dir=str(tmp_path))
    assert out["ok"], out.get("error")
    assert [r["role"] for r in out["rounds"]] == ["reactant", "product"]
    assert out["reactant"]["symbols"] == out["product"]["symbols"]
    # Human-readable, per-reaction filenames.
    import os
    assert os.path.basename(out["start_file"]) == "start.xyz"
    assert os.path.basename(out["end_file"]) == "end.xyz"
    assert out["reaction_dir"] == str(tmp_path)


def test_wait_for_saved_edit_detects_stale(tmp_path):
    # A prompter that does NOT save must be reported as stale (False); one that
    # saves must be reported as edited (True). This guards against the ASE-GUI
    # "Save As defaults elsewhere" footgun silently losing the user's edit.
    import time
    from ase import Atoms
    from ase.io import write
    from dspy_cp2k import editor

    p = tmp_path / "start.xyz"
    write(str(p), Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]))
    m0 = editor._mtime(str(p))

    assert editor._wait_for_saved_edit(
        str(p), exported_mtime=m0, prompt="", prompter=lambda _p: None) is False

    def save(_p):
        time.sleep(0.01)
        write(str(p), Atoms("H2", positions=[[0, 0, 0], [0.80, 0, 0]]))

    assert editor._wait_for_saved_edit(
        str(p), exported_mtime=m0, prompt="", prompter=save) is True


def _nudge(atoms, idx, dz, write, path):
    p = atoms.get_positions()
    p[idx][2] += dz
    atoms.set_positions(p)
    write(path, atoms)
    return True


# --------------------------------------------------------------------------- #
#  Harness
# --------------------------------------------------------------------------- #
def test_scripted_agent_plan():
    agent = ScriptedAgent()
    rec = agent.call("fetch_structure", query="Si", source="sample")
    results = agent.run([
        Step("set_backend", {"backend": "mock"}),
        Step("run_single_point", {"structure": rec, "backend": "mock"}),
    ])
    assert all(r["ok"] for r in results)


def test_scripted_agent_unknown_tool():
    agent = ScriptedAgent()
    out = agent.call("no_such_tool")
    assert out["ok"] is False


def test_tool_manifest_parses():
    import json
    manifest = json.loads(tool_manifest())
    names = [t["name"] for t in manifest]
    assert "fetch_structure" in names
    assert "run_neb_transition_state" in names


def test_dspy_available_is_bool():
    assert isinstance(dspy_available(), bool)


# --------------------------------------------------------------------------- #
#  Optional: real xtb backend
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not HAS_XTB, reason="xtb binary not on $PATH")
def test_xtb_single_point_real():
    rec = tools.fetch_structure("Si", source="sample")
    out = tools.run_single_point(rec, backend="xtb")
    assert out["ok"]
    assert isinstance(out["energy_eV"], float)
    assert out["warnings"] == []


@pytest.mark.skipif(not HAS_XTB, reason="xtb binary not on $PATH")
def test_xtb_optimization_lowers_energy():
    rec = tools.fetch_structure("Si", source="sample")
    out = tools.run_optimize_geometry(rec, backend="xtb", fmax=0.2, max_steps=30)
    assert out["ok"]
    assert out["energy_final_eV"] <= out["energy_initial_eV"] + 1e-6
