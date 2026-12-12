"""Tests for the conversational layer: docs, element library, plans, session.

Offline tests use a miniature CP2K data directory. Tests marked ``needs_cp2k``
use the installed program and its real data files.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from dspy_cp2k import configure, cp2k_docs, cp2k_library, get_config
from dspy_cp2k.approval import ApprovalDecision, CallbackPrompter
from dspy_cp2k.session import Session
from .test_cp2k_backend import CP2K

needs_cp2k = pytest.mark.skipif(
    CP2K is None or not os.environ.get("CP2K_DATA_DIR"),
    reason="needs a CP2K binary and CP2K_DATA_DIR")

BASIS = """# comment
 H DZVP-MOLOPT-SR-GTH DZVP-MOLOPT-SR-GTH-q1
 1
 2 0 1 2 2 1
   8.3  0.1 0.2 0.3
   1.2  0.1 0.2 0.3
 Cu DZVP-MOLOPT-SR-GTH DZVP-MOLOPT-SR-GTH-q11
 1
 2 0 3 1 2 2 2 1
   5.8  1 2 3 4 5 6 7
Cu SVP-MOLOPT-PBE-ae
 1
 1 0 0 1 1
   76381.2 1.0
Cu aug-SZV-MOLOPT-ae-SR
 1
 1 0 0 1 1
   99.1 1.0
"""
POTS = """#
H GTH-PBE-q1 GTH-PBE
    1
     0.2    2    -4.1  0.7
    0
#
Cu GTH-PBE-q11 GTH-PBE
    1    0   10
     0.53    0
    0
Cu GTH-PBE-q19
    3    6   10
     0.53    0
    0
Cu GTH-BLYP-q11
    1    0   10
     0.53    0
    0
"""
SOC = """Cu GTH-PBE-q11 GTH-PBE
    1    0   10
     0.53    0
    1  SOC
"""
XML = """<CP2K_INPUT><CP2K_VERSION>CP2K version 0</CP2K_VERSION>
<SECTION><NAME>FORCE_EVAL</NAME><DESCRIPTION>forces</DESCRIPTION>
 <SECTION><NAME>SMEAR</NAME><DESCRIPTION>Smearing of occupations for metals</DESCRIPTION>
  <KEYWORD><NAME>ELECTRONIC_TEMPERATURE</NAME><DEFAULT_VALUE>300</DEFAULT_VALUE>
  <DESCRIPTION>temperature</DESCRIPTION></KEYWORD>
 </SECTION></SECTION></CP2K_INPUT>"""


@pytest.fixture
def data(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    (d / "BASIS_MOLOPT").write_text(BASIS)
    (d / "GTH_POTENTIALS").write_text(POTS)
    (d / "GTH_SOC_POTENTIALS").write_text(SOC)
    monkeypatch.setenv("CP2K_DATA_DIR", str(d))
    return d


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "x.xml").write_text(XML)
    manual = tmp_path / "manual"
    manual.mkdir()
    (manual / "cutoff.txt").write_text("# Cutoff\nConverge the plane wave CUTOFF first.")
    return cp2k_docs.Docs(manual_dir=manual, xml_path=tmp_path / "x.xml")


@pytest.fixture
def restore_config():
    cfg = get_config()
    old = (cfg.workdir, cfg.cp2k_binary)
    yield
    configure(workdir=old[0], cp2k_binary=old[1])


@pytest.fixture
def make(docs, tmp_path, restore_config):
    asked = []

    def factory(answer=True, real=False):
        configure(workdir=str(tmp_path / "work"),
                  cp2k_binary=" ".join(CP2K) if real else "no-such-cp2k")

        def ask(request):
            asked.append(request)
            return ApprovalDecision("approved" if answer else "denied", "test")

        s = Session(prompter=CallbackPrompter(ask), docs=None if real else docs)
        s.asked = asked
        s.t = {f.__name__: f for f in s.tools()}
        s.t["propose_plan"] = s._safe(s.propose_plan)  # scripts only
        return s

    return factory


def why(*choices, source="agent judgement"):
    return [{"choice": c, "reason": "because", "source": source} for c in choices]


CU = {"Cu": {"basis": "DZVP-MOLOPT-SR-GTH-q11", "potential": "GTH-PBE-q11",
             "potential_file": "GTH_POTENTIALS"}}
H = {"H": {"basis": "DZVP-MOLOPT-SR-GTH-q1", "potential": "GTH-PBE-q1",
           "potential_file": "GTH_POTENTIALS"}}


def cu_args(s, **changes):
    if not s.structures:
        s.add(bulk("Cu", cubic=True), "Cu")
    args = dict(title="Cu", task="single_point", structure_id="s1",
                functional="PBE", kinds=CU, cutoff=400, rel_cutoff=50,
                kpoints=[4, 4, 4], smearing_temperature=500,
                rationale=why("functional", "kinds", "cutoff", "spin", "kpoints",
                              "smearing"))
    args.update(changes)
    return args


# --------------------------------------------------------------------------- #
#  Documentation and library
# --------------------------------------------------------------------------- #
def test_docs_search_and_read(docs):
    assert docs.search("smearing metals")[0]["ref"] == "input:FORCE_EVAL/SMEAR"
    assert docs.search("plane wave cutoff", kind="guide")[0]["ref"] == "guide:cutoff.txt"
    assert "300" in docs.read("input:FORCE_EVAL/SMEAR/ELECTRONIC_TEMPERATURE")["text"]
    assert docs.read("guide:nope.txt") is None and not docs.exists("input:NOPE")


def test_library_parses_and_matches(data):
    out = cp2k_library.options("Cu", "PBE")
    assert [b["name"] for b in out["bases"]] == ["DZVP-MOLOPT-SR-GTH-q11"]  # not -ae
    assert out["bases"][0]["shells"] == "2s2p2d1f"
    assert out["bases"][0]["functions_per_atom"] == 25
    assert {(p["name"], p["spin_orbit"]) for p in out["potentials"]} == {
        ("GTH-PBE-q11", False), ("GTH-PBE-q19", False), ("GTH-PBE-q11", True)}


def test_library_without_data_dir(monkeypatch, make):
    monkeypatch.delenv("CP2K_DATA_DIR", raising=False)
    out = make().t["list_element_options"]("Cu")
    assert not out["ok"] and "CP2K_DATA_DIR" in out["error"]


# --------------------------------------------------------------------------- #
#  Plans
# --------------------------------------------------------------------------- #
def test_good_plan_is_rendered_with_reasons(data, make):
    s = make()
    out = s.t["propose_plan"](**cu_args(s))
    assert out["ok"], out
    plan = s.plans[out["plan_id"]]
    assert "because" in out["summary"] and "GTH-PBE-q11" in out["summary"]
    assert "POTENTIAL_FILE_NAME GTH_POTENTIALS" in plan.input_text
    assert "ELECTRONIC_TEMPERATURE [K] 500" in plan.input_text
    assert "MONKHORST-PACK 4 4 4" in plan.input_text
    assert "&OT  .FALSE." in plan.input_text
    assert "REL_CUTOFF 50" in plan.input_text and "{{" not in plan.input_text
    assert s.asked == []  # proposing never asks or runs


@pytest.mark.parametrize("changes, expected", [
    (dict(kinds={"Cu": dict(CU["Cu"], basis="MADE-UP")}), "no basis set named"),
    (dict(kinds={"Cu": dict(CU["Cu"], potential="GTH-PBE-q19")}), "11 valence"),
    (dict(kinds={"Cu": dict(CU["Cu"], basis="SVP-MOLOPT-PBE-ae")}), "all-electron"),
    (dict(kinds={}), "must cover"),
    (dict(multiplicity=2, spin_polarized=True), "multiplicity 2"),
    (dict(functional="M06"), "not built in"),
    (dict(cutoff=0), "required"),
    (dict(kpoints=[4, 4]), "three positive"),
    (dict(rationale=why("functional")), "missing a reason for 'kinds'"),
    (dict(rationale=why("functional", "kinds", "cutoff", "spin", "kpoints", "smearing",
                        source="guide:invented.txt")), "does not exist"),
    (dict(extra={"dft": "&END DFT"}), "unmatched"),
    (dict(extra={"dft": "@INCLUDE /etc/passwd"}), "preprocessor"),
    (dict(extra={"dft": "&SIC"}), "not closed"),
    (dict(extra={"nonsense": "X"}), "not one of"),
    (dict(freeze_indices=[99]), "out of range"),
    (dict(task="neb"), "final_structure_id"),
    (dict(task="fly"), "task must be"),
])
def test_bad_plans_are_refused(changes, expected, data, make):
    s = make()
    out = s.t["propose_plan"](**cu_args(s, **changes))
    assert out["ok"] is False
    assert any(expected in p for p in out["problems"]), out
    assert s.plans == {}


def test_only_pages_that_were_read_may_be_cited(data, make):
    s = make()
    args = cu_args(s, rationale=why("functional", "kinds", "cutoff", "spin", "kpoints",
                                    "smearing", source="guide:cutoff.txt"))
    out = s.t["propose_plan"](**args)
    assert any("have not read" in p for p in out["problems"])
    s.t["read_cp2k_doc"]("guide:cutoff.txt")
    assert s.t["propose_plan"](**args)["ok"]


def test_plan_warnings(data, make):
    s = make()
    out = s.t["propose_plan"](**cu_args(
        s, cutoff=100, smearing_temperature=0, kpoints=[],
        functional="PBEsol",
        kinds={"Cu": dict(CU["Cu"], potential="GTH-BLYP-q11")}))
    assert out["ok"], out
    for text in ("no smearing", "Gamma point only", "below largest", "made for BLYP"):
        assert text in out["summary"]


def test_slab_kpoints_along_vacuum_are_refused(data, make):
    s = make()
    slab = bulk("Cu", cubic=True)
    slab.center(vacuum=8, axis=2)
    slab.set_pbc([True, True, False])
    s.add(slab, "slab")
    out = s.t["propose_plan"](**cu_args(s))
    assert any("non-periodic axes" in p for p in out["problems"])


def test_xtb_plan_refuses_crystals(make):
    s = make()
    s.add(bulk("Si"), "Si")
    out = s.t["propose_plan"](title="x", task="single_point", structure_id="s1",
                              backend="xtb", rationale=why("method"))
    assert any("isolated molecules" in p for p in out["problems"])


# --------------------------------------------------------------------------- #
#  One setting at a time
# --------------------------------------------------------------------------- #
QUOTE = "Converge the plane wave CUTOFF first."
VALUES = {
    "geometry": {}, "boundary": {}, "functional": {"name": "PBE"},
    "electrostatics": {},
    "dispersion": {"name": "none"}, "kind:Cu": CU["Cu"],
    "cutoff": {"cutoff": 400, "rel_cutoff": 50},
    "spin": {"charge": 0, "multiplicity": 1}, "kpoints": {"grid": [2, 2, 2]},
    "smearing": {"temperature": 500}, "scf": {"eps_scf": 1e-6, "max_scf": 80},
    "optimization": {"optimizer": "FIRE", "fmax": 0.05, "max_steps": 5,
                     "freeze_indices": []},
    "extra": {},
}


class User:
    """A scripted user: says yes unless told otherwise for a setting."""

    def __init__(self, **replies):
        self.replies, self.cards = replies, []

    def __call__(self, card):
        self.cards.append(card)
        for word, answers in self.replies.items():
            if f"]  {word.upper()}" in card and answers:
                return answers.pop(0)
        return "y"


@pytest.fixture
def draft(data, make):
    def start(user=None, task="single_point"):
        s = make()
        s._asker = user or User()
        s.add(bulk("Cu", cubic=True), "Cu")
        s.t["read_cp2k_doc"]("guide:cutoff.txt")
        s.t["list_element_options"]("Cu", "PBE")
        out = s.t["start_draft"](title="Cu", task=task, structure_id="s1")
        s.did = out["draft_id"]
        s.full_order = out["settings_in_order"]
        _settle_engine(s)
        s.order = s.full_order[1:]

        def present(setting, value=None, **kw):
            kw.setdefault("source", "guide:cutoff.txt")
            kw.setdefault("quote", QUOTE)
            return s.t["present_setting"](
                draft_id=s.did, setting=setting, reason=kw.pop("reason", "because"),
                value=VALUES[setting] if value is None else value, **kw)

        s.present = present
        return s

    return start


def test_draft_walks_through_everything(draft):
    user = User()
    s = draft(user, task="optimize_geometry")
    assert s.full_order[0] == "engine"
    assert s.order == ["geometry", "functional", "dispersion", "kind:Cu",
                       "cutoff", "spin", "electrostatics", "kpoints", "smearing", "scf",
                       "optimization", "extra"]
    for setting in s.order:
        assert not s.t["finish_draft"](s.did)["ok"]
        assert s.present(setting)["accepted"]
    assert len(user.cards) == len(s.order)          # one card per setting
    assert all("Why:" in c for c in user.cards)
    out = s.t["finish_draft"](s.did)
    assert out["ok"], out
    plan = s.plans[out["plan_id"]]
    assert "EPS_SCF     1e-06" in plan.input_text and "MAX_SCF     80" in plan.input_text
    assert "MONKHORST-PACK 2 2 2" in plan.input_text


def test_settings_cannot_be_skipped(draft):
    user = User()
    s = draft(user)
    out = s.present("cutoff")
    assert not out["ok"] and "'geometry' before 'cutoff'" in out["error"]
    assert user.cards == []  # the user never saw it


def test_user_reply_goes_back_to_the_agent(draft):
    s = draft(User(functional=["why not BLYP?", "Yes"]))
    s.present("geometry")
    out = s.present("functional")
    assert out["accepted"] is False and out["user_said"] == "why not BLYP?"
    assert not s.present("dispersion")["ok"]        # still on functional
    assert s.present("functional", answer="see the reason")["accepted"]


@pytest.mark.parametrize("reply", ["n", "ok?", "y?", "yes, but why?", "yeah",
                                   "sure, whatever", "yet another"])
def test_only_a_yes_accepts(draft, reply):
    s = draft(User(geometry=[reply]))
    assert s.present("geometry")["accepted"] is False


def test_a_remark_after_yes_is_passed_on_and_must_be_answered(draft):
    user = User(functional=["y. Dont forget to enable dispersion"])
    s = draft(user)
    for step in s.order[:s.order.index("functional")]:
        s.present(step)
    out = s.present("functional")
    assert out["accepted"] and out["next"] == "dispersion"
    assert out["user_also_said"] == "Dont forget to enable dispersion"
    out = s.present("dispersion")
    assert not out["ok"] and "give 'answer'" in out["error"]
    assert s.present("dispersion", answer="D3(BJ) is this card")["accepted"]
    assert "you said: 'Dont forget to enable dispersion'" in user.cards[-1]
    assert "Answer: D3(BJ) is this card" in user.cards[-1]


def test_enter_is_not_yes(monkeypatch):
    from dspy_cp2k import drafts

    class Tty:
        def isatty(self):
            return True

    answers = iter(["", "  ", "y"])
    monkeypatch.setattr("sys.stdin", Tty())
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert drafts.ask_in_terminal("card") == "y"
    assert next(answers, "used up") == "used up"


def test_nobody_there_means_nothing_is_accepted(draft):
    s = draft(lambda card: None)
    assert not s.present("geometry")["ok"]
    assert list(s.drafts[s.did].accepted) == ["engine"]


@pytest.mark.parametrize("kw, expected", [
    (dict(quote="Use a cutoff of 9000 Ry always."), "does not occur"),
    (dict(quote=""), "quote at least"),
    (dict(source="input:FORCE_EVAL/SMEAR"), "have not read"),
    (dict(source="agent judgement"), "search the documentation"),
    (dict(source="everyone knows"), "must be a docs ref"),
    (dict(reason=" "), "give a reason"),
])
def test_evidence_is_required(draft, kw, expected):
    user = User()
    s = draft(user)
    s.present("geometry")
    out = s.present("functional", **kw)
    assert not out["ok"] and expected in out["error"] and len(user.cards) == 1


def test_judgement_needs_a_fresh_search_each_time(draft):
    s = draft()
    s.present("geometry")
    s.t["search_cp2k_docs"]("functional")
    assert s.present("functional", source="agent judgement", quote="")["accepted"]
    out = s.present("dispersion", source="agent judgement", quote="")
    assert not out["ok"]  # the earlier search does not count


@pytest.mark.parametrize("setting, value, expected", [
    ("functional", {"name": "M06"}, "built in"),
    ("functional", {}, "must look like"),
    ("kind:Cu", dict(CU["Cu"], basis="MADE-UP"), "no basis set"),
    ("cutoff", {"cutoff": 0, "rel_cutoff": 50}, "must look like"),
    ("spin", {"charge": 0, "multiplicity": 2}, "cannot have"),
    ("kpoints", {"grid": [2, 2]}, "three positive"),
    ("scf", {"eps_scf": "tiny", "max_scf": 1}, "must look like"),
    ("extra", {"dft": "&SIC"}, "not closed"),
])
def test_bad_values_never_reach_the_user(draft, setting, value, expected):
    user = User()
    s = draft(user)
    for step in s.order[:s.order.index(setting)]:
        assert s.present(step)["accepted"]
    seen = len(user.cards)
    out = s.present(setting, value)
    assert not out["ok"] and expected in out["error"] and len(user.cards) == seen


def test_going_back_reopens_what_depends_on_it(draft):
    s = draft()
    for step in s.order:
        s.present(step)
    out = s.present("functional", {"name": "PBEsol"})
    assert {"kind:Cu", "cutoff", "spin", "dispersion"} <= set(out["reopened"])
    assert not s.t["finish_draft"](s.did)["ok"]
    for step in s.order:
        if step in out["reopened"]:
            s.present(step)
    assert s.t["finish_draft"](s.did)["ok"]


def _settle_engine(s):
    """Accept the engine card off-screen; most tests are about what follows."""
    from dspy_cp2k.drafts import Choice
    d = s.drafts[s.did]
    d.accept("engine", Choice({"name": d.backend}, "test", "agent judgement"))


def water_draft(make, user=None, **kw):
    s = make(**kw)
    s._asker = user or User()
    s.add(Atoms("OH2", [[0, 0, 0], [.9, 0, 0], [-.35, .83, 0]]), "water")
    s.t["search_cp2k_docs"]("boundary")
    s.did = s.t["start_draft"](title="w", task="single_point", structure_id="s1")["draft_id"]
    _settle_engine(s)

    def present(setting, value, **kw):
        kw.setdefault("reason", "because")
        s.t["search_cp2k_docs"](setting)
        return s.t["present_setting"](draft_id=s.did, setting=setting, value=value,
                                      source="agent judgement", **kw)

    s.present = present
    return s


def test_box_is_a_real_choice_with_facts(data, make):
    user = User()
    s = water_draft(make, user)
    out = s.present("geometry", {"stray": "value is ignored"})
    assert out["accepted"] and any("14.50 x 13.66 x 12.00" in f for f in out["facts"])
    assert not s.present("boundary", {"box": [10, 10, 10]})["ok"]       # too small
    assert not s.present("boundary", {"box": [18] * 3, "solver": "WAVELET"})["ok"]
    assert s.present("boundary", {"box": [18, 17, 15]})["accepted"]
    assert "box       18.00 x 17.00 x 15.00 A" in user.cards[-1]
    assert "8.38 x 8.09 x 7.50 A on each side" in user.cards[-1]
    text = s.t["preview_input"](s.did)["cp2k_input"]
    assert "A 18.000000000000" in text and "C 0.000000000000 0.000000000000 15.0" in text
    assert "<NOT DECIDED: functional>" in text


def test_questions_must_be_answered_and_lookups_are_shown(data, make):
    user = User(boundary=["how big is the box exactly?", "are you sure?", "y"])
    s = water_draft(make, user)
    s.present("geometry", {})
    args = dict(draft_id=s.did, setting="boundary", value={"box": [18, 17, 15]},
                reason="because", source="agent judgement")
    s.t["search_cp2k_docs"]("box")
    first = s.t["present_setting"](**args)
    assert first["facts"]                          # the agent is told the box facts
    out = s.t["present_setting"](**args)
    assert not out["ok"] and "give 'answer'" in out["error"]
    s.t["present_setting"](**args, answer="A 22 x 22 x 22 A cube, 10 A of vacuum.")
    assert "you said: 'how big is the box exactly?'" in user.cards[-1]
    assert "looked up: NOTHING" in user.cards[-1]
    assert "not found in anything the agent looked up: 22, 10" in user.cards[-1]
    s.t["preview_input"](s.did)
    s.t["present_setting"](**args, answer="18 x 17 x 15 A")
    assert "looked up: preview_input" in user.cards[-1]
    assert "not found" not in user.cards[-1]


def test_unsupported_numbers():
    from dspy_cp2k.drafts import unsupported_numbers as f

    assert f("box 17 x 16, H2O, D3, q6, 2 atoms", "17.0 16 14") == []
    assert f("about 10.3 and 411 Ry", "10.28 411") == []
    assert f("1e-6 but 22 and 0.97", "1e-6") == ["22", "0.97"]


def test_a_dead_window_is_not_reported_as_shown(make, monkeypatch):
    import subprocess

    from dspy_cp2k import visualize

    class Dead:
        def poll(self):
            return 1

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: Dead())
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(visualize, "best_backend", lambda: "ase_gui")
    s = make()
    s.add(molecule("H2O"), "w")
    out = s.t["show_structure"]("s1")
    assert out["shown"] is False and "/tmp" not in json.dumps(out)


def test_facts_on_the_card_are_not_the_agents(draft):
    user = User()
    s = draft(user)
    for step in s.order[:s.order.index("cutoff")]:
        s.present(step)
    s.present("cutoff", {"cutoff": 100, "rel_cutoff": 50}, reason="plenty")
    card = user.cards[-1]
    assert "sharpest basis exponent" in card and "MB per grid" in card
    assert "not checked: whether the energy is converged" in card
    assert "BELOW" not in card


def test_local_paths_are_not_shown_to_the_model(make, tmp_path):
    f = tmp_path / "private" / "w.xyz"
    f.parent.mkdir()
    f.write_text("1\n\nH 0 0 0\n")
    out = make().t["get_structure"](str(f), source="local_file")
    assert out["ok"] and "private" not in json.dumps(out)


# --------------------------------------------------------------------------- #
#  Running
# --------------------------------------------------------------------------- #
def mock_plan(s, task="optimize_geometry", **kw):
    s.add(molecule("H2O"), "water")
    out = s.t["propose_plan"](title="rehearsal", task=task, structure_id="s1",
                              backend="mock", rationale=[], **kw)
    assert out["ok"], out
    return out["plan_id"]


def test_run_needs_the_human(make):
    s = make(answer=False)
    out = s.t["run_plan"](mock_plan(s))
    assert not out["ok"] and "did not approve" in out["error"]
    assert "PLAN" in s.asked[0]["text"] and s.results == {}


def test_no_terminal_means_no(monkeypatch, docs):
    monkeypatch.setattr("sys.stdin", None)
    s = Session(docs=docs)
    s.t = {f.__name__: f for f in s.tools()}
    s.t["propose_plan"] = s._safe(s.propose_plan)
    assert s.t["run_plan"](mock_plan(s))["ok"] is False


def test_agent_cannot_change_the_approval_rule(make):
    names = set(make().t)
    assert not {n for n in names if "approv" in n or "policy" in n or "backend" in n}
    assert not {n for n in names if n.startswith("run_")} - {"run_plan"}


def test_run_writes_a_workspace_and_keeps_coordinates_out(make):
    s = make()
    out = s.t["run_plan"](mock_plan(s))
    assert out["ok"], out
    ws = Path(out["workspace"])
    for name in ("README.md", "manifest.json", "structure.xyz", "final.xyz", "result.json"):
        assert (ws / name).exists()
    assert out["result_structure"]["structure_id"] in s.structures
    assert not {"positions", "forces", "cell"} & set(out)
    assert s.t["run_plan"](list(s.plans)[0])["ok"] is False  # not twice


def test_neb_stores_path_and_reports_convergence_honestly(make):
    s = make()
    s.add(molecule("H2O"), "a")
    b = molecule("H2O")
    b.positions[0, 0] += 0.4
    s.add(b, "b")
    args = dict(title="neb", task="neb", structure_id="s1", final_structure_id="s2",
                backend="mock", rationale=[], nimages=2, max_steps=1, fmax=1e-9)
    out = s.t["run_plan"](s.t["propose_plan"](**args)["plan_id"])
    assert out["ok"], out
    assert out["converged"] is False
    assert (Path(out["workspace"]) / "neb.traj").exists()


def test_failed_run_is_reported(data, make):
    s = make()   # the configured CP2K does not exist
    out = s.t["run_plan"](s.t["propose_plan"](**cu_args(s))["plan_id"])
    assert out["ok"] is False and s.plans[list(s.plans)[0]].status == "failed"


# --------------------------------------------------------------------------- #
#  Tools in general
# --------------------------------------------------------------------------- #
def test_geometry_tools(make):
    s = make()
    t = s.t
    cu = t["get_structure"]("Cu", source="sample")
    slab = t["build_slab"](cu["structure_id"], [1, 1, 1], layers=3, vacuum=8)
    assert slab["pbc"] == [True, True, False]
    big = t["make_supercell"](slab["structure_id"], [2, 2, 1])
    layers = t["list_layers"](big["structure_id"])["layers"]
    assert [len(x["indices"]) for x in layers] == [4, 4, 4]
    box = t["set_periodicity"](cu["structure_id"], [True, True, False], vacuum=6)
    assert box["ok"] and box["pbc"] == [True, True, False]


def test_every_tool_returns_json_and_never_raises(make):
    s = make()
    for name, fn in s.t.items():
        params = inspect.signature(fn).parameters.values()
        args = {p.name: "nope" for p in params if p.default is inspect.Parameter.empty}
        if name == "edit_structure":
            continue
        out = fn(**args)
        json.dumps(out)
        assert fn.__doc__ and "ok" in out, name


def test_edit_structure_needs_a_display(make, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    s = make()
    s.add(molecule("H2O"), "w")
    assert s.t["edit_structure"]("s1")["ok"] is False


def test_agent_remembers_and_uses_tools(make):
    dspy = pytest.importorskip("dspy")
    from dspy.utils import DummyLM
    from dspy_cp2k.harness import CP2KAgent

    def step(tool, **args):
        calls = {"tool_calls": [{"name": tool, "args": args}]}
        return {"next_thought": "t", "tool_calls": json.dumps(calls)}

    lm = DummyLM([
        step("get_structure", query="H2O", source="sample"),
        step("submit", answer="loaded s1"),
        step("start_draft", title="r", task="single_point", structure_id="s1",
             backend="mock"),
        step("submit", answer="here is the draft"),
    ])
    s = make()
    with dspy.context(lm=lm):
        agent = CP2KAgent(session=s)
        assert agent.run("load water")["answer"] == "loaded s1"
        assert agent.run("plan a single point")["answer"] == "here is the draft"
    assert len(s.drafts) == 1 and s.asked == []
    assert "load water" in str(agent.history)
    assert "0.119" not in str(agent.history)  # no coordinates in the conversation


def test_fallback_model_continues_instead_of_repeating(make):
    dspy = pytest.importorskip("dspy")
    from dspy.utils import DummyLM
    from dspy_cp2k.harness import CP2KAgent, _LMChain

    def step(tool, **args):
        calls = {"tool_calls": [{"name": tool, "args": args}]}
        return {"next_thought": "t", "tool_calls": json.dumps(calls)}

    s = make()
    agent = CP2KAgent(lm=None, session=s)
    chain = _LMChain(["a", "b"], verbose=False)
    lms = {"a": DummyLM([step("get_structure", query="H2O", source="sample")]),
           "b": DummyLM([step("submit", answer="continued")])}
    inner, calls = agent._react.react, []

    def flaky(**kwargs):
        calls.append(chain.active_model)
        if len(calls) == 2:
            raise RuntimeError("outage")
        with dspy.context(lm=lms[chain.active_model]):
            return inner(**kwargs)

    chain.activate = lambda i=None: (setattr(chain, "_index", i), chain.models[i])[1]
    flaky.signature = inner.signature
    agent._chain, agent._react.react = chain, flaky
    assert agent.run("load water")["answer"] == "continued"
    assert calls == ["a", "a", "b"] and len(s.structures) == 1
    assert "s1" in str(agent.history)


# --------------------------------------------------------------------------- #
#  With the real program
# --------------------------------------------------------------------------- #
@needs_cp2k
def test_real_docs_cover_what_matters(make):
    d = make(real=True).docs
    for ref in ("input:FORCE_EVAL/DFT/SCF/SMEAR/METHOD",
                "input:FORCE_EVAL/DFT/XC/XC_FUNCTIONAL",
                "input:FORCE_EVAL/DFT/XC/HF",
                "input:FORCE_EVAL/SUBSYS/KIND/DFT_PLUS_U",
                "guide:methods/dft/cutoff.txt"):
        assert d.exists(ref), ref
    refs = [h["ref"] for h in d.search("smearing for metals")]
    assert "input:FORCE_EVAL/DFT/SCF/SMEAR" in refs


@needs_cp2k
def test_real_input_check_rejects_invented_keywords(make):
    s = make(real=True)
    out = s.t["propose_plan"](**cu_args(
        s, extra={"dft": "NOT_A_KEYWORD 1"},
        rationale=why("functional", "kinds", "cutoff", "spin", "kpoints",
                      "smearing", "extra")))
    assert not out["ok"] and "CP2K rejects the input" in out["problems"][0]


@needs_cp2k
@pytest.mark.parametrize("changes", [
    dict(),
    dict(functional="revPBE", dispersion="D3BJ"),
    dict(functional="PBEsol", dispersion="D3"),
    dict(extra={"kind:Cu": "&DFT_PLUS_U\n  L 2\n  U_MINUS_J [eV] 4\n&END DFT_PLUS_U"}),
    dict(extra={"properties": "&BANDSTRUCTURE\n&SOC\n&END SOC\n&END BANDSTRUCTURE"},
         kinds={"Cu": dict(CU["Cu"], potential_file="GTH_SOC_POTENTIALS")}),
    dict(functional="PBE0", extra={
        "xc": "&XC_FUNCTIONAL PBE0\n&END\n&HF\nFRACTION 0.25\n&END HF"}),
])
def test_real_varied_choices_are_accepted(changes, make):
    s = make(real=True)
    out = s.t["propose_plan"](**cu_args(
        s, rationale=why("functional", "kinds", "cutoff", "spin", "kpoints",
                         "smearing", "extra"), **changes))
    assert out["ok"], out
    assert "cp2k --check" in out["summary"]


@needs_cp2k
def test_real_plan_runs_end_to_end(make):
    s = make(real=True)
    s.add(Atoms("H2", [[0, 0, 0], [0, 0, 0.85]], cell=[6, 6, 6], pbc=True), "H2")
    plan = s.t["propose_plan"](
        title="relax H2", task="optimize_geometry", structure_id="s1",
        functional="PBE", kinds=H, cutoff=250, rel_cutoff=40, dispersion="D3",
        rationale=why("functional", "kinds", "cutoff", "spin", "kpoints"))
    assert plan["ok"], plan
    out = s.t["run_plan"](plan["plan_id"])
    assert out["ok"] and out["converged"], out
    a = s.structures[out["result_structure"]["structure_id"]]
    assert 0.70 < a.get_distance(0, 1) < 0.80
    assert list(Path(out["workspace"]).glob("cp2k_*/cp2k.out-001"))


@needs_cp2k
def test_real_different_elements_from_different_files(make):
    # H from one basis and potential file, Cl from others: both must be found.
    s = make(real=True)
    s.add(Atoms("HCl", [[0, 0, 0], [0, 0, 1.3]], cell=[6, 6, 6], pbc=True), "HCl")
    kinds = {"H": H["H"],
             "Cl": {"basis": "TZV2P-MOLOPT-PBE-GTH-q7", "potential": "GTH-PBE-q7",
                    "potential_file": "POTENTIAL_UZH"}}
    plan = s.t["propose_plan"](
        title="mixed", task="single_point", structure_id="s1", functional="PBE",
        kinds=kinds, cutoff=300, rel_cutoff=40,
        rationale=why("functional", "kinds", "cutoff", "spin", "kpoints"))
    assert plan["ok"], plan
    out = s.t["run_plan"](plan["plan_id"])
    assert out["ok"] and out["converged"], out
    assert np.isfinite(out["energy_eV"])


def test_optimizer_is_a_choice_and_reaches_the_run(draft):
    user = User()
    s = draft(user, task="optimize_geometry")
    for step in s.order[:s.order.index("optimization")]:
        s.present(step)
    assert not s.present("optimization",
                         dict(VALUES["optimization"], optimizer="LBFGS"))["ok"]
    out = s.present("optimization", dict(VALUES["optimization"], optimizer="fire"))
    assert out["accepted"] and "optimizer = FIRE" in user.cards[-1]
    s.present("extra")
    plan = s.plans[s.t["finish_draft"](s.did)["plan_id"]]
    assert plan.task_kwargs["optimizer"] == "FIRE" and "FIRE" in plan.render()


def test_box_rule_is_stated_as_enforced(data, make):
    s = water_draft(make, User())
    out = s.present("geometry", {})
    facts = " | ".join(out["facts"])
    assert "box >= 2 x (span + 6 A)" in facts
    assert "2 x (1.25 + 6) = 14.50 A" in facts
    assert "Martyna-Tuckerman" in facts and "not the wavelet solver" in facts


def test_tool_facts_from_earlier_cards_are_not_flagged(data, make):
    user = User()
    s = water_draft(make, user)
    s.present("geometry", {})
    s.present("boundary", {"box": [18, 17, 15]})
    # 14.50 came from the tool on an earlier card, not from the docs
    s.present("functional", {"name": "PBE"},
              reason="the minimum box was 14.50 x 13.66 x 12.00 A")
    assert "not found" not in user.cards[-1]


def test_text_only_display_is_not_reported_as_shown(make, monkeypatch):
    from dspy_cp2k import visualize
    monkeypatch.setattr(visualize, "best_backend", lambda: "text")
    s = make()
    s.add(molecule("H2O"), "w")
    out = s.t["show_structure"]("s1")
    assert out["shown"] is False and "nothing was shown" in out["note"]


def test_calculate_is_safe_and_counts_as_a_lookup(data, make):
    user = User(boundary=["how much bigger is a 14.5 cube?"])
    s = water_draft(make, user)
    s.present("geometry", {})
    calc = s.t["calculate"]
    assert calc("14.5**3 / (14.5*14*14)")["result"] == pytest.approx(1.0727, abs=1e-4)
    assert calc("12.02 * 60 > 400")["result"] is True
    assert calc("sqrt(16) + max(1, 2) + pi")["ok"]
    for bad in ["__import__('os')", "open('x')", "(1).real", "2**10**10", "[1]*9",
                "x + 1", "lambda: 1"]:
        assert not calc(bad)["ok"], bad
    s.present("boundary", {"box": [18, 17, 15]})
    calc("18**3 / 14.5**3")
    s.present("boundary", {"box": [18, 17, 15]},
              answer="about 1.9 times the volume of a 14.5 A cube")
    assert "looked up: calculate" in user.cards[-1]
    assert "not found" not in user.cards[-1]


def test_engine_is_the_first_card_and_cannot_be_swapped_silently(data, make):
    user = User(engine=["why not cp2k?"])
    s = make()
    s._asker = user
    s.add(Atoms("OH2", [[0, 0, 0], [.9, 0, 0], [-.35, .83, 0]]), "water")
    out = s.t["start_draft"](title="w", task="optimize_geometry", structure_id="s1",
                             backend="xtb")
    assert out["next"] == "engine" and any("xtb:" in f for f in out["facts"])
    did = out["draft_id"]
    args = dict(draft_id=did, setting="engine", reason="quick test",
                source="agent judgement")
    assert not s.t["present_setting"](**args, value={"name": "cp2k"})["ok"]
    out = s.t["present_setting"](**args, value={"name": "xtb"})
    assert out["accepted"] is False and "ENGINE" in user.cards[-1]
    assert "name = xtb" in user.cards[-1]
    # the user wants cp2k: a new draft, which starts with the engine again
    out = s.t["start_draft"](title="w", task="optimize_geometry", structure_id="s1")
    assert out["settings_in_order"][:3] == ["engine", "geometry", "boundary"]
    assert not s.t["present_setting"](
        draft_id=out["draft_id"], setting="geometry", value={}, reason="r",
        source="agent judgement", answer="cp2k it is")["ok"]   # engine first


# --------------------------------------------------------------------------- #
#  What the user sees around a run, and what is kept
# --------------------------------------------------------------------------- #
def test_run_keeps_every_step_and_prints_the_result(make):
    from ase.io import read
    s = make()
    said = []
    s._say = said.append
    out = s.t["run_plan"](mock_plan(s))
    assert out["ok"], out
    ws = Path(out["workspace"])
    steps = read(ws / "optimization.traj", ":")
    assert len(steps) >= 1 and all(np.isfinite(a.get_potential_energy()) for a in steps)
    assert "PLAN" in (ws / "confirmed.txt").read_text()
    assert len(said) == 1 and "converged" in said[0]
    assert "final coordinates" in said[0] and "\n    O " in said[0]
    assert "printed for the user" in out["shown_to_user"]


def test_confirmation_shows_the_cp2k_input_and_can_open_a_viewer(data, make,
                                                                  monkeypatch):
    launched = []
    monkeypatch.setattr("subprocess.Popen", lambda cmd, **kw: launched.append(cmd))
    s = make(answer=False)
    configure(input_viewer="kate")
    s.t["run_plan"](s.t["propose_plan"](**cu_args(s))["plan_id"])
    text = s.asked[0]["text"]
    assert "CP2K input (for the starting geometry):" in text and "&FORCE_EVAL" in text
    assert launched and launched[0][0] == "kate"
    path = Path(launched[0][1])
    assert path.read_text().count("&FORCE_EVAL") == 1
    assert path.parent.parent == Path(get_config().workdir)


def test_confirmation_shows_the_xtb_command(make):
    s = make(answer=False)
    s.add(molecule("H2O"), "w")
    plan = s.t["propose_plan"](title="x", task="optimize_geometry", structure_id="s1",
                               backend="xtb", rationale=why("method"))
    assert plan["ok"], plan
    s.t["run_plan"](plan["plan_id"])
    text = s.asked[0]["text"]
    assert "--gfn 2 --chrg 0 --grad" in text and "coord.xyz:" in text


def test_xtb_cards_get_facts_about_xtb_itself(data, make):
    user = User()
    s = make()
    s._asker = user
    s.add(Atoms("OH2", [[0, 0, 0], [.9, 0, 0], [-.35, .83, 0]]), "water")
    s.t["read_cp2k_doc"]("guide:cutoff.txt")
    s.did = s.t["start_draft"](title="w", task="single_point", structure_id="s1",
                               backend="xtb")["draft_id"]
    _settle_engine(s)
    args = dict(draft_id=s.did, reason="r", source="agent judgement")
    out = s.t["present_setting"](**args, setting="geometry", value={})
    assert any("standalone xtb program" in f for f in out["facts"])
    assert any("only GFN2-xTB can be chosen" in f for f in out["facts"])
    cited = s.t["present_setting"](**dict(args, source="guide:cutoff.txt"),
                                   setting="method", value={"name": "GFN2-xTB"},
                                   quote=QUOTE)
    assert not cited["ok"] and "do not describe the xtb program" in cited["error"]
    out = s.t["present_setting"](**args, setting="method", value={"name": "GFN2-xTB"})
    assert any("10 electrons when neutral" in f for f in out["facts"])
    s.t["search_cp2k_docs"]("spin")
    assert not s.t["present_setting"](**args, setting="spin", value={
        "charge": 0, "multiplicity": 2, "spin_polarized": True})["ok"]
    assert s.t["present_setting"](**args, setting="spin", value={
        "charge": 0, "multiplicity": 1})["accepted"]
    assert "electrons: 10" in user.cards[-1]


def test_xtb_manual_is_searchable_and_matches_the_installed_xtb(docs):
    hits = docs.search("number of unpaired electrons uhf", kind="xtb")
    assert hits and all(h["ref"].startswith("xtb:") for h in hits)
    assert docs.contains("xtb:man_xtb.txt", "specify parametrisation of GFN-xTB")
    assert "\x1b" not in docs.read("xtb:man_xtb.txt", max_chars=10 ** 6)["text"]
    assert not docs.search("number of unpaired electrons uhf", kind="guide") or all(
        h["ref"].startswith("guide:") for h in docs.search("uhf", kind="guide"))


def test_xtb_cards_carry_fixed_manual_passages_that_can_be_quoted(data, make):
    user = User()
    s = make()
    s._asker = user
    s.add(Atoms("OH2", [[0, 0, 0], [.9, 0, 0], [-.35, .83, 0]]), "water")
    out = s.t["start_draft"](title="w", task="optimize_geometry", structure_id="s1",
                             backend="xtb")
    assert any(f.startswith("xtb manual (xtb:man_xtb.txt): The xtb(1) program")
               for f in out["facts"])
    s.did = out["draft_id"]
    args = dict(draft_id=s.did, reason="r", source="agent judgement")
    s.t["present_setting"](**args, setting="engine", value={"name": "xtb"})
    out = s.t["present_setting"](**args, setting="geometry", value={})
    method_facts = " | ".join(out["facts"])
    assert "--gfn INT specify parametrisation of GFN-xTB (default = 2)" in method_facts
    first = s.t["present_setting"](**args, setting="method", value={"name": "GFN2-xTB"})
    assert first["accepted"]
    spin = dict(args, source="xtb:man_xtb.txt",
                quote="specify number of unpaired electrons as INT")
    # quotable without the agent opening the page: it was handed over verbatim
    assert s.t["present_setting"](**spin, setting="spin",
                                  value={"charge": 0, "multiplicity": 1})["accepted"]
    out = s.t["present_setting"](**dict(args, source="guide:cutoff.txt",
                                        quote=QUOTE), setting="optimization",
                                 value=VALUES["optimization"])
    assert not out["ok"] and "do not describe the xtb program" in out["error"]
    assert s.t["start_draft"](title="w", task="optimize_geometry",
                              structure_id="s1")["ok"]   # cp2k drafts unaffected


def test_add_adsorbate_places_co_upright_on_the_named_site(make):
    s = make()
    from ase.build import fcc111
    s.add(fcc111("Cu", (2, 2, 4), vacuum=10.0, periodic=False), "Cu(111)")
    s.structures["s1"].pbc = [True, True, False]
    for site in ("ontop", "bridge", "fcc", "hcp"):
        out = s.t["add_adsorbate"]("s1", "CO", site, 1.9)
        assert out["ok"], out
        a = s.structures[out["structure_id"]]
        new = out["adsorbate_atoms"]
        c = next(i for i in new if a[i].symbol == "C")
        o = next(i for i in new if a[i].symbol == "O")
        assert a.positions[o, 2] > a.positions[c, 2] + 1.0       # C down, O up
        assert abs(a.positions[c, 2] - a.positions[:16, 2].max() - 1.9) < 1e-6
        assert out["bonds_through"].startswith("C ")
        assert site.replace("ontop", "top") in out["site"]
    assert not s.t["add_adsorbate"]("s1", "CO", "hollow", 1.9)["ok"]
    assert not s.t["add_adsorbate"]("s1", "Unobtainium", "fcc", 1.9)["ok"]
    w = s.t["add_adsorbate"]("s1", "H2O", "ontop", 2.2)
    a = s.structures[w["structure_id"]]
    o = next(i for i in w["adsorbate_atoms"] if a[i].symbol == "O")
    assert all(a.positions[i, 2] > a.positions[o, 2] for i in w["adsorbate_atoms"]
               if i != o)                                       # H atoms point up
    up = s.t["add_adsorbate"]("s1", "CO", "ontop", 1.9, binding_element="O")
    assert up["bonds_through"].startswith("O ")


def test_edit_structure_says_where_the_file_is(make, monkeypatch, tmp_path):
    from dspy_cp2k import editor
    s = make()
    s.add(molecule("H2O"), "w")

    def fake(atoms, *, title, stage_dir, **kw):
        assert stage_dir.startswith(get_config().workdir)
        return editor.ReviewResult([atoms], False, True,
                                   os.path.join(stage_dir, "w.xyz"), "skipped")
    monkeypatch.setattr(editor, "review_structure", fake)
    monkeypatch.chdir(tmp_path)
    out = s.t["edit_structure"]("s1", title="my water")
    assert out["ok"] and out["file"] == "w.xyz"
    assert out["folder"].startswith(os.path.join("work", "edits", "my_water_"))


def test_viewer_copies_are_kept_with_the_runs(make, monkeypatch, tmp_path):
    from dspy_cp2k import visualize
    monkeypatch.setattr(visualize, "best_backend", lambda: "file")
    monkeypatch.chdir(tmp_path)
    s = make()
    s.add(molecule("H2O"), "water")
    out = s.t["show_structure"]("s1")
    assert out["ok"] and "nothing saved from it comes back" in out["view_only"]
    kept = list((Path(get_config().workdir) / "structures").glob("s1_*.xyz"))
    assert len(kept) == 1


def test_chat_warns_when_started_inside_the_environment(monkeypatch, capsys, tmp_path):
    import sys as _sys
    from dspy_cp2k import __main__ as cli
    monkeypatch.chdir(_sys.prefix)
    monkeypatch.setattr(cli, "_build_lm_chain", lambda args: "x/y")
    monkeypatch.setattr("dspy_cp2k.harness.build_agent",
                        lambda **kw: (_ for _ in ()).throw(RuntimeError("stop")))
    monkeypatch.setattr("dspy_cp2k.harness.dspy_available", lambda: True)
    cli.main(["chat", "--lm", "x/y"])
    assert "you are inside the Python environment" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
#  Electrostatics
# --------------------------------------------------------------------------- #
def _periodic_draft(make, atoms, user, charge=0, task="single_point"):
    s = make()
    s._asker = user
    s.add(atoms, "system")
    s.t["read_cp2k_doc"]("guide:cutoff.txt")
    s.t["list_element_options"]("Cu", "PBE")
    out = s.t["start_draft"](title="t", task=task, structure_id="s1")
    s.did, s.order = out["draft_id"], out["settings_in_order"]
    _settle_engine(s)

    def present(setting, value=None, **kw):
        kw.setdefault("source", "guide:cutoff.txt")
        kw.setdefault("quote", QUOTE)
        if value is None:
            value = dict(VALUES[setting])
            if setting == "spin":
                value = {"charge": charge, "multiplicity": 1}
            if setting == "kpoints":
                value = {"grid": [2 if p else 1 for p in atoms.pbc]}
        return s.t["present_setting"](draft_id=s.did, setting=setting,
                                      reason=kw.pop("reason", "because"),
                                      value=value, **kw)
    s.present = present
    for step in s.order[1:s.order.index("electrostatics")]:
        out = s.present(step)
        assert out.get("accepted"), (step, out)
    return s


def _slab(layers=4):
    from ase.build import fcc111
    slab = fcc111("Cu", (1, 2, layers), a=3.61, vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    return slab


def test_slab_electrostatics_comes_after_the_charge(data, make):
    user = User()
    s = _periodic_draft(make, _slab(), user)
    assert "boundary" not in s.order
    assert s.order.index("electrostatics") == s.order.index("spin") + 1
    facts = " | ".join(s.drafts[s.did].facts("electrostatics"))
    assert "'dipole_correction'" in facts and "'analytic'" in facts
    assert not s.present("electrostatics", {"model": "makov_payne"})["ok"]
    assert s.present("electrostatics", {"model": "dipole_correction"})["accepted"]
    assert "surface-dipole correction" in user.cards[-1]
    # changing the charge reopens it
    out = s.present("spin", {"charge": -2, "multiplicity": 1})
    assert "electrostatics" in out.get("reopened", [])


def test_charged_slab_must_use_an_electrode(data, make):
    user = User()
    s = _periodic_draft(make, _slab(), user, charge=-2)
    facts = " | ".join(s.drafts[s.did].facts("electrostatics"))
    assert "no vacuum-independent energy" in facts
    for model in ("dipole_correction", "none", "analytic"):
        out = s.present("electrostatics", {"model": model})
        assert not out["ok"] and "['electrode']" in out["error"]
    out = s.present("electrostatics", {"model": "electrode", "electrode_gap_A": 30})
    assert not out["ok"] and "at least 2 A" in out["error"]
    assert s.present("electrostatics", {"model": "electrode", "electrode_gap_A": 5,
                                        "electrode_potential_V": 0})["accepted"]
    assert "grounded planar electrode 5 A above" in user.cards[-1]
    for step in s.order[s.order.index("electrostatics") + 1:]:
        assert s.present(step)["accepted"], step
    plan = s.plans[s.t["finish_draft"](s.did)["plan_id"]]
    assert plan.calc_kwargs["electrostatics"] == "electrode"
    assert plan.calc_kwargs["electrode_gap"] == 5.0
    assert "POISSON_SOLVER IMPLICIT" in plan.input_text


def test_hexagonal_charged_slab_is_told_to_use_a_rectangular_cell(data, make):
    from ase.build import fcc111
    slab = fcc111("Cu", (1, 1, 4), a=3.61, vacuum=8.0)
    slab.pbc = [True, True, False]
    s = _periodic_draft(make, slab, User(), charge=-2)
    out = s.present("electrostatics", {"model": "electrode", "electrode_gap_A": 5})
    assert not out["ok"] and "rectangular" in out["error"]


def test_charged_bulk_offers_makov_payne(data, make, monkeypatch):
    from dspy_cp2k import calculations
    user = User()
    s = _periodic_draft(make, bulk("Cu", cubic=True), user, charge=-2)
    assert not s.present("electrostatics", {"model": "electrode"})["ok"]
    out = s.present("electrostatics", {"correction": "makov_payne"})
    assert not out["ok"] and "epsilon" in out["error"]
    assert s.present("electrostatics", {"correction": "makov_payne",
                                        "epsilon": 1})["accepted"]
    assert "Makov-Payne correction for this cell" in user.cards[-1]
    for step in s.order[s.order.index("electrostatics") + 1:]:
        assert s.present(step)["accepted"], step
    plan_id = s.t["finish_draft"](s.did)["plan_id"]
    monkeypatch.setattr(calculations, "single_point",
                        lambda atoms, **kw: {"energy_eV": -100.0, "converged": True})
    said = []
    s._say = said.append
    out = s.t["run_plan"](plan_id)
    assert out["ok"], out
    from dspy_cp2k.charge_corrections import makov_payne
    expected = makov_payne(-2, s.plans[plan_id].atoms.cell.array, 1)["correction_eV"]
    assert out["energy_corrected_eV"] == pytest.approx(-100.0 + expected)
    assert "charge correction" in said[0]


def test_charged_bulk_without_correction_is_flagged(data, make):
    user = User()
    s = _periodic_draft(make, bulk("Cu", cubic=True), user, charge=-2)
    assert s.present("electrostatics", {"correction": "none"})["accepted"]
    assert "! no finite-size correction" in user.cards[-1]


def test_makov_payne_is_refused_for_variable_cell(data, make):
    s = _periodic_draft(make, bulk("Cu", cubic=True), User(), charge=-2,
                        task="optimize_cell")
    out = s.present("electrostatics", {"correction": "makov_payne", "epsilon": 1})
    assert not out["ok"] and "variable-cell" in out["error"]


def test_madelung_constants():
    from dspy_cp2k.charge_corrections import madelung_potential, makov_payne
    assert -madelung_potential(np.eye(3) * 10) * 10 == pytest.approx(2.837297, abs=1e-6)
    fcc = 0.5 * 10 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    vol = abs(np.linalg.det(fcc))
    assert -madelung_potential(fcc) * vol ** (1 / 3) == pytest.approx(2.8883, abs=1e-4)
    assert makov_payne(1, np.eye(3) * 10)["correction_eV"] == pytest.approx(2.0428,
                                                                            abs=1e-3)
    assert makov_payne(2, np.eye(3) * 10, epsilon=4)["correction_eV"] == pytest.approx(
        2.0428, abs=1e-3)


def test_electrostatics_facts_quote_the_real_cp2k_manual():
    from dspy_cp2k.cp2k_docs import Docs
    from dspy_cp2k.drafts import Draft, Choice
    d = Draft("t", "single_point", "cp2k", "s1", _slab(), docs=Docs())
    d.accepted["spin"] = Choice({"charge": -2, "multiplicity": 1}, "r", "j")
    facts = d.facts("electrostatics")
    quoted = [f for f in facts if f.startswith("CP2K manual (guide:")]
    assert any("no vacuum-independent isolated limit" in f for f in quoted)
    assert any("planar countercharges" in f for f in quoted)
    b = Draft("t", "single_point", "cp2k", "s1", bulk("Cu", cubic=True), docs=Docs())
    b.accepted["spin"] = Choice({"charge": -2, "multiplicity": 1}, "r", "j")
    assert any("homogeneous compensating background" in f
               for f in b.facts("electrostatics"))


def test_dipole_correction_needs_enough_vacuum(data, make):
    from ase.build import fcc111
    thin = fcc111("Cu", (1, 2, 4), a=3.61, vacuum=6.0, orthogonal=True)
    thin.pbc = [True, True, False]
    s = _periodic_draft(make, thin, User())
    out = s.present("electrostatics", {"model": "dipole_correction"})
    assert not out["ok"] and "at least 15 A of vacuum" in out["error"]
    assert s.present("electrostatics", {"model": "analytic"})["accepted"]


# --------------------------------------------------------------------------- #
#  run.py: repeating a calculation without the agent
# --------------------------------------------------------------------------- #
def _run_script(folder, out):
    import subprocess
    import sys as _sys
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    return subprocess.run([_sys.executable, str(folder / "run.py"), str(out)],
                          capture_output=True, text=True, env=env, timeout=300)


def test_run_py_repeats_the_calculation(make, tmp_path):
    s = make()
    out = s.t["run_plan"](mock_plan(s, fmax=0.1, max_steps=7))
    ws = Path(out["workspace"])
    text = (ws / "run.py").read_text()
    assert "calculations.optimize_geometry(atoms, **kwargs)" in text
    assert "'fmax': 0.1" in text and "'max_steps': 7" in text
    done = _run_script(ws, tmp_path / "again")
    assert done.returncode == 0, done.stderr[-2000:]
    again = json.loads((tmp_path / "again" / "result.json").read_text())
    original = json.loads((ws / "result.json").read_text())
    assert again["energy_final_eV"] == pytest.approx(original["energy_final_eV"])
    assert again["steps"] == original["steps"]
    assert (tmp_path / "again" / "final.xyz").exists()
    assert (tmp_path / "again" / "optimization.traj").exists()
    assert "saved in:" in done.stdout


def test_run_py_carries_every_cp2k_setting(data, make):
    s = make()
    plan_id = s.t["propose_plan"](**cu_args(s))["plan_id"]
    plan = s.plans[plan_id]
    from dspy_cp2k import rerun
    text = rerun.script(plan)
    compile(text, "run.py", "exec")
    namespace = {}
    exec(text.split("\ndef main")[0].replace("from dspy_cp2k import calculations", ""),
         {"__file__": "/x/run.py"}, namespace)
    assert namespace["SETTINGS"] == rerun.run_kwargs(plan)
    assert namespace["SETTINGS"]["backend"] == "cp2k"
    assert "MONKHORST-PACK 4 4 4" in namespace["SETTINGS"]["kpoints_section"]
    assert "workdir_root" not in namespace["SETTINGS"]


# --------------------------------------------------------------------------- #
#  Tight binding in CP2K, and placing molecules on slabs
# --------------------------------------------------------------------------- #
def _gan_slab(rep=(2, 1, 1), layers=2):
    from ase.build import surface
    s = surface(bulk("GaN", "wurtzite", a=3.19, c=5.19), (1, 0, 0), layers,
                vacuum=10.0, periodic=False).repeat(rep)
    s.pbc = [True, True, False]
    return s


def test_tight_binding_draft_for_a_slab(data, make):
    user = User()
    s = make()
    s._asker = user
    s.add(_gan_slab(), "GaN m-plane")
    s.t["read_cp2k_doc"]("guide:cutoff.txt")
    out = s.t["start_draft"](title="t", task="optimize_geometry", structure_id="s1",
                             backend="cp2k-tb")
    assert out["settings_in_order"] == ["engine", "geometry", "method", "spin",
                                        "kpoints", "smearing", "optimization"]
    s.did = out["draft_id"]
    a = dict(draft_id=s.did, reason="r", source="guide:cutoff.txt", quote=QUOTE)
    p = lambda setting, value: s.t["present_setting"](setting=setting, value=value, **a)  # noqa: E731
    assert p("engine", {"name": "cp2k-tb"})["accepted"]
    out = p("geometry", {})
    assert any("tblite" in f for f in out["facts"])
    assert not p("method", {"name": "GFN3"})["ok"]
    assert p("method", {"name": "gfn2-xtb"})["accepted"]
    assert not p("spin", {"charge": -1, "multiplicity": 2})["ok"]   # periodic + charged
    assert p("spin", {"charge": 0, "multiplicity": 1})["accepted"]
    assert p("kpoints", {"grid": [2, 2, 1]})["accepted"]
    assert p("smearing", {"temperature": 300})["accepted"]
    assert p("optimization", dict(VALUES["optimization"], freeze_indices=[0, 1]))["accepted"]
    out = s.t["finish_draft"](s.did)
    assert out["ok"], out
    plan = s.plans[out["plan_id"]]
    text = plan.input_text
    assert "GFN_TYPE TBLITE" in text and "METHOD GFN2" in text and "&KIND" not in text
    assert "ELECTRONIC_TEMPERATURE [K] 300" in text and "SCHEME MONKHORST-PACK 2 2 1" in text
    assert "SURFACE_DIPOLE" not in text and "PERIODIC XYZ" in text
    assert plan.calc_kwargs["method"] == "GFN2"


def test_tight_binding_plan_refuses_dft_settings(data, make):
    s = make()
    s.add(_gan_slab(), "slab")
    out = s.t["propose_plan"](title="t", task="single_point", structure_id="s1",
                              backend="cp2k-tb", method="GFN1", cutoff=400,
                              rationale=why("method", "spin", "kpoints", "smearing"))
    assert not out["ok"] and any("cutoff" in p for p in out["problems"])
    out = s.t["propose_plan"](title="t", task="neb", structure_id="s1",
                              backend="cp2k-tb", rationale=why("method", "spin"))
    assert not out["ok"]


def _ibuprofen_like():
    # an elongated, non-planar molecule with a COOH group (propionic acid)
    return molecule("CH3CH2COOH") if "CH3CH2COOH" in __import__(
        "ase.collections", fromlist=["g2"]).g2.names else molecule("CH3COOH")


def test_place_molecule_orientations(make):
    s = make()
    s.add(_gan_slab((4, 2, 1)), "slab")
    s.add(_ibuprofen_like(), "acid")
    flat = s.t["place_molecule"]("s1", "s2", 2.5, "flat")
    up = s.t["place_molecule"]("s1", "s2", 2.5, "upright", "O")
    assert flat["ok"] and up["ok"], (flat, up)
    top = s.structures["s1"].positions[:, 2].max()
    for out in (flat, up):
        a = s.structures[out["structure_id"]]
        z = a.positions[out["molecule_atoms"], 2]
        assert abs(z.min() - top - 2.5) < 1e-6          # lowest atom 2.5 A up
        assert out["closest_to_surface_A"] >= 2.5 - 1e-6
    zf = s.structures[flat["structure_id"]].positions[flat["molecule_atoms"], 2]
    zu = s.structures[up["structure_id"]].positions[up["molecule_atoms"], 2]
    assert np.ptp(zu) > np.ptp(zf)                       # upright is taller
    a = s.structures[up["structure_id"]]
    ox = [i for i in up["molecule_atoms"] if a[i].symbol == "O"]
    assert a.positions[ox, 2].mean() < zu.mean()          # COOH faces down
    assert len(a) == len(s.structures["s1"]) + len(s.structures["s2"])


def test_place_molecule_refuses_bad_placements(make):
    s = make()
    s.add(_gan_slab((4, 2, 1)), "slab")
    s.add(molecule("CH3COOH"), "acid")
    assert not s.t["place_molecule"]("s2", "s1", 2.5)["ok"]          # swapped
    assert not s.t["place_molecule"]("s1", "s2", 2.5, "sideways")["ok"]
    assert not s.t["place_molecule"]("s1", "s2", 2.5, "flat", "Cl")["ok"]
    slab = s.structures["s1"]
    top = int(np.argmax(slab.positions[:, 2]))
    s.add(Atoms("O"), "O atom")
    over = s.t["place_molecule"]("s1", "s3", 0.3,
                                 position=list(slab.get_scaled_positions()[top, :2]))
    assert not over["ok"] and "far closer than a bond" in over["error"]
    s.add(molecule("CO"), "CO")
    assert s.t["place_molecule"]("s1", "s4", 2.0, "upright", "C")["ok"]
    out = s.t["place_molecule"]("s1", "s2", 12.0, "upright")
    assert not out["ok"] and "vacuum" in out["error"]
    one = s.add(_gan_slab((1, 1, 1)), "1x1 slab")
    tight = s.t["place_molecule"](one, "s2", 2.5, "flat")
    assert not tight["ok"] and "periodic copies" in tight["error"]
    snug = s.t["place_molecule"]("s1", "s2", 2.5, "flat")
    assert snug["ok"] and snug["clearance_to_periodic_copies_A"] > 1.5
