"""One conversation: structures, plans, and the tools the agent may call.

* Structures are kept here and passed around as short ids, so coordinates never
  travel through the language model.
* CP2K settings are the agent's choice, informed by ``search_cp2k_docs`` and
  ``list_element_options``.
* Every setting is presented to the user on its own with ``present_setting``
  and needs an explicit yes (see :mod:`dspy_cp2k.drafts`).
* ``run_plan`` always asks the human. The agent has no tool that changes that.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import operator
import os
import re
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from ase import Atoms

from . import approval as _approval
from . import calculations as _calc
from . import cp2k_library as _library
from . import editor as _editor
from . import tools as _tools
from . import visualize as _visualize
from . import workspace as _workspace
from .config import get_config
from .cp2k_docs import get_docs
from .drafts import (Asker, Choice, ChoiceError, Draft, ask_in_terminal,
                     split_acceptance, unsupported_numbers)
from .plans import Plan, build_plan


_FUNCS = {f: getattr(math, f) for f in
          ("sqrt", "exp", "log", "log10", "sin", "cos", "tan")}
_FUNCS.update(abs=abs, min=min, max=max, round=round)
_CONSTS = {"pi": math.pi, "e": math.e}
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.Pow: operator.pow}
_CMPOPS = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
           ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}


def _arithmetic(expression: str):
    """Evaluate plain arithmetic safely (no names, attributes or calls beyond
    the listed math functions)."""
    if len(expression) > 500:
        raise ValueError("expression too long")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.Compare):
            left, ok = ev(node.left), True
            for op, comp in zip(node.ops, node.comparators):
                if type(op) not in _CMPOPS:
                    raise ValueError("unsupported comparison")
                right = ev(comp)
                ok = ok and _CMPOPS[type(op)](left, right)
                left = right
            return ok
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"not allowed in a calculation: {ast.dump(node)[:60]}")

    return ev(ast.parse(expression.strip(), mode="eval"))


def _print_result(text: str) -> None:
    from . import style
    print("\n" + style.result(text), flush=True)


def _shown_path(path) -> str:
    """A path as shown to the model: relative to the working directory."""
    rel = os.path.relpath(str(path))
    return rel if not rel.startswith("..") else os.path.basename(str(path))


def _surface_site(slab, site: str, near: int):
    """Cartesian position of a site on the top layer, and a description."""
    z = slab.positions[:, 2]
    top = np.where(z > z.max() - 0.5)[0]
    below = np.where((z < z.max() - 0.5) & (z > z.max() - 3.5))[0]
    if near < 0:
        centre = slab.cell[:2, :2].sum(axis=0) / 2
        near = int(top[np.argmin(np.linalg.norm(slab.positions[top, :2] - centre,
                                                axis=1))])
    if near not in top:
        raise ValueError(f"atom {near} is not in the top layer {top.tolist()}")
    origin = slab.positions[near]
    # neighbours in the top layer, as minimum-image vectors from 'near'
    vecs = []
    for j in top:
        if j == near:
            continue
        for i in (-1, 0, 1):
            for k in (-1, 0, 1):
                v = slab.positions[j] + i * slab.cell[0] + k * slab.cell[1] - origin
                vecs.append(v)
    vecs = np.array(vecs) if vecs else np.zeros((0, 3))
    if site == "ontop":
        return origin.copy(), f"on top of atom {near}"
    if not len(vecs):
        raise ValueError("the top layer has only one atom per cell; make a "
                         "supercell first")
    dist = np.linalg.norm(vecs[:, :2], axis=1)
    nn = vecs[dist < dist.min() + 0.3]
    if site == "bridge":
        return origin + nn[0] / 2, f"bridge between atom {near} and its neighbour"
    # hollows: triangles of 'near' and two neighbours that are neighbours too
    for a in range(len(nn)):
        for b in range(a + 1, len(nn)):
            if abs(np.linalg.norm((nn[a] - nn[b])[:2]) - dist.min()) < 0.3:
                c = origin + (nn[a] + nn[b]) / 3
                lateral = [np.linalg.norm(_mic2d(slab, slab.positions[i] - c)[:2])
                           for i in below]
                kind = "hcp" if lateral and min(lateral) < 0.6 else "fcc"
                if kind == site:
                    return c, (f"{site} hollow next to atom {near} "
                               + ("(an atom in the layer below)" if kind == "hcp"
                                  else "(no atom in the layer below)"))
    raise ValueError(f"no {site} hollow found next to atom {near}")


def _mic2d(slab, v):
    """Shortest periodic image of ``v`` in the surface plane."""
    best = v
    for i in (-1, 0, 1):
        for k in (-1, 0, 1):
            w = v + i * slab.cell[0] + k * slab.cell[1]
            if np.linalg.norm(w[:2]) < np.linalg.norm(best[:2]):
                best = w
    return best


def _xyz(atoms) -> str:
    return "\n".join(f"{s:<2} {x:12.6f} {y:12.6f} {z:12.6f}" for s, (x, y, z)
                     in zip(atoms.get_chemical_symbols(), atoms.positions))


def _plain(obj):
    """Recursively convert to plain JSON types."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


class Session:
    """State and tools for one user conversation."""

    def __init__(self, prompter: Optional[_approval.Prompter] = None, docs=None,
                 asker: Optional[Asker] = None,
                 say: Optional[Callable[[str], None]] = None):
        self._asker = asker or ask_in_terminal
        self._say = say or _print_result
        self.drafts: Dict[str, Draft] = {}
        self._searched = False       # looked anything up since the last choice?
        self._listed: set = set()    # elements whose options were listed
        self._evidence: List[str] = []   # tool results since the last settled choice
        self._lookups: List[str] = []    # lookups since the user last spoke
        self._question = ""              # what the user last asked, if unanswered
        self._facts_given: List[str] = []  # tool facts on settled settings
        self._prompter = prompter or _approval.InteractivePrompter()
        self._docs = docs
        self.structures: Dict[str, Any] = {}
        self.labels: Dict[str, str] = {}
        self.plans: Dict[str, Plan] = {}
        self.results: Dict[str, Dict] = {}
        self.read_refs: set = set()  # pages actually opened; only these may be cited

    # ------------------------------------------------------------------ #
    @property
    def docs(self):
        if self._docs is None:
            self._docs = get_docs()
        return self._docs

    def add(self, atoms, label: str) -> str:
        sid = f"s{len(self.structures) + 1}"
        self.structures[sid] = atoms.copy()
        self.labels[sid] = label
        return sid

    def _describe(self, sid: str) -> Dict:
        a = self.structures[sid]
        out = {"structure_id": sid, "label": self.labels[sid],
               "formula": a.get_chemical_formula(), "natoms": len(a),
               "pbc": a.get_pbc(), "cell_lengths_A": np.round(a.cell.lengths(), 3),
               "cell_angles": np.round(a.cell.angles(), 2)}
        if len(a) > 1:
            d = a.get_all_distances(mic=bool(a.get_pbc().any()))
            out["shortest_distance_A"] = round(float(d[np.triu_indices(len(a), 1)].min()), 3)
        return out

    def _new(self, atoms, label: str, **more) -> Dict:
        return {"ok": True, **self._describe(self.add(atoms, label)), **more}

    def _from_payload(self, res: Dict, label: str, *keep: str) -> Dict:
        if not res.get("ok"):
            return res
        return self._new(_tools._atoms_from_payload(res), label,
                         **{k: res[k] for k in keep if res.get(k) is not None})

    def tools(self) -> List[Callable]:
        """The agent's tools. Every one returns a JSON-able dict, never raises."""
        methods = [
            self.status, self.calculate, self.search_cp2k_docs, self.read_cp2k_doc,
            self.list_element_options, self.get_structure, self.build_molecule,
            self.build_slab, self.make_supercell, self.set_periodicity,
            self.add_adsorbate, self.place_molecule, self.edit_structure,
            self.show_structure,
            self.list_layers,
            self.start_draft, self.preview_input, self.present_setting,
            self.finish_draft,
            self.show_plan, self.run_plan,
        ]
        return [self._safe(m) for m in methods]

    def _safe(self, method: Callable) -> Callable:
        name = method.__name__

        def wrapper(*args, **kwargs):
            try:
                out = _plain(method(*args, **kwargs))
                if name != "present_setting":
                    self._evidence.append(json.dumps(out))
                    if name.startswith(("search_", "read_", "list_", "preview_",
                                        "calculate")):
                        self._lookups.append(name)
                return out
            except KeyError as exc:
                return {"ok": False, "error": f"unknown id {exc}"}
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        wrapper.__name__ = method.__name__
        wrapper.__doc__ = inspect.getdoc(method)
        wrapper.__signature__ = inspect.signature(method)
        wrapper.__annotations__ = dict(method.__annotations__)
        return wrapper

    # ------------------------------------------------------------------ #
    #  Information
    # ------------------------------------------------------------------ #
    def status(self) -> Dict:
        """List structures, plans and results so far, and what is installed."""
        cfg = get_config()
        return {
            "ok": True,
            "structures": [self._describe(s) for s in self.structures],
            "plans": {p.id: f"{p.status}: {p.title}" for p in self.plans.values()},
            "results": self.results,
            "cp2k_command": cfg.cp2k_binary,
            "cp2k_version": self.docs.version or "not found",
            "backends": {"cp2k": "any system",
                         "xtb": "isolated molecules only, cheap",
                         "mock": "synthetic numbers, for rehearsal only"},
        }

    def calculate(self, expression: str) -> Dict:
        """Evaluate arithmetic, e.g. '12.02 * 60' or '14.5**3 / (14.5*14*14)'.

        Use it for every number you derive (sums, ratios, percentages, unit
        conversions) instead of working it out yourself. Allowed: + - * / // %
        **, parentheses, comparisons (< <= > >= ==), pi, e, and sqrt, exp, log,
        log10, sin, cos, tan, abs, min, max, round.
        """
        value = _arithmetic(expression)
        return {"ok": True, "expression": expression, "result": value}

    def search_cp2k_docs(self, query: str, kind: str = "", limit: int = 6) -> Dict:
        """Search the documentation. Do this before choosing settings.

        kind: 'guide' for CP2K advice on how to choose, 'input' for the exact
        keywords of the installed CP2K, 'xtb' for the xtb program (its man page
        and manual), or '' for all. Returns refs for read_cp2k_doc.
        """
        self._searched = True
        hits = self.docs.search(query, limit=min(int(limit), 15), kind=kind or None)
        return {"ok": True, "hits": hits, "cp2k_version": self.docs.version}

    def read_cp2k_doc(self, ref: str, find: str = "", offset: int = 0) -> Dict:
        """Read a documentation page by its ref, e.g. 'guide:methods/dft/cutoff.txt',
        'input:FORCE_EVAL/DFT/SCF/SMEAR' or 'xtb:man_xtb.txt'. find: jump to
        this text.
        """
        page = self.docs.read(ref, offset=int(offset), find=find)
        if page is None:
            return {"ok": False, "error": f"no page '{ref}'; use search_cp2k_docs"}
        if page["text"]:
            self.read_refs.add(ref)
        return {"ok": True, **page}

    def list_element_options(self, element: str, functional: str = "") -> Dict:
        """List the basis sets and potentials installed for an element.

        Use exact names from here in propose_plan. functional (e.g. 'PBE')
        restricts the potentials to matching ones. A basis and potential must be
        for the same number of valence electrons.
        """
        out = _library.options(element, functional)
        if not out["potentials"]:
            return {"ok": False, "error": f"no potentials for '{element}'"
                    + (f" with {functional}" if functional else "")}
        self._listed.add(element)
        return {"ok": True, **out}

    # ------------------------------------------------------------------ #
    #  Geometry
    # ------------------------------------------------------------------ #
    def get_structure(self, query: str, source: str = "materials_project",
                      index: int = 0) -> Dict:
        """Load a structure and return its structure_id.

        source: 'materials_project' (query is an mp-id or formula), 'local_file'
        (query is a path the user gave), or 'sample' (Si, GaN, Cu, Pt, TiO2, H2O).
        """
        return self._from_payload(
            _tools.fetch_structure(query, source=source, index=int(index)),
            # Only the file name: the directory is the user's business.
            f"{os.path.basename(query)} from {source}", "energy_above_hull",
            "n_matches", *([] if source == "local_file" else ["ref"]))

    def build_molecule(self, smiles: str) -> Dict:
        """Build an isolated molecule from a SMILES string."""
        return self._from_payload(_tools.build_molecule(smiles), smiles)

    def build_slab(self, structure_id: str, miller_indices: List[int],
                   layers: int = 4, vacuum: float = 12.0) -> Dict:
        """Cut a slab from a bulk structure, with vacuum on both sides."""
        from ase.build import surface

        slab = surface(self.structures[structure_id],
                       tuple(int(i) for i in miller_indices), int(layers),
                       vacuum=float(vacuum), periodic=False)
        slab.wrap()
        return self._new(slab, f"{tuple(miller_indices)} slab of {structure_id}")

    def make_supercell(self, structure_id: str, scaling: List[int]) -> Dict:
        """Repeat a structure [nx, ny, nz] times."""
        rep = tuple(int(n) for n in scaling)
        if len(rep) != 3 or min(rep) < 1:
            return {"ok": False, "error": "scaling must be three positive integers"}
        return self._new(self.structures[structure_id].repeat(rep),
                         f"{rep} supercell of {structure_id}")

    def set_periodicity(self, structure_id: str, pbc: List[bool],
                        vacuum: float = 0) -> Dict:
        """Set which axes are periodic. vacuum > 0 also re-centres the atoms with
        that much vacuum on each side along every non-periodic axis.
        """
        if len(pbc) != 3:
            return {"ok": False, "error": "pbc must be three booleans"}
        atoms = self.structures[structure_id].copy()
        atoms.set_pbc([bool(p) for p in pbc])
        axes = [i for i in range(3) if not pbc[i]]
        if vacuum and axes:
            atoms.center(vacuum=float(vacuum), axis=axes)
        return self._new(atoms, f"{structure_id} with pbc={list(pbc)}")

    def place_molecule(self, slab_id: str, molecule_id: str, height: float,
                       orientation: str = "flat", facing_down: str = "",
                       position: List[float] = [0.5, 0.5],
                       rotation_deg: float = 0.0) -> Dict:
        """Put a molecule (built or loaded earlier) on a slab's top surface.

        Placement is the user's choice: ask if they have not said.
        height: gap in A between the molecule's lowest atom and the top layer.
        orientation: 'flat' (molecular plane parallel to the surface) or
            'upright' (longest axis along the surface normal).
        facing_down: an element whose atoms should point at the surface, e.g.
            'O' for a carboxylic acid; '' leaves it as it comes.
        position: where the molecule's centre goes, as fractions of the two
            in-plane cell vectors ([0.5, 0.5] = middle of the cell).
        rotation_deg: turn the molecule about the surface normal.
        The result gives the closest contact with the surface, the clearance to
        the molecule's periodic copies, and the vacuum left above it.
        """
        slab = self.structures[slab_id].copy()
        mol = self.structures[molecule_id].copy()
        if slab.cell.rank != 3 or slab.pbc[2] or not all(slab.pbc[:2]):
            return {"ok": False, "error": "the first structure must be a slab: "
                                          "periodic in x and y, vacuum along z"}
        if any(mol.pbc):
            return {"ok": False, "error": "the second structure must be an isolated "
                                          "molecule (no periodicity)"}
        if orientation not in ("flat", "upright"):
            return {"ok": False, "error": "orientation must be 'flat' or 'upright'"}
        pos = mol.positions - mol.positions.mean(axis=0)
        # principal axes: largest spread first
        _, _, axes = np.linalg.svd(pos, full_matrices=True)   # 3 axes, even for 1-2 atoms
        if orientation == "flat":     # smallest-spread axis becomes the normal
            frame = np.array([axes[0], np.cross(axes[2], axes[0]), axes[2]])
        else:                         # longest axis becomes the normal
            frame = np.array([axes[1], np.cross(axes[0], axes[1]), axes[0]])
        pos = pos @ frame.T
        if facing_down:
            if facing_down not in mol.get_chemical_symbols():
                return {"ok": False, "error": f"the molecule has no {facing_down}"}
            down = np.array(mol.get_chemical_symbols()) == facing_down
            if pos[down, 2].mean() > 0:       # flip so those atoms point down
                pos[:, 1:] *= -1
        t = np.radians(float(rotation_deg))
        rot = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0],
                        [0, 0, 1]])
        pos = pos @ rot.T
        top = slab.positions[:, 2].max()
        u, v = [float(x) for x in position]
        centre = u * slab.cell[0] + v * slab.cell[1]
        pos[:, :2] += centre[:2]
        pos[:, 2] += top + float(height) - pos[:, 2].min()
        mol.positions = pos
        combined = slab + mol
        combined.set_cell(slab.cell)
        combined.pbc = slab.pbc
        from ase.data import covalent_radii
        n = len(slab)
        d = combined.get_all_distances(mic=True)
        contact = float(d[n:, :n].min())
        radii = covalent_radii[combined.numbers]
        squeeze = d[n:, :n] / (radii[n:, None] + radii[None, :n])
        i, j = np.unravel_index(np.argmin(squeeze), squeeze.shape)
        # clearance to the molecule's own periodic copies, in the plane
        images = []
        for ia in (-1, 0, 1):
            for ib in (-1, 0, 1):
                if (ia, ib) != (0, 0):
                    shift = ia * slab.cell[0] + ib * slab.cell[1]
                    images.append(np.linalg.norm(
                        pos[:, None, :] - (pos + shift)[None, :, :], axis=2).min())
        clearance = float(min(images))
        z = slab.positions[:, 2]
        above = float(slab.cell[2, 2] - (pos[:, 2].max() - z.min()))
        problems = []
        if squeeze[i, j] < 0.7:
            problems.append(
                f"{combined[n + i].symbol} is {d[n + i, j]:.2f} A from surface "
                f"{combined[j].symbol}, far closer than a bond "
                f"({radii[n + i] + radii[j]:.2f} A); place it higher")
        if clearance < 1.5:
            problems.append(f"the molecule overlaps its own periodic copies "
                            f"({clearance:.2f} A apart); make a bigger supercell")
        if above < 6.0:
            problems.append(f"only {above:.1f} A of vacuum is left between the "
                            "molecule and the slab's periodic image above it")
        if problems:
            return {"ok": False, "error": "; ".join(problems)}
        out = self._new(combined, f"{mol.get_chemical_formula()} on {slab_id}")
        out.update(molecule_atoms=list(range(n, len(combined))),
                   closest_to_surface_A=round(contact, 2),
                   clearance_to_periodic_copies_A=round(clearance, 2),
                   vacuum_above_molecule_A=round(above, 2))
        if clearance < 8.0:
            out["note"] = (f"the molecule is {clearance:.1f} A from its own periodic "
                           "copies; for an isolated molecule on the surface aim for "
                           "8 A or more (a bigger supercell)")
        return out

    def edit_structure(self, structure_id: str, title: str = "structure") -> Dict:
        """Open a structure in ASE-GUI for the user to edit by hand, and wait.

        Only when the user wants to move or add atoms themselves, e.g. place an
        adsorbate free-hand or turn a copy of the reactant into the product for
        a NEB (which keeps the atom order). It opens its own window, so do not
        call show_structure first. ASE-GUI can move, add and delete atoms; it
        cannot cut surfaces or make supercells (use build_slab, make_supercell).
        For an adsorbate on a named site, add_adsorbate is exact and easier.
        The result says which folder the file is in; tell the user.
        """
        folder = _editor.new_reaction_dir(prefix=_workspace.slugify(title)[:40] or "edit")
        res = _editor.review_structure(self.structures[structure_id], title=title,
                                       stage_dir=folder)
        edited = res.frames[0]
        if not edited.cell.rank and self.structures[structure_id].cell.rank:
            edited.set_cell(self.structures[structure_id].cell)
            edited.set_pbc(self.structures[structure_id].pbc)
        return self._new(edited, f"{title} (edited from {structure_id})",
                         changed=res.edited, note=res.note,
                         folder=_shown_path(folder),
                         file=os.path.basename(res.path or ""))

    def add_adsorbate(self, structure_id: str, adsorbate: str, site: str,
                      height: float, near_atom: int = -1,
                      binding_element: str = "") -> Dict:
        """Place a molecule or atom on a slab's top surface, on a named site.

        Use it when the user says where the adsorbate goes. Which adsorbate,
        site and height are the user's choice; ask if they have not said.
        adsorbate: an element ('O') or a molecule name ('CO', 'H2O', 'CH3').
        site: 'ontop', 'bridge', 'fcc' or 'hcp' (hollow sites are found from
            the layer below, so they are right for fcc(111)-like surfaces).
        height: distance in A from the binding atom to the surface plane.
        near_atom: index of a top-layer atom the site belongs to; -1 picks the
            top-layer atom nearest the middle of the cell.
        binding_element: the element that bonds to the surface. Default: the
            first element other than H as written in 'adsorbate' (C in CO, O in
            H2O and OH, N in NH3, C in CH3). Give it when that is wrong, e.g.
            'O' for methoxy written CH3O. The rest points away from the surface.
        """
        from ase.build import molecule
        from ase.data import chemical_symbols

        slab = self.structures[structure_id].copy()
        if not slab.cell.rank == 3 or slab.pbc[2]:
            return {"ok": False, "error": "needs a slab: periodic in x and y, "
                                          "vacuum along z (use build_slab)"}
        site = site.lower().replace("top", "ontop").replace("onontop", "ontop")
        if site not in ("ontop", "bridge", "fcc", "hcp"):
            return {"ok": False, "error": "site must be ontop, bridge, fcc or hcp"}
        if adsorbate in chemical_symbols:
            mol = Atoms(adsorbate)
        else:
            try:
                mol = molecule(adsorbate)
            except KeyError:
                return {"ok": False, "error": f"unknown molecule '{adsorbate}'; "
                        "use an element or an ASE g2 name such as CO, H2O, CH3"}
        site_xyz, info = _surface_site(slab, site, int(near_atom))
        written = re.findall(r"[A-Z][a-z]?", adsorbate)
        bind = binding_element or next((e for e in written if e != "H"), written[0])
        if bind not in mol.get_chemical_symbols():
            return {"ok": False, "error": f"{adsorbate} has no {bind} atom"}
        b = mol.get_chemical_symbols().index(bind)
        pos = mol.positions - mol.positions[b]
        if len(mol) > 1:     # point the rest of the molecule up, along +z
            away = pos.mean(axis=0)
            if np.linalg.norm(away) > 1e-6:
                mol.positions = pos
                mol.rotate(away, (0, 0, 1))
                pos = mol.positions
        mol.positions = pos + site_xyz + [0, 0, float(height)]
        combined = slab + mol
        d = combined.get_all_distances(mic=True)[len(slab):, :len(slab)]
        out = self._new(combined, f"{adsorbate} on the {site} site of {structure_id}")
        out.update(site=info, adsorbate_atoms=list(range(len(slab), len(combined))),
                   bonds_through=f"{bind} (atom {len(slab) + b})",
                   closest_to_surface_A=round(float(d.min()), 3))
        return out

    def show_structure(self, structure_id: str) -> Dict:
        """Display a structure to the user."""
        folder = _workspace.default_root() / "structures"
        res = _visualize.show_structure(
            self.structures[structure_id], outdir=str(folder),
            title=f"{structure_id}_{self.labels[structure_id]}"[:80])
        if res.get("backend") == "text":
            return {"ok": True, "backend": "text", "shown": False,
                    "note": "no viewer is available, so nothing was shown to the "
                            "user. They see the coordinates on the geometry card."}
        out = {"ok": True, "backend": res.get("backend"),
               "shown": res.get("shown"), "note": res.get("note")}
        if res.get("files"):
            out["view_only"] = ("the window is for looking; nothing saved from it "
                                "comes back. A copy is kept as "
                                + _shown_path(res["files"][0]))
        return out

    def list_layers(self, structure_id: str, axis: str = "z",
                    tolerance: float = 0.5) -> Dict:
        """Group atoms into layers along an axis, bottom first, with the atom
        indices to use for freeze_indices.
        """
        a = self.structures[structure_id]
        coords = a.positions[:, "xyz".index(axis)]
        layers: List[List[int]] = []
        for i in np.argsort(coords):
            if layers and coords[i] - coords[layers[-1][-1]] <= tolerance:
                layers[-1].append(int(i))
            else:
                layers.append([int(i)])
        return {"ok": True, "layers": [
            {"height_A": round(float(coords[l].mean()), 2), "indices": sorted(l),
             "elements": sorted({a[i].symbol for i in l})} for l in layers]}

    # ------------------------------------------------------------------ #
    #  Plans
    # ------------------------------------------------------------------ #
    def start_draft(self, title: str, task: str, structure_id: str,
                    backend: str = "cp2k", final_structure_id: str = "") -> Dict:
        """Start setting up a calculation. Returns the settings to decide, in order.

        task: single_point, optimize_geometry, optimize_cell, neb,
            converge_cutoff or converge_kpoints.
        backend: the engine you propose: cp2k (DFT), cp2k-tb (tight binding in
            CP2K: GFN2/GFN1/IPEA1-xTB, also for slabs and crystals, much
            cheaper), xtb (standalone, molecules only) or mock. The user sees it
            as the first setting; if they want another, start a new draft.
        """
        draft = Draft(title, task, backend, structure_id,
                      self.structures[structure_id].copy(), final_structure_id,
                      docs=self.docs)
        if final_structure_id:
            self.structures[final_structure_id]
        self.drafts[draft.id] = draft
        first = draft.next()
        return {"ok": True, "draft_id": draft.id, "settings_in_order": draft.sequence,
                "next": first, "value_format": draft.format_of(first),
                "facts": self._facts(draft, first)}

    def preview_input(self, draft_id: str) -> Dict:
        """Show the CP2K input as it stands, with undecided settings marked.

        Use it to see what the template already fixes, and to answer any
        question about what is in the input.
        """
        return {"ok": True, "cp2k_input": self.drafts[draft_id].preview()}

    def present_setting(self, draft_id: str, setting: str, value: Dict[str, Any],
                        reason: str, source: str, quote: str = "",
                        alternatives: str = "", answer: str = "") -> Dict:
        """Present ONE setting to the user and wait for their answer.

        Research it first. The user sees your value, reason, source and
        alternatives, and either accepts or replies. If they reply, answer their
        question or change the value, and present the same setting again. They
        may also ask to go back; then present that earlier setting again.

        reason: why this value suits THIS system and goal, in plain words.
        source: a docs ref you read, together with quote: a short sentence
            copied exactly from that page which supports the choice. If the
            documentation does not settle it, use source 'agent judgement'
            (only after searching) and leave quote empty.
        alternatives: what else the user could pick, and the trade-off. Only
            things value_format really allows.
        answer: if the user just asked something, your answer. Take it from a
            tool result (preview_input, the facts, the docs). If no tool can
            tell you, say you do not know.
        """
        draft = self.drafts[draft_id]
        value = dict(value or {})
        try:
            draft.check(setting, value)
            self._check_evidence(setting, reason, source, quote, draft.backend)
        except ChoiceError as exc:
            return {"ok": False, "error": str(exc), "shown_to_user": False}
        choice = Choice(value, reason.strip(), source, " ".join(quote.split()))
        said = answer.strip()
        if self._question and not said:
            return {"ok": False, "shown_to_user": False, "error":
                    f"the user asked {self._question!r}; give 'answer'"}
        choice.answer = said
        notes = self._notes(draft, setting, choice, alternatives)
        reply = self._asker(draft.card(setting, choice, alternatives, notes))
        if reply is None:
            return {"ok": False, "error": "no user is available to answer; stop here"}
        self._lookups = []
        yes, remark = split_acceptance(reply)
        if not yes:
            self._question = reply
            return {"ok": True, "accepted": False, "user_said": reply,
                    "facts": self._facts(draft, setting),
                    "next": "look up what you need, then present "
                            f"'{setting}' again with 'answer'"}
        self._facts_given += draft.facts(setting) + draft.describe(setting, choice.value)
        reopened = draft.accept(setting, choice)
        self._searched, self._question, self._evidence = False, remark, []
        pending = draft.next()
        out = {"ok": True, "accepted": True, "next": pending or "finish_draft"}
        if remark:
            out["user_also_said"] = remark
            out["about_the_remark"] = (
                f"'{setting}' is accepted as shown. If the remark asks to change it "
                "or an earlier setting, present that setting again; otherwise take "
                "it into account where it belongs. Either way, reply to it in "
                "'answer' on your next card.")
        if pending:
            out["value_format"] = draft.format_of(pending)
            out["facts"] = self._facts(draft, pending)
        if reopened:
            out["reopened"] = reopened
        return out

    def _notes(self, draft: Draft, setting: str, choice: Choice,
               alternatives: str) -> List[str]:
        """Warnings printed on the card about the agent's own words."""
        notes = []
        if self._question:
            notes.append(f"you said: {self._question!r}")
            notes.append("since then the agent looked up: "
                         + (", ".join(sorted(set(self._lookups))) or "NOTHING"))
        evidence = " ".join(
            self._evidence + draft.describe(setting, choice.value)
            + draft.facts(setting) + self._facts_given
            + [draft.atoms.get_chemical_formula(), choice.quote,
                                      json.dumps(_plain(choice.value)), self._question]
            + [json.dumps(_plain(c.value)) for c in draft.accepted.values()])
        strange = unsupported_numbers(
            f"{choice.answer} {choice.reason} {alternatives}", evidence)
        if strange:
            notes.append("numbers not found in anything the agent looked up: "
                         + ", ".join(strange))
        return notes

    def _facts(self, draft: Draft, setting: str) -> List[str]:
        """Facts for a setting. Manual passages in them count as read."""
        facts = draft.facts(setting)
        for fact in facts:
            m = re.match(r"(?:xtb|CP2K) manual \(((?:xtb|guide|input):[^)]+)\)",
                         fact)
            if m:
                self.read_refs.add(m.group(1))
        return facts

    def _check_evidence(self, setting: str, reason: str, source: str,
                        quote: str, backend: str = "cp2k") -> None:
        if not reason.strip():
            raise ChoiceError("give a reason")
        if setting in ("geometry", "engine"):
            return
        allowed = ("xtb:",) if backend == "xtb" else ("guide:", "input:")
        if source != "agent judgement" and not source.startswith(allowed):
            if backend == "xtb":
                raise ChoiceError("the CP2K docs do not describe the xtb program; "
                                  "cite its manual ('xtb:...') or 'agent judgement'")
            raise ChoiceError("source must be a docs ref ('guide:' or 'input:') "
                              "or 'agent judgement'")
        if setting == "method" and source == "agent judgement":
            return    # the facts already quote the manual on this
        if setting.startswith("kind:") and setting[5:] not in self._listed:
            raise ChoiceError(f"call list_element_options('{setting[5:]}') first")
        if source == "agent judgement":
            if not self._searched:
                raise ChoiceError(f"search the documentation about '{setting}' first")
            return
        if not source.startswith(("guide:", "input:", "xtb:")):
            raise ChoiceError("source must be a docs ref or 'agent judgement'")
        if source not in self.read_refs:
            raise ChoiceError(f"you have not read '{source}'")
        if len(quote.split()) < 4:
            raise ChoiceError("quote at least a few words from the page")
        if not self.docs.contains(source, quote):
            raise ChoiceError(f"that quote does not occur in '{source}'; copy it exactly")

    def finish_draft(self, draft_id: str) -> Dict:
        """Turn a fully accepted draft into a plan. CP2K checks the input.

        If this reports problems, present the affected setting again.
        """
        draft = self.drafts[draft_id]
        if draft.next():
            return {"ok": False, "error": f"'{draft.next()}' is not settled yet"}
        final = (self.structures[draft.final_structure_id]
                 if draft.final_structure_id else None)
        plan, problems = build_plan(
            structure_id=draft.structure_id, atoms=draft.cell_atoms(), docs=self.docs,
            read_refs=self.read_refs, final_atoms=final, **draft.plan_arguments())
        if plan is None:
            return {"ok": False, "problems": problems}
        self.plans[plan.id] = plan
        return {"ok": True, "plan_id": plan.id, "summary": plan.render(),
                "next": "call run_plan; the user confirms once more"}

    def propose_plan(self, title: str, task: str, structure_id: str,
                     rationale: List[Dict[str, str]], backend: str = "cp2k",
                     functional: str = "", kinds: Dict[str, Dict[str, str]] = {},
                     cutoff: float = 0, rel_cutoff: float = 0,
                     kpoints: List[int] = [], smearing_temperature: float = 0,
                     dispersion: str = "none", charge: int = 0,
                     multiplicity: int = 1, spin_polarized: bool = False,
                     fmax: float = 0.05, max_steps: int = 200, optimizer: str = "",
                     freeze_indices: List[int] = [], final_structure_id: str = "",
                     nimages: int = 5, scan: List[float] = [],
                     extra: Dict[str, str] = {},
                     electrostatics: Dict[str, Any] = {},
                     method: str = "") -> Dict:
        """Propose a calculation in one go (for scripts; the agent uses drafts).

        Nothing runs; the plan is validated and stored.

        You choose every setting. Look things up first (search_cp2k_docs,
        list_element_options), then give a reason and a source for each choice.
        If this returns problems, fix them and propose again.

        task: single_point, optimize_geometry, optimize_cell, neb,
            converge_cutoff or converge_kpoints (scan = values to try).
        rationale: list of {"choice", "reason", "source"}. Required choices for
            cp2k: functional, kinds, cutoff, spin; kpoints if periodic; smearing
            and extra if used. For xtb: method. source is a docs ref
            ('guide:...' or 'input:...') or 'agent judgement'.
        kinds: {"Cu": {"basis": ..., "potential": ..., "potential_file": ...}}
            with exact names from list_element_options.
        functional: PBE, revPBE, PBEsol, BLYP or BP; for any other, also give
            the contents of &XC in extra["xc"].
        smearing_temperature: Fermi-Dirac, in K. 0 means none.
        optimizer: BFGS or FIRE (default BFGS; FIRE for neb).
        spin_polarized: also true automatically when multiplicity > 1.
        electrostatics: {"model": ...}; see the electrostatics setting of a
            draft. Required for a charged slab ({"model": "electrode", ...}).
        extra: raw CP2K input for anything else, keyed by where it goes: "xc",
            "dft", "scf", "properties", or "kind:Cu" (e.g. a &DFT_PLUS_U block).
        """
        final = self.structures[final_structure_id] if final_structure_id else None
        plan, problems = build_plan(
            title=title, task=task, backend=backend, structure_id=structure_id,
            atoms=self.structures[structure_id], rationale=rationale,
            docs=self.docs, read_refs=self.read_refs, functional=functional, kinds=kinds,
            cutoff=float(cutoff), rel_cutoff=float(rel_cutoff),
            kpoints=list(kpoints) or None,
            smearing_temperature=float(smearing_temperature),
            dispersion=dispersion, charge=int(charge),
            multiplicity=int(multiplicity), spin_polarized=spin_polarized or None,
            fmax=float(fmax), max_steps=int(max_steps), optimizer=optimizer,
            freeze_indices=[int(i) for i in freeze_indices],
            final_atoms=final, nimages=int(nimages), scan=list(scan), extra=extra,
            electrostatics=dict(electrostatics), method=method)
        if plan is None:
            return {"ok": False, "problems": problems}
        self.plans[plan.id] = plan
        return {"ok": True, "plan_id": plan.id, "summary": plan.render(),
                "next": "explain these choices to the user and ask what to change; "
                        "call run_plan only once they want to go ahead"}

    def show_plan(self, plan_id: str, include_input: bool = False) -> Dict:
        """Show a plan again, optionally with the full CP2K input file."""
        plan = self.plans[plan_id]
        out = {"ok": True, "status": plan.status, "summary": plan.render()}
        if include_input:
            out["cp2k_input"] = plan.input_text
        return out

    def run_plan(self, plan_id: str) -> Dict:
        """Ask the user to approve a plan and, if they do, run it to completion.

        The user sees the whole plan and answers themselves. If they decline,
        ask what they want changed.
        """
        plan = self.plans[plan_id]
        if plan.status != "proposed":
            return {"ok": False, "error": f"{plan_id} is already {plan.status}"}
        review = plan.render() + "\n\n" + self._input_for_review(plan)
        decision = self._prompter.ask({
            "task": plan.task, "backend": plan.backend, "reason": plan.title,
            "cost_tier": _approval.BACKEND_COST_TIER.get(plan.backend, "unknown"),
            "n_atoms": len(plan.atoms), "kwargs": {},
            "text": review})
        if not decision.approved:
            return {"ok": False, "error": f"the user did not approve: {decision.reason}"}

        ws = _workspace.create(plan.title or plan.task)
        plan.workspace, plan.status = os.path.relpath(ws.path), "running"
        self._write_workspace(ws, plan)
        ws.write("confirmed.txt", review + "\n",
                 description="the plan and input exactly as the user confirmed them")
        try:
            out = self._execute(plan, ws)
        except BaseException as exc:
            plan.status = "failed"
            ws.write("error.txt", f"{type(exc).__name__}: {exc}\n")
            if not isinstance(exc, Exception):
                raise  # Ctrl-C
            return {"ok": False, "plan_id": plan.id, "workspace": plan.workspace,
                    "error": f"{type(exc).__name__}: {exc}"}
        plan.status = "done"
        out = _plain({"ok": True, "plan_id": plan.id, "workspace": plan.workspace, **out})
        self.results[plan.id] = {k: v for k, v in out.items() if k != "ok"}
        ws.write("result.json", json.dumps(out, indent=2))
        self._say(self._result_text(plan, out))
        out["shown_to_user"] = ("the numbers above and the final coordinates were "
                                "printed for the user; nothing was displayed in a "
                                "viewer")
        return out

    def _input_for_review(self, plan: Plan) -> str:
        """What will actually run, for the user to read before confirming."""
        if plan.backend in ("cp2k", "cp2k-tb") and plan.input_text:
            text = plan.input_text
            head = "CP2K input (for the starting geometry):"
            name = f"{plan.id}.inp"
        elif plan.backend == "xtb":
            from .calculator import xtb_command
            cmd = xtb_command("coord.xyz", method=plan.settings.get(
                "method", get_config().default_xtb_method),
                charge=plan.settings["charge"],
                multiplicity=plan.settings["multiplicity"])
            text = ("$ " + " ".join(cmd) + "\n\ncoord.xyz:\n"
                    + _xyz(plan.atoms))
            head = "xtb command and coordinates (xtb has no input file):"
            name = f"{plan.id}.xtb.txt"
        else:
            return "input: none (mock backend; nothing external runs)"
        out = [head, "-" * 70, text.rstrip(), "-" * 70]
        viewer = get_config().input_viewer
        if viewer:
            path = _workspace.default_root() / "to_review" / name
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                import subprocess
                subprocess.Popen([*viewer.split(), str(path)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 start_new_session=True)
                out.append(f"also opened in {viewer}: {path}")
            except OSError as exc:
                out.append(f"could not open {viewer}: {exc}")
        return "\n".join(out)

    def _result_text(self, plan: Plan, out: Dict) -> str:
        """The result as printed for the user, before the agent comments."""
        lines = [f"RESULT {plan.id}: {plan.title}"]
        for key in ("converged", "steps", "optimizer", "energy_initial_eV",
                    "energy_final_eV", "energy_eV", "energy_initial_corrected_eV",
                    "energy_final_corrected_eV", "energy_corrected_eV",
                    "fmax_eV_per_A", "barrier_eV", "reaction_energy_eV", "warnings"):
            if key in out and out[key] not in (None, []):
                lines.append(f"  {key}: {out[key]}")
        for key, label in (("result_structure", "final coordinates"),
                           ("ts_structure", "highest image")):
            sid = (out.get(key) or {}).get("structure_id")
            if sid in self.structures:
                lines.append(f"  {label} ({sid}, A):")
                lines += ["    " + ln for ln in _xyz(self.structures[sid]).splitlines()]
        if out.get("charge_correction"):
            c = out["charge_correction"]
            lines.append(f"  charge correction: {c['correction_eV']:+.4f} eV "
                         f"({c['method']}; epsilon {c['epsilon']:g}; {c['assumes']})")
        lines.append(f"  saved in: {out.get('workspace')}")
        return "\n".join(lines)

    @staticmethod
    def _write_workspace(ws, plan: Plan) -> None:
        _workspace.copy_structure(ws, plan.atoms, "structure.traj")
        _workspace.copy_structure(ws, plan.atoms)
        if plan.final_atoms is not None:
            _workspace.copy_structure(ws, plan.final_atoms, "neb_end.traj")
        if plan.input_text:
            ws.write("plan.inp", plan.input_text,
                     description="CP2K input for the starting geometry")
        from . import rerun
        ws.write("run.py", rerun.script(plan),
                 description="repeats this calculation: python run.py")
        _workspace.write_manifest(ws, _plain({
            "task": plan.task, "backend": plan.backend, "settings": plan.settings,
            "rationale": plan.rationale, "warnings": plan.warnings}))
        _workspace.write_readme(
            ws, title=plan.title or plan.task,
            summary="```\n" + plan.render() + "\n```",
            references=[r["source"] for r in plan.rationale])

    def _execute(self, plan: Plan, ws) -> Dict:
        from ase.io import write as ase_write

        from .rerun import run_kwargs
        kwargs = run_kwargs(plan)          # the same settings run.py uses
        if plan.backend != "mock":
            kwargs.update(workdir_root=str(ws.path), keep_scratch=True)
        if plan.task in ("optimize_geometry", "optimize_cell"):
            # every step, with its energy and forces, for later analysis
            kwargs["trajectory"] = str(ws.file("optimization.traj"))
        if plan.task == "neb":
            res = _calc.run_neb(plan.atoms, plan.final_atoms, **kwargs)
        else:
            res = getattr(_calc, plan.task)(plan.atoms, **kwargs)

        drop = {"forces", "positions", "cell", "symbols", "images", "ts_positions",
                "task", "backend"}
        out = {k: v for k, v in res.items() if k not in drop}
        corr = plan.settings.get("charge correction")
        if corr and corr.get("method") == "makov_payne":
            from .charge_corrections import makov_payne
            mp = makov_payne(plan.settings["charge"], plan.atoms.cell.array,
                             corr["epsilon"])
            for key in ("energy_eV", "energy_initial_eV", "energy_final_eV"):
                if out.get(key) is not None:
                    out[key.replace("_eV", "_corrected_eV")] = (
                        float(out[key]) + mp["correction_eV"])
            out["charge_correction"] = mp
        if "positions" in res:
            final = plan.atoms.copy()
            if "cell" in res:
                final.set_cell(res["cell"])
            final.set_positions(res["positions"])
            ase_write(str(ws.file("final.traj")), final)
            ase_write(str(ws.file("final.xyz")), final)
            out["result_structure"] = self._describe(
                self.add(final, f"result of {plan.id} ({plan.title})"))
        if "images" in res:
            images = []
            for img in res["images"]:
                a = plan.atoms.copy()
                a.set_positions(img["positions"])
                images.append(a)
            ase_write(str(ws.file("neb.traj")), images)
            out["ts_structure"] = self._describe(
                self.add(images[res["ts_index"]], f"highest image of {plan.id}"))
        return out
