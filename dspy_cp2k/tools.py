"""The agent-facing tool surface.

Every function here is a plain, typed callable returning a JSON-serializable
dict. They are the ONLY things an LLM agent should call; they never raise for
"expected" failure modes (missing API key, unknown material, etc.) -- instead
they return ``{"ok": False, "error": "..."}`` so the agent can react.

The docstrings are written to double as tool descriptions for DSPy's ReAct
loop, so keep them clear and example-driven.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from . import approval as _approval
from . import calculations as calc
from . import editor as _editor
from . import molecule_builder as _molbuild
from . import structure_sources as sources
from . import visualize as _visualize
from .config import get_config


# --------------------------------------------------------------------------- #
#  Result wrapper
# --------------------------------------------------------------------------- #
def _ok(task: Optional[str] = None, **fields) -> Dict:
    # Calculation-result dicts carry their own 'task' key, so let that win and
    # treat the explicit argument as a fallback label.
    out = {"ok": True, "task": fields.pop("task", task)}
    out.update(fields)
    return out


def _err(task: str, message: str, **fields) -> Dict:
    fields.pop("task", None)
    out = {"ok": False, "task": task, "error": message}
    out.update(fields)
    return out


# --------------------------------------------------------------------------- #
#  Human-in-the-loop state (module-level, overridable by the harness/session)
# --------------------------------------------------------------------------- #
# By default we do NOT require approval for the cheap 'mock'/'xtb' backends but
# DO gate the explicitly expensive tasks and the 'cp2k' backend.
_APPROVAL_STATE: Dict[str, Any] = {
    "policy": _approval.ApprovalPolicy(),
    "prompter": None,   # None -> InteractivePrompter (denies if no TTY)
    "visualize": True,  # show a structure before asking
}


def set_approval_policy(
    *,
    prompter=None,
    policy: Optional[_approval.ApprovalPolicy] = None,
    require_for_tasks: Optional[List[str]] = None,
    require_for_backends: Optional[List[str]] = None,
    always_require: Optional[bool] = None,
    auto_approve: Optional[bool] = None,
    visualize: Optional[bool] = None,
) -> Dict:
    """Configure the human-in-the-loop approval gate.

    Call this to control when the agent must ask a human before running a
    calculation.

    Parameters
    ----------
    prompter:
        An object with ``ask(request) -> ApprovalDecision`` (subclass of
        ``dspy_cp2k.approval.Prompter``). Pass ``AutoApprover()`` for
        non-interactive runs, or a ``CallbackPrompter`` to wire a GUI.
    policy:
        A full ``ApprovalPolicy`` (overrides the individual flags below).
    require_for_tasks / require_for_backends:
        Lists of task names / backends that always need approval.
    always_require / auto_approve:
        Convenience switches (maximum caution vs. no gating).
    visualize:
        Whether to display the proposed structure before asking.

    Returns
    -------
    dict describing the resulting configuration.
    """
    if policy is None:
        base = _APPROVAL_STATE["policy"]
        policy = _approval.ApprovalPolicy(
            require_for_tasks=(
                list(require_for_tasks)
                if require_for_tasks is not None
                else list(base.require_for_tasks)
            ),
            require_for_backends=(
                list(require_for_backends)
                if require_for_backends is not None
                else list(base.require_for_backends)
            ),
            min_cost_tier=base.min_cost_tier,
            always_require=(
                always_require if always_require is not None else base.always_require
            ),
            auto_approve=(
                auto_approve if auto_approve is not None else base.auto_approve
            ),
        )
    _APPROVAL_STATE["policy"] = policy
    if prompter is not None:
        _APPROVAL_STATE["prompter"] = prompter
    if visualize is not None:
        _APPROVAL_STATE["visualize"] = bool(visualize)
    return _ok(
        "set_approval_policy",
        always_require=policy.always_require,
        auto_approve=policy.auto_approve,
        require_for_tasks=list(policy.require_for_tasks),
        require_for_backends=list(policy.require_for_backends),
        prompter=getattr(_APPROVAL_STATE["prompter"], "name", "interactive"),
        visualize=_APPROVAL_STATE["visualize"],
    )


def get_approval_state() -> Dict:
    """Return the current human-in-the-loop approval configuration."""
    p = _APPROVAL_STATE["policy"]
    return _ok(
        "get_approval_state",
        always_require=p.always_require,
        auto_approve=p.auto_approve,
        require_for_tasks=list(p.require_for_tasks),
        require_for_backends=list(p.require_for_backends),
        prompter=getattr(_APPROVAL_STATE["prompter"], "name", "interactive"),
        visualize=_APPROVAL_STATE["visualize"],
    )


def _gate(task: str, backend: Optional[str], atoms, kwargs: Dict,
          reason: str) -> Optional[Dict]:
    """Return an error dict if the action is denied, else None.

    When approval is *not* required by policy, returns None (proceed).
    When a structure is available and visualization is enabled, shows it first.
    """
    policy = _APPROVAL_STATE["policy"]
    if not policy.requires_approval(task, backend, len(atoms) if atoms is not None else None):
        return None

    visualization = None
    if _APPROVAL_STATE["visualize"] and atoms is not None:
        try:
            visualization = _visualize.show_structure(
                atoms, title=f"proposed: {task}", backend=_visualize.best_backend()
            )
        except Exception:  # noqa: BLE001
            visualization = None

    cost_tier = _approval.BACKEND_COST_TIER.get(backend or "mock", "moderate")
    request = {
        "task": task,
        "backend": backend,
        "reason": reason,
        "cost_tier": cost_tier,
        "n_atoms": len(atoms) if atoms is not None else None,
        "kwargs": kwargs,
        "visualization": visualization,
        "text": (visualization or {}).get("text", ""),
    }
    decision = _approval.request_approval(
        request,
        prompter=_APPROVAL_STATE["prompter"],
        policy=policy,
    )
    if not decision.approved:
        return _err(
            task,
            f"denied by human-in-the-loop: {decision.reason}",
            approval=decision.to_dict(),
            visualization=visualization,
        )
    return None


# --------------------------------------------------------------------------- #
#  Discovery / configuration tools
# --------------------------------------------------------------------------- #
def describe_capabilities() -> Dict:
    """Describe what this toolkit can do, the active backend, and available
    structure sources/samples. Call this first if you are unsure how to proceed.
    """
    cfg = get_config()
    return _ok(
        "describe_capabilities",
        backends=["mock", "xtb", "cp2k"],
        active_backend=cfg.backend,
        cp2k_binary=cfg.cp2k_binary,
        xtb_binary=cfg.xtb_binary,
        structure_sources=["materials_project", "local_file", "sample"],
        builtin_samples=sources.list_builtin_samples(),
        supported_tasks=[
            "fetch_structure",
            "summarize_structure",
            "build_molecule",
            "build_surface",
            "make_supercell",
            "set_pbc",
            "review_structure",
            "prepare_neb_endpoints",
            "check_neb_path",
            "visualize_structure",
            "single_point",
            "optimize_geometry",
            "optimize_cell",
            "converge_kpoints",
            "converge_cutoff",
            "run_neb",
        ],
        visualization_backends=_visualize.available_backends(),
        human_in_the_loop=True,
        notes=(
            "Backend 'mock' produces synthetic numbers for control-flow testing; "
            "use 'xtb' (isolated molecules only) or 'cp2k' (anything, required "
            "for crystals and slabs) for real physics. Materials Project access "
            "requires mp-api and an API key. Expensive tasks (and the cp2k "
            "backend) require human approval by default; call "
            "set_approval_policy(...) to tune this."
        ),
    )


def set_backend(backend: str) -> Dict:
    """Set the global compute backend for subsequent calculations.

    backend must be one of 'mock', 'xtb', or 'cp2k'. 'xtb' handles isolated
    molecules only; crystals and slabs need 'cp2k'.
    """
    if backend not in ("mock", "xtb", "cp2k"):
        return _err("set_backend", f"unknown backend '{backend}'")
    cfg = get_config()
    cfg.backend = backend
    return _ok("set_backend", active_backend=backend)


# --------------------------------------------------------------------------- #
#  Structure acquisition
# --------------------------------------------------------------------------- #
def list_samples() -> Dict:
    """List built-in sample structures available offline (for quick tests)."""
    return _ok("list_samples", samples=sources.list_builtin_samples())


# --------------------------------------------------------------------------- #
#  On-the-fly molecule building (SMILES -> 3D, for reactions)
# --------------------------------------------------------------------------- #
def list_molecule_backends() -> Dict:
    """List which SMILES->3D builders are available (rdkit and/or openbabel)."""
    return _ok(
        "list_molecule_backends",
        available=_molbuild.available_backends(),
        notes=(
            "SMILES are converted to 3D with RDKit (preferred) or the obabel "
            "binary (`--gen3d`). Install one of them to build molecules."
        ),
    )


def build_molecule(smiles: str, charge: Optional[int] = None) -> Dict:
    """Build a 3D structure for a single molecule from a SMILES string.

    Examples: 'C[I]' (methyl iodide), '[OH-]' (hydroxide), 'CO' (methanol),
    '[I-]' (iodide), 'CC' (ethane). Charge is inferred from the SMILES if not
    given. Returns a structure dict usable by the calculation tools.
    """
    try:
        payload = _molbuild.build_from_smiles(smiles, charge=charge)
    except Exception as exc:  # noqa: BLE001
        return _err("build_molecule", f"{type(exc).__name__}: {exc}", smiles=smiles)
    payload["structure_id"] = sources.structure_hash(
        _atoms_from_payload(payload)
    ) if payload.get("symbols") else None
    return _ok("build_molecule", smiles=smiles, **payload)


def review_structure(structure: Dict, title: str = "structure",
                     role: Optional[str] = None, round_label: Optional[str] = None,
                     path: Optional[str] = None, stage_dir: Optional[str] = None) -> Dict:
    """Interactively review and EDIT one structure in ASE-GUI (one edit round).

    Opens ``structure`` in ASE-GUI; the human moves atoms, saves back to the
    same file, and signals completion. The edited geometry is read back and
    returned. Use this to let the user define a NEB reactant or product by hand.

    A clear banner (e.g. "ROUND 1 of 2: EDIT THE REACTANT") is printed and the
    editable file gets a human-readable name (``start.xyz`` / ``end.xyz`` for
    non-periodic systems) inside ``stage_dir``.

    This is **interactive by design**: it requires a display / ASE-GUI and will
    return ``{"ok": False, "error": ...}`` (no silent headless fallback) when
    none is available.

    Parameters
    ----------
    structure: a structure dict (from fetch_structure, build_molecule, or a
               previous review_structure output).
    title: human label shown to the user (e.g. "reactant", "product").
    role: short filename stem, e.g. "start" or "end".
    round_label: optional banner, e.g. "ROUND 1 of 2".
    path: explicit output path (overrides role-derived naming).
    stage_dir: per-reaction directory for the editable file.

    Returns
    -------
    dict with the edited 'structure' payload, plus 'edited' (did it change?),
    'reviewed', 'path', 'file' (basename), and a 'note'.
    """
    try:
        atoms = _atoms_from_payload(structure)
    except Exception as exc:  # noqa: BLE001
        return _err("review_structure", f"{type(exc).__name__}: {exc}")
    try:
        result = _editor.review_structure(
            atoms, path=path, title=title, role=role,
            round_label=round_label, stage_dir=stage_dir,
        )
    except _editor.InteractiveReviewError as exc:
        return _err("review_structure", str(exc), interactive_required=True)
    except Exception as exc:  # noqa: BLE001
        return _err("review_structure", f"{type(exc).__name__}: {exc}")
    return _ok(
        "review_structure",
        structure=_payload_from_atoms(result.frames[0]),
        edited=result.edited,
        reviewed=result.reviewed,
        path=result.path,
        file=os.path.basename(result.path) if result.path else None,
        note=result.note,
    )


def check_neb_path(reactant: Dict, product: Dict, nimages: int = 5,
                   min_ok: float = 0.7) -> Dict:
    """Check whether a linear interpolation between two frames is physically sane.

    Blind interpolation of hand-placed endpoints often produces unphysically
    short contacts that crash tight-binding/DFT calculators. Use this to decide
    whether the endpoints need more editing (or more images) before running an
    NEB.

    Returns per-image minimum interatomic distances and the indices of any
    'bad' images with contacts closer than ``min_ok`` Angstrom.
    """
    try:
        r = _atoms_from_payload(reactant)
        p = _atoms_from_payload(product)
        images = _editor.interpolate_path(r, p, nimages)
        report = _editor.check_path_contacts(images, min_ok=min_ok)
    except Exception as exc:  # noqa: BLE001
        return _err("check_neb_path", f"{type(exc).__name__}: {exc}")
    return _ok("check_neb_path", **report)


def _payload_from_atoms(atoms) -> Dict:
    return {
        "symbols": atoms.get_chemical_symbols(),
        "positions": atoms.get_positions().tolist(),
        "cell": atoms.cell.array.tolist() if any(atoms.get_pbc()) else None,
        "pbc": [bool(p) for p in atoms.get_pbc()],
        "formula": atoms.get_chemical_formula(),
        "natoms": len(atoms),
    }


def _validate_endpoint_pair(reactant, product) -> Optional[str]:
    """Return an error message if two endpoints are not NEB-compatible, else None.

    NEB requires identical atoms in the *same order*. We check the count and the
    per-index element sequence. (We do not silently reorder: the user authored
    these endpoints, so a mismatch means their guesses disagree and they should
    fix it.)
    """
    from collections import Counter

    rs = reactant.get_chemical_symbols()
    ps = product.get_chemical_symbols()
    if len(rs) != len(ps):
        return (f"reactant and product have different atom counts ({len(rs)} vs "
                f"{len(ps)}); they must contain the same atoms.")
    if Counter(rs) != Counter(ps):
        return (f"reactant and product have different compositions "
                f"({_formula(rs)} vs {_formula(ps)}); they must contain the "
                "same atoms.")
    if rs != ps:
        first = next(k for k, (a, b) in enumerate(zip(rs, ps)) if a != b)
        return (f"reactant and product atoms are not in the same order "
                f"(e.g. index {first}: {rs[first]} vs {ps[first]}). Atom order "
                "must match for NEB; build the product as a copy of the "
                "reactant and only move atoms, or reorder explicitly.")
    return None


def _formula(symbols) -> str:
    from collections import Counter

    c = Counter(symbols)
    return "".join(f"{el}{n}" for el, n in sorted(c.items()))


def prepare_neb_endpoints(start: Dict,
                          backend: Optional[str] = None,
                          relax: bool = True,
                          fmax: float = 0.05, max_steps: int = 200,
                          charge: int = 0, multiplicity: int = 1,
                          fix_bonds: Optional[List[List[int]]] = None,
                          fmax_relax: Optional[float] = None,
                          stage_dir: Optional[str] = None) -> Dict:
    """Interactive, two-round workflow to set up NEB endpoints from a start.

    The user supplies ONE start structure; the tool drives two explicit
    user-in-the-loop editing rounds so the human always sees both what they made
    as the start and as the endpoint:

    Round 1 (reactant): open ``start`` in ASE-GUI; the user edits it into the
        reactant and saves. The edited reactant is read back.

    Round 2 (product): a *copy of the edited reactant* is opened in ASE-GUI; the
        user edits it into the product and saves. Because it starts from a copy,
        the product has the same atoms in the same order as the reactant for
        free -- the user only moves atoms, never reorders them.

    Then (optionally) both endpoints are relaxed to local minima and the
    resulting endpoints are handed back for the user/agent to confirm. The
    proposed path (endpoint-to-endpoint interpolation) is also checked for
    unphysical contacts.

    This tool is **interactive by design** and returns an error (never a silent
    headless fallback) when no display / ASE-GUI is available.

    Parameters
    ----------
    start:
        The starting structure dict (from fetch_structure, build_molecule,
        review_structure, ...). This is the raw starting guess for the reactant.
    backend:
        Backend used for the optional endpoint relaxations.
    relax:
        Relax both (edited) endpoints to local minima before returning.
    fmax, max_steps:
        Relaxation convergence knobs.
    charge, multiplicity:
        Electronic settings for the relaxations.
    fix_bonds:
        Explicit list of ``[i, j]`` atom-index pairs held at their *starting*
        distance during relaxation (ASE FixBondLength). Default: none. Use this
        to stop two endpoints that share atoms from collapsing into the same
        minimum: constrain the bond that *should* break/form in each endpoint.
        Note this applies to BOTH endpoints, so pick pairs that make sense in a
        shared frame, or relax without constraints and rely on distinct guesses.
    fmax_relax:
        Deprecated alias for ``fmax`` (backwards compatibility).
    stage_dir:
        Directory for the editable files (for a future remote workflow).

    Returns
    -------
    dict with the ready-to-use 'reactant' and 'product' payloads, plus
    'relaxed', 'endpoint_energies_eV', 'path_check', and 'rounds' metadata
    describing what happened in each interactive round.
    """
    if fmax_relax is not None:
        fmax = fmax_relax
    try:
        r = _atoms_from_payload(start)
    except Exception as exc:  # noqa: BLE001
        return _err("prepare_neb_endpoints", f"{type(exc).__name__}: {exc}")

    # Find out now, not after the user has edited two structures, whether the
    # backend can handle this system.
    if relax:
        try:
            calc._safe_cleanup(calc.make_calculator(
                r, backend=backend, charge=charge, multiplicity=multiplicity))
        except Exception as exc:  # noqa: BLE001
            return _err("prepare_neb_endpoints", f"{type(exc).__name__}: {exc}")

    # A dedicated per-reaction folder so start.xyz / end.xyz (and later the NEB
    # files) live together and are easy for the user to find and name.
    reaction_dir = stage_dir or _editor.new_reaction_dir()
    os.makedirs(reaction_dir, exist_ok=True)

    # ---- Round 1: edit the reactant --------------------------------------
    try:
        round1 = _editor.review_structure(
            r, title="reactant", role="start", round_label="ROUND 1 of 2",
            stage_dir=reaction_dir,
        )
    except _editor.InteractiveReviewError as exc:
        return _err("prepare_neb_endpoints", str(exc), interactive_required=True)
    except Exception as exc:  # noqa: BLE001
        return _err("prepare_neb_endpoints", f"{type(exc).__name__}: {exc}")
    reactant = round1.frames[0]

    # ---- Round 2: initialise the product as a COPY of the edited reactant,
    # then let the user edit it. Same atom order is guaranteed by construction.
    try:
        round2 = _editor.review_structure(
            reactant.copy(), title="product", role="end",
            round_label="ROUND 2 of 2",
            stage_dir=reaction_dir,
        )
    except _editor.InteractiveReviewError as exc:
        return _err("prepare_neb_endpoints", str(exc), interactive_required=True)
    except Exception as exc:  # noqa: BLE001
        return _err("prepare_neb_endpoints", f"{type(exc).__name__}: {exc}")
    product = round2.frames[0]

    # ---- Validate the pair is NEB-compatible -----------------------------
    problem = _validate_endpoint_pair(reactant, product)
    if problem:
        return _err("prepare_neb_endpoints", problem)

    # ---- Optional: relax both endpoints ----------------------------------
    endpoint_energies = None
    relaxed = False
    if relax:
        try:
            rp, pp = _editor.optimize_endpoints(
                [reactant, product], backend=backend, fmax=fmax,
                max_steps=max_steps, charge=charge, multiplicity=multiplicity,
                fix_bonds_per_frame=[fix_bonds, fix_bonds] if fix_bonds else None,
            )
        except Exception as exc:  # noqa: BLE001
            return _err("prepare_neb_endpoints", f"{type(exc).__name__}: {exc}",
                        start_file=round1.path, end_file=round2.path)
        try:
            e_r = calc.single_point(rp, backend=backend, charge=charge,
                                    multiplicity=multiplicity)["energy_eV"]
            e_p = calc.single_point(pp, backend=backend, charge=charge,
                                    multiplicity=multiplicity)["energy_eV"]
            endpoint_energies = [e_r, e_p]
        except Exception:  # noqa: BLE001
            endpoint_energies = None
        reactant, product = rp, pp
        relaxed = True

    # ---- Path sanity check on the final endpoints ------------------------
    path_check = None
    try:
        path_check = _editor.check_path_contacts(
            _editor.interpolate_path(reactant, product, 5),
        )
    except Exception:  # noqa: BLE001
        path_check = None

    rounds = [
        {"round": 1, "role": "reactant", "file": round1.path,
         "edited": round1.edited, "note": round1.note},
        {"round": 2, "role": "product", "file": round2.path,
         "edited": round2.edited, "note": round2.note},
    ]

    return _ok(
        "prepare_neb_endpoints",
        reactant=_payload_from_atoms(reactant),
        product=_payload_from_atoms(product),
        relaxed=relaxed,
        endpoint_energies_eV=endpoint_energies,
        path_check=path_check,
        reaction_dir=reaction_dir,
        start_file=round1.path,
        end_file=round2.path,
        rounds=rounds,
    )


def summarize_structure(structure: Dict) -> Dict:
    """Given a structure dict (as returned by fetch_structure), compute basic
    geometry statistics: formula, natoms, cell, volume, density if periodic.
    """
    try:
        atoms = _atoms_from_payload(structure)
    except Exception as exc:  # noqa: BLE001
        return _err("summarize_structure", f"{type(exc).__name__}: {exc}")
    info = {
        "formula": atoms.get_chemical_formula(),
        "natoms": len(atoms),
        "symbols": atoms.get_chemical_symbols(),
        "cell": atoms.cell.array.tolist(),
        "pbc": [bool(p) for p in atoms.get_pbc()],
    }
    try:
        if any(atoms.get_pbc()):
            vol = float(atoms.get_volume())
            info["volume_A3"] = vol
            info["density_g_cm3"] = (
                float(atoms.get_masses().sum()) / 6.02214076e23 / (vol * 1e-24)
            )
    except Exception:  # noqa: BLE001
        pass
    return _ok("summarize_structure", structure=info)


def fetch_structure(query: str, source: str = "materials_project", index: int = 0) -> Dict:
    """Fetch a crystal/molecular structure.

    Parameters
    ----------
    query:
        For source='materials_project': an MP id like 'mp-149' or a formula
        like 'GaN' or 'TiO2'. For source='local_file': a filesystem path. For
        source='sample': one of the built-in sample names (see list_samples).
    source:
        'materials_project' (default), 'local_file', or 'sample'.
    index:
        When a formula matches several MP entries, which to pick (0 = most
        stable by energy above hull).

    Returns
    -------
    dict with 'ok', provenance ('source','ref','formula','natoms'), 'cell',
    'symbols', 'positions', and any extra metadata. On failure returns
    {'ok': False, 'error': ...}.
    """
    try:
        rec = sources.fetch_structure(query, source=source, index=index)
    except sources.StructureSourceError as exc:
        return _err("fetch_structure", str(exc), query=query, source=source)
    payload = rec.to_dict(include_atoms=True)
    payload["structure_id"] = sources.structure_hash(rec.atoms)
    return _ok("fetch_structure", **payload)


# --------------------------------------------------------------------------- #
#  Geometry manipulation: surfaces / supercells / pbc / vacuum
# --------------------------------------------------------------------------- #
def build_surface(query: str, source: str = "materials_project",
                  miller_indices: Optional[List[int]] = None,
                  layers: int = 4, vacuum: float = 10.0,
                  supercell: Optional[List[int]] = None,
                  sublayers: int = 1, index: int = 0) -> Dict:
    """Cut a low-index (or general) slab surface from a bulk structure.

    Fetches a bulk structure, then builds a slab with ``ase.build.surface`` using
    the given Miller indices. The result is periodic in the two in-plane
    directions and **non-periodic (vacuum) along the slab normal** -- i.e. a
    ready-to-relax slab.

    Parameters
    ----------
    query / source / index:
        Bulk structure spec, same as ``fetch_structure`` (e.g. ``"GaN"`` with
        source ``"materials_project"``, or a sample name, or a local file).
    miller_indices:
        The (h k l) plane to cleave, e.g. ``[1, 0, 0]`` for the m-plane of
        wurtzite GaN (in ASE's bulk basis). Defaults to the first low-index
        plane the structure supports.
    layers:
        Minimum number of atomic layers in the slab.
    vacuum:
        Vacuum thickness (Angstrom) added along the non-periodic direction.
    supercell:
        Optional in-plane repetition ``[nx, ny, nz]`` applied *after* cleaving
        (see ``make_supercell``); ``nz`` should normally stay 1 for a slab.
    sublayers:
        Passed to ASE ``surface(...)``.

    Returns
    -------
    dict with the slab payload (``symbols``/``positions``/``cell``/``pbc``),
    plus ``formula``, ``natoms``, ``miller_indices``, ``vacuum_A``, and
    ``termination`` notes. The slab has ``pbc = [True, True, False]`` (the slab
    normal is the third cell vector for these cleaves).
    """
    from ase.build import bulk as _bulk, surface as _surface

    try:
        rec = sources.fetch_structure(query, source=source, index=index)
    except sources.StructureSourceError as exc:
        return _err("build_surface", str(exc), query=query, source=source)

    bulk_atoms = rec.atoms

    # Default Miller indices: try the primary low-index planes in order until
    # one succeeds (ASE surface() rejects some ill-defined, e.g. all-zero).
    candidate_millers = [miller_indices] if miller_indices else [
        [1, 0, 0], [1, 1, 0], [0, 0, 1], [1, 1, 1], [0, 1, 0],
    ]
    slab = None
    used = None
    last_err = None
    for miller in candidate_millers:
        try:
            slab = _surface(bulk_atoms, indices=tuple(int(i) for i in miller),
                            layers=int(layers), vacuum=float(vacuum),
                            periodic=False)
            used = list(miller)
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    if slab is None:
        return _err(
            "build_surface",
            f"could not build a surface: {type(last_err).__name__}: {last_err}",
        )

    # ase.build.surface returns pbc=True,False,True (slab normal is y). We want
    # the convention "in-plane periodic, normal non-periodic" independent of
    # axis: keep whatever ASE produced so the cell is consistent, but report it.
    slab_pbc = list(slab.get_pbc())

    if supercell:
        slab = slab.repeat(tuple(int(n) for n in supercell))

    payload = _payload_from_atoms(slab)
    payload.update({
        "task": "build_surface",
        "ok": True,
        "miller_indices": used,
        "vacuum_A": float(vacuum),
        "source_ref": rec.ref,
        "bulk_formula": rec.formula,
        "note": (
            f"slab periodic in axes {[i for i, p in enumerate(slab_pbc) if p]} "
            f"and non-periodic (vacuum {vacuum} A) elsewhere; relax with "
            "run_optimize_geometry (fixed cell). For x,y periodic / z isolated, "
            "call set_pbc to orient pbc=[True, True, False]."
        ),
    })
    return _ok(**payload)


def make_supercell(structure: Dict, scaling: List[int]) -> Dict:
    """Build a supercell by scaling the cell by an integer vector.

    This is the trivial-but-sometimes-wrong-safe operation: the cell is scaled by
    ``[nx, ny, nz]`` exactly as if you multiplied the three lattice vectors, and
    the atoms are replicated to match. ``make_supercell(struct, [2, 2, 1])`` gives
    a 2x2x1 supercell.

    Parameters
    ----------
    structure: a structure payload dict.
    scaling: three positive integers ``[nx, ny, nz]``.

    Returns
    -------
    dict with the supercell payload, plus ``scaling``, ``natoms`` (now N*nx*ny*nz),
    and ``cell_note`` showing the old -> new cell lengths.
    """
    try:
        atoms = _atoms_from_payload(structure)
    except Exception as exc:  # noqa: BLE001
        return _err("make_supercell", f"{type(exc).__name__}: {exc}")
    try:
        rep = tuple(int(n) for n in scaling)
        if len(rep) != 3 or any(n < 1 for n in rep):
            raise ValueError("scaling must be three positive integers")
    except Exception as exc:  # noqa: BLE001
        return _err("make_supercell", f"bad scaling {scaling!r}: {exc}")

    import numpy as np

    old_lengths = np.linalg.norm(atoms.cell.array, axis=1)
    super_atoms = atoms.repeat(rep)
    new_lengths = np.linalg.norm(super_atoms.cell.array, axis=1)
    payload = _payload_from_atoms(super_atoms)
    return _ok(
        "make_supercell",
        scaling=list(rep),
        cell_lengths_before_A=[round(float(x), 4) for x in old_lengths],
        cell_lengths_after_A=[round(float(x), 4) for x in new_lengths],
        **payload,
    )


def set_pbc(structure: Dict, pbc: List[bool], vacuum: Optional[float] = None) -> Dict:
    """Set per-axis periodicity, optionally adding vacuum on the non-periodic axes.

    Use this to turn a bulk/slab into, e.g., an x,y-periodic / z-isolated slab.

    Parameters
    ----------
    structure: a structure payload dict.
    pbc: three booleans, e.g. ``[True, True, False]``.
    vacuum:
        If given, ensure at least this much vacuum (Angstrom) along every
        non-periodic axis by expanding that cell vector and re-centering atoms.
        For a slab this keeps it from interacting with its image; pass e.g. 10.

    Returns
    -------
    dict with the updated payload plus ``pbc``, ``vacuum_A``, and the resulting
    ``cell_lengths_A``.
    """
    from ase import Atoms

    if not isinstance(structure, dict) or "symbols" not in structure:
        return _err("set_pbc", "expected a structure dict with 'symbols'")
    pbc = list(pbc)
    if len(pbc) != 3:
        return _err("set_pbc", "pbc must be three booleans")
    try:
        atoms = _atoms_from_payload(structure).copy()
    except Exception as exc:  # noqa: BLE001
        return _err("set_pbc", f"{type(exc).__name__}: {exc}")

    if vacuum is not None:
        import numpy as np

        cell = atoms.cell.array.copy()
        for i, on in enumerate(pbc):
            if not on:
                extent = float(np.ptp(atoms.positions[:, i])) if len(atoms) else 0.0
                needed = max(float(vacuum), 0.0) + extent
                if cell[i, i] > 0 and cell[i, i] < needed:
                    cell[i, i] = needed
        atoms.set_cell(cell)
        # Re-center along non-periodic axes so the slab sits in the vacuum.
        for i, on in enumerate(pbc):
            if not on and len(atoms):
                lo = atoms.positions[:, i].min()
                hi = atoms.positions[:, i].max()
                shift = (cell[i, i] - (hi - lo)) / 2.0 - lo
                atoms.positions[:, i] += shift
    atoms.set_pbc(tuple(pbc))

    payload = _payload_from_atoms(atoms)
    import numpy as onp

    lengths = onp.linalg.norm(atoms.cell.array, axis=1)
    payload.update({
        "task": "set_pbc",
        "ok": True,
        "pbc": pbc,
        "vacuum_A": vacuum,
        "cell_lengths_A": [round(float(x), 4) for x in lengths],
        "note": (
            "pbc set; for a neutral slab the CP2K backend uses a 3D-periodic "
            "cell with the surface-dipole correction along the vacuum axis."
        ),
    })
    return _ok(**payload)


# --------------------------------------------------------------------------- #
#  Visualization (human-in-the-loop)
# --------------------------------------------------------------------------- #
def list_visualization_backends() -> Dict:
    """List which structure-visualization backends are usable right now.

    Useful before calling visualize_structure to pick a working backend on a
    headless cluster (where only 'file' and 'text' are available).
    """
    return _ok(
        "list_visualization_backends",
        available=_visualize.available_backends(),
        recommended=_visualize.best_backend(),
        all_backends=_visualize._BACKENDS,
    )


def visualize_structure(structure: Dict, backend: Optional[str] = None,
                        outdir: Optional[str] = None) -> Dict:
    """Display a structure for human review (ASE GUI, nglview, matplotlib, ...).

    Use this to show a *proposed* structure or intermediate before committing to
    an expensive calculation. On a headless machine it degrades gracefully to
    writing an .xyz/.png file and returning an ASCII rendering.

    Parameters
    ----------
    structure: a dict from fetch_structure (or run_neb's ts_positions/etc.).
    backend: 'ase_gui', 'nglview', 'py3dmol', 'matplotlib', 'file', or 'text'.
             Defaults to the best available.

    Returns
    -------
    dict with 'backend', 'shown', 'files', 'text'.
    """
    try:
        atoms = _atoms_from_payload(structure)
    except Exception as exc:  # noqa: BLE001
        return _err("visualize_structure", f"{type(exc).__name__}: {exc}")
    try:
        res = _visualize.show_structure(atoms, backend=backend,
                                        title="structure", outdir=outdir)
    except Exception as exc:  # noqa: BLE001
        return _err("visualize_structure", f"{type(exc).__name__}: {exc}")
    return _ok("visualize_structure", **res)


def visualize_trajectory(structures: List[Dict], backend: Optional[str] = None,
                         outdir: Optional[str] = None) -> Dict:
    """Display a list of structures (e.g. NEB images) for human review.

    'structures' is a list of dicts (each with 'symbols'/'positions').
    """
    atoms_list = []
    try:
        for s in structures:
            atoms_list.append(_atoms_from_payload(s))
    except Exception as exc:  # noqa: BLE001
        return _err("visualize_trajectory", f"{type(exc).__name__}: {exc}")
    try:
        res = _visualize.show_trajectory(atoms_list, backend=backend, outdir=outdir)
    except Exception as exc:  # noqa: BLE001
        return _err("visualize_trajectory", f"{type(exc).__name__}: {exc}")
    return _ok("visualize_trajectory", **res)


# --------------------------------------------------------------------------- #
#  Calculations (take a structure payload from fetch_structure)
# --------------------------------------------------------------------------- #
def run_single_point(structure: Dict, backend: Optional[str] = None,
                     charge: int = 0, multiplicity: int = 1) -> Dict:
    """Compute a single-point energy and forces for a structure.

    'structure' must be a dict from fetch_structure. May require human approval
    depending on the active approval policy/backend.
    """
    try:
        atoms = _atoms_from_payload(structure)
    except Exception as exc:  # noqa: BLE001
        return _err("single_point", f"{type(exc).__name__}: {exc}")
    denied = _gate("single_point", backend or get_config().backend, atoms,
                   {"charge": charge, "multiplicity": multiplicity},
                   "single-point energy evaluation")
    if denied is not None:
        return denied
    try:
        res = calc.single_point(atoms, backend=backend, charge=charge,
                                multiplicity=multiplicity)
    except Exception as exc:  # noqa: BLE001
        return _err("single_point", f"{type(exc).__name__}: {exc}")
    return _ok(**res)


def run_optimize_geometry(structure: Dict, backend: Optional[str] = None,
                          fmax: float = 0.05, max_steps: int = 200,
                          freeze_indices: Optional[List[int]] = None,
                          charge: int = 0, multiplicity: int = 1) -> Dict:
    """Relax atomic positions at fixed cell.

    freeze_indices: list of atom indices to hold fixed (e.g. bottom slab layers).
    May require human approval depending on the active approval policy/backend.
    """
    try:
        atoms = _atoms_from_payload(structure)
    except Exception as exc:  # noqa: BLE001
        return _err("optimize_geometry", f"{type(exc).__name__}: {exc}")
    denied = _gate("optimize_geometry", backend or get_config().backend, atoms,
                   {"fmax": fmax, "max_steps": max_steps,
                    "freeze_indices": freeze_indices},
                   "geometry relaxation")
    if denied is not None:
        return denied
    try:
        res = calc.optimize_geometry(
            atoms, backend=backend, fmax=fmax, max_steps=max_steps,
            freeze_indices=freeze_indices, charge=charge, multiplicity=multiplicity,
        )
    except Exception as exc:  # noqa: BLE001
        return _err("optimize_geometry", f"{type(exc).__name__}: {exc}")
    return _ok(**res)


def run_optimize_cell(structure: Dict, backend: Optional[str] = None,
                      fmax: float = 0.05, max_steps: int = 100,
                      charge: int = 0, multiplicity: int = 1) -> Dict:
    """Relax the simulation cell and atomic positions simultaneously.

    Requires a backend that provides stress (cp2k). The mock backend returns
    zero stress so the cell will not move. Always gated by approval by default
    (variable-cell relaxation is expensive).
    """
    try:
        atoms = _atoms_from_payload(structure)
    except Exception as exc:  # noqa: BLE001
        return _err("optimize_cell", f"{type(exc).__name__}: {exc}")
    denied = _gate("optimize_cell", backend or get_config().backend, atoms,
                   {"fmax": fmax, "max_steps": max_steps},
                   "variable-cell relaxation")
    if denied is not None:
        return denied
    try:
        res = calc.optimize_cell(atoms, backend=backend, fmax=fmax,
                                 max_steps=max_steps, charge=charge,
                                 multiplicity=multiplicity)
    except Exception as exc:  # noqa: BLE001
        return _err("optimize_cell", f"{type(exc).__name__}: {exc}")
    return _ok(**res)


def run_converge_kpoints(structure: Dict, backend: Optional[str] = None,
                         grids: Optional[List[int]] = None,
                         energy_tol_eV: float = 0.01) -> Dict:
    """Scan Monkhorst-Pack k-point grids and recommend a converged density.

    grids: e.g. [1, 2, 3, 4, 6] meaning n x n x n sampling. Runs a scan of
    calculations, so it is gated by approval by default.
    """
    try:
        atoms = _atoms_from_payload(structure)
    except Exception as exc:  # noqa: BLE001
        return _err("converge_kpoints", f"{type(exc).__name__}: {exc}")
    denied = _gate("converge_kpoints", backend or get_config().backend, atoms,
                   {"grids": grids, "energy_tol_eV": energy_tol_eV},
                   "k-point convergence scan")
    if denied is not None:
        return denied
    try:
        res = calc.converge_kpoints(atoms, backend=backend, grids=grids,
                                    energy_tol_eV=energy_tol_eV)
    except Exception as exc:  # noqa: BLE001
        return _err("converge_kpoints", f"{type(exc).__name__}: {exc}")
    return _ok(**res)


def run_converge_cutoff(structure: Dict, backend: Optional[str] = None,
                        cutoffs: Optional[List[float]] = None,
                        energy_tol_eV: float = 0.01) -> Dict:
    """Scan plane-wave cutoffs (Ry) and recommend a converged value.

    Runs a scan of calculations, so it is gated by approval by default.
    """
    try:
        atoms = _atoms_from_payload(structure)
    except Exception as exc:  # noqa: BLE001
        return _err("converge_cutoff", f"{type(exc).__name__}: {exc}")
    denied = _gate("converge_cutoff", backend or get_config().backend, atoms,
                   {"cutoffs": cutoffs, "energy_tol_eV": energy_tol_eV},
                   "cutoff convergence scan")
    if denied is not None:
        return denied
    try:
        res = calc.converge_cutoff(atoms, backend=backend, cutoffs=cutoffs,
                                   energy_tol_eV=energy_tol_eV)
    except Exception as exc:  # noqa: BLE001
        return _err("converge_cutoff", f"{type(exc).__name__}: {exc}")
    return _ok(**res)


def run_neb_transition_state(initial: Dict, final: Dict,
                             backend: Optional[str] = None, nimages: int = 3,
                             fmax: float = 0.05, climb: bool = True,
                             freeze_indices: Optional[List[int]] = None,
                             charge: int = 0, multiplicity: int = 1) -> Dict:
    """Run a nudged-elastic-band search between two structures to estimate a
    reaction barrier and locate a transition-state geometry.

    'initial' and 'final' are structure dicts from fetch_structure and MUST
    contain the same atoms in the same order. This is the most expensive task
    and is always gated by approval by default.
    """
    try:
        init = _atoms_from_payload(initial)
        fin = _atoms_from_payload(final)
    except Exception as exc:  # noqa: BLE001
        return _err("run_neb", f"{type(exc).__name__}: {exc}")
    problem = _validate_endpoint_pair(init, fin)
    if problem:
        return _err("run_neb", problem)
    denied = _gate("run_neb", backend or get_config().backend, init,
                   {"nimages": nimages, "fmax": fmax, "climb": climb},
                   "nudged-elastic-band transition-state search")
    if denied is not None:
        return denied
    try:
        res = calc.run_neb(
            init, fin, backend=backend, nimages=nimages, fmax=fmax, climb=climb,
            freeze_indices=freeze_indices, charge=charge,
            multiplicity=multiplicity,
        )
    except Exception as exc:  # noqa: BLE001
        return _err("run_neb", f"{type(exc).__name__}: {exc}")
    return _ok(**res)


# --------------------------------------------------------------------------- #
#  Payload <-> Atoms conversion
# --------------------------------------------------------------------------- #
def _atoms_from_payload(payload: Dict):
    """Rebuild an ASE Atoms from a structure payload dict."""
    from ase import Atoms

    if not isinstance(payload, dict) or "symbols" not in payload:
        raise ValueError("Expected a structure dict with a 'symbols' key")
    symbols = payload["symbols"]
    positions = payload.get("positions")
    cell = payload.get("cell")
    pbc = payload.get("pbc", [False, False, False])
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=pbc)
    return atoms


# --------------------------------------------------------------------------- #
#  Registry
# --------------------------------------------------------------------------- #
TOOL_FUNCTIONS = [
    describe_capabilities,
    set_backend,
    list_samples,
    fetch_structure,
    summarize_structure,
    # molecule building (SMILES -> 3D)
    list_molecule_backends,
    build_molecule,
    # geometry manipulation (surfaces, supercells, periodicity)
    build_surface,
    make_supercell,
    set_pbc,
    # visualization (human-in-the-loop)
    list_visualization_backends,
    visualize_structure,
    visualize_trajectory,
    # editing / review (human-in-the-loop)
    review_structure,
    check_neb_path,
    prepare_neb_endpoints,
    # approval (human-in-the-loop)
    set_approval_policy,
    get_approval_state,
    # calculations
    run_single_point,
    run_optimize_geometry,
    run_optimize_cell,
    run_converge_kpoints,
    run_converge_cutoff,
    run_neb_transition_state,
]


def get_tools():
    """Return the list of tool callables (for wiring into a DSPy agent)."""
    return list(TOOL_FUNCTIONS)


def get_tool_specs() -> List[Dict]:
    """Return lightweight specs (name, docstring) for prompt construction."""
    return [
        {"name": fn.__name__, "description": (fn.__doc__ or "").strip()}
        for fn in TOOL_FUNCTIONS
    ]


def get_tools_json() -> str:
    """JSON description of the tool surface (handy for debugging prompts)."""
    return json.dumps(get_tool_specs(), indent=2)
