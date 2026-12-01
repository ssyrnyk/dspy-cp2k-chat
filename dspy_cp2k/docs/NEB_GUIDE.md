# dspy_cp2k — NEB Guide

A practical recipe for setting up a nudged-elastic-band (NEB) transition-state
search with sane defaults, plus the failure modes you're most likely to hit.

---

## The mental model

An NEB needs **two endpoints** (reactant and product) that:

1. contain **the same atoms in the same order**,
2. are each near a **local minimum** (or at least chemically sensible),
3. interpolate to a path where **no atom passes through another**.

The harness gives you tools for each requirement. Most NEB failures come from
violating #2 or #3 — not from the NEB itself.

---

## The recommended recipe

You supply **one starting structure**; the two endpoints are then defined by a
human **by hand, in two explicit ASE-GUI rounds**. This is the supported flow:
there is no automatic fragment placement, because auto-built side-by-side
guesses are chemically misleading.

```python
from dspy_cp2k import configure, tools

configure(backend="xtb")     # cheap backend for endpoint preparation
# Unattended runs can auto-approve; for real work leave this off so you get
# prompted before spending CPU time on the expensive NEB.
# tools.set_approval_policy(prompter=AutoApprover(), auto_approve=True)

# --- 1. Get a starting structure (a molecule or crystal) ------------------
start = tools.build_molecule("C[I]")           # or fetch_structure(...)
assert start["ok"], start

# --- 2. Two interactive edit rounds + relax + path check -----------------
#   Round 1: ASE-GUI opens start.xyz  -> you edit it into the REACTANT.
#   Round 2: ASE-GUI opens end.xyz (= a copy of the reactant) -> you edit it
#            into the PRODUCT. Same atom order is guaranteed by construction.
#   Both are then relaxed to local minima, and the interpolated path is checked.
prep = tools.prepare_neb_endpoints(
    start,
    backend="xtb",
    relax=True,                # relax both (edited) endpoints to minima
)
assert prep["ok"], prep.get("error")
print("reaction folder:", prep["reaction_dir"])
print("start file:", prep["start_file"])
print("end file:  ", prep["end_file"])
print("path_check:", prep["path_check"])

# --- 3. Run the NEB ------------------------------------------------------
neb = tools.run_neb_transition_state(
    prep["reactant"], prep["product"],
    backend="cp2k",         # trust this for the real barrier
    nimages=5, fmax=0.05, climb=True,
)
if neb["ok"]:
    print(f"barrier = {neb['barrier_eV']:.3f} eV")
    print(f"ΔE_rxn  = {neb['reaction_energy_eV']:.3f} eV")
    print(f"TS image index = {neb['ts_index']}")
else:
    print("NEB failed:", neb["error"])
```

### What the two editing rounds look like

Each round prints an unambiguous banner in the terminal and opens ASE-GUI in the
reaction's own folder, e.g.:

```
================================================================
  ROUND 1 of 2: EDIT THE REACTANT
  role: START
  file: /scratch/me/dspy/neb_20240131_141530/start.xyz
================================================================
```

The two endpoints are saved as **`start.xyz`** and **`end.xyz`** inside a
**per-reaction folder** (`<workdir>/neb_<timestamp>/`), so each reaction's inputs
(and later the NEB files) live together and never collide.

> **Note on saving:** ASE-GUI's Ctrl-S opens a *Save As* dialog that does **not**
> default to the file's own directory. The flow launches the GUI *in the reaction
> folder* to help, and after you press Enter it **checks the file's modification
> time**. If `start.xyz` / `end.xyz` was not actually saved, it re-prompts and
> tells you to save it to the exact path shown — so a mis-saved edit is caught
> instead of silently discarded. Type `skip` to proceed with the unchanged guess.

You can also drive a single round yourself with `tools.review_structure(...)`
(see [TOOLS.md](./TOOLS.md#review_structure)).

Periodic systems (slabs, crystals) get `start.traj` / `end.traj` instead of
`.xyz`, so the cell and pbc are preserved.

---

## Choosing `nimages`

- **Start small** (3–5 moving images) to confirm the path makes sense, then
  increase to 7–9 for a smoother barrier.
- `nimages` counts *moving* images between the two fixed endpoints, so the total
  number of frames is `nimages + 2`.
- If `check_neb_path` reports bad images, adding images rarely fixes an atom
  that physically passes through another — fix the **endpoints** instead.

---

## Why "edit the endpoints" is not optional

The endpoints must be **chemically correct by hand** — there is no automatic
fragment placement anymore. A blind interpolation between two poorly placed
guesses can drive atoms to ~0 Å apart. When that happens:

- a tight-binding/DFT calculator may crash (e.g. SCF non-convergence), and
- even if it runs, the path is unphysical.

The fix is chemical, not numerical: in the two ASE-GUI rounds, place the
nucleophile at the correct backside/approach geometry and put the leaving group
somewhere sensible. That is exactly what the human editing rounds of
`prepare_neb_endpoints` are for.

`prepare_neb_endpoints` returns a `path_check` of the final endpoints, and you can
call `check_neb_path` at any time: it reports the closest contact in every image
and flags any image whose minimum distance is below `min_ok` (default 0.7 Å).

---

## Constraining the endpoints (keep the complex intact)

When you relax a *loose* reactant complex, an unconstrained minimization can let
a nucleophile simply fall into the electrophile and collapse to product. To
prevent that, hold chosen bonds at their starting length during relaxation.

The lower-level helpers support this:

- `dspy_cp2k.editor.optimize_endpoints(..., fix_bonds_per_frame=[...])` — a list
  (per frame) of `[[i, j], ...]` atom-index pairs to freeze at their initial
  distance.
- `dspy_cp2k.calculations.optimize_geometry(..., fix_bonds=[[i, j], ...])` — the
  same idea directly.

`freeze_indices=[...]` (exposed on `run_optimize_geometry` and
`run_neb_transition_state`) holds whole atoms fixed — useful for slab bottoms.

---

## Backend choice and the xTB caveat

| backend | verdict for NEB |
|---------|-----------------|
| `xtb`   | Fine for a quick first look on **well-behaved** systems. **Not trustworthy on non-equilibrium / strained / dissociating geometries** — which is exactly what NEB images are. It may fail SCF convergence or return poor forces. |
| `cp2k`  | Use this for the barrier you will actually report. |

> **In practice:** GFNn-xTB is parameterized around equilibrium geometries,
> frequencies, and non-covalent interactions. It handles *intact* molecular
> fragments reasonably well, but pushing it toward half-formed bonds and loose
> ions (the norm along an NEB path) exposes large semiempirical artifacts.
> Treat `xtb` NEB barriers as qualitative screening only.

A very common symptom: individual NEB images fail with

```
XTBError: xtb did not produce energy/forces (exit code 1)
... scf: Self consistent charge iterator did not converge
```

That is xTB struggling with a non-equilibrium image — **not** a harness bug.
The toolkit surfaces it cleanly as `{"ok": False, "error": "..."}`.

---

## Other common problems

**"reactant and product have different compositions / are not in the same order"**
The endpoints must contain the *same atoms in the same order* (it's an
isomerization/rearrangement in NEB's eyes). `prepare_neb_endpoints` builds the
product as a **copy of the reactant**, so editing it can only move atoms, never
reorder them — this mismatch can't happen in the standard flow. If you hand-wire
endpoints with `run_neb_transition_state` directly, validate them yourself; the
same check runs inside `run_neb_transition_state` and returns a clear error.

**Barrier looks absurdly large**
Usually the path passes through a high-energy collision. Re-run
`check_neb_path`; if it flags bad images, fix the endpoints.

**NEB "convergened" but the TS geometry is wrong**
Increase `nimages`, lower `fmax`, ensure `climb=True` (default), and verify the
endpoints are true minima before starting.

**Headless: no GUI for editing**
`prepare_neb_endpoints` / `review_structure` are **interactive by design** and
return `{"ok": False, "interactive_required": True}` when there is no display
(DISPLAY / WAYLAND_DISPLAY not set) — there is **no silent headless fallback**.
Run the endpoint setup on a machine with a display (or over X-forwarding). The
staged guess is left in the reaction folder so you can still locate it. (A future
remote-execution layer will stage files over SSH instead.)

---

## Inspecting the result

The NEB result includes the full relaxed path so you (or the agent) can inspect
or plot it:

```python
if neb["ok"]:
    tools.visualize_trajectory(neb["images"])      # all frames
    print(neb["energies_eV"])                       # per-image energies
    # TS geometry is at index ts_index:
    ts = neb["images"][neb["ts_index"]]
```
