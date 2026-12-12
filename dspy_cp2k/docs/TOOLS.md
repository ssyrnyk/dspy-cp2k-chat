# dspy_cp2k — Tool Reference

Every tool is a plain function on `dspy_cp2k.tools`. They are the **only** thing
an LLM agent should call. Conventions:

- Each returns a JSON-serializable `dict`.
- Success: `{"ok": True, "task": "<name>", ...fields}`.
- Expected failure: `{"ok": False, "task": "<name>", "error": "<message>"}` —
  **never raises** for "expected" problems (missing API key, unknown material,
  calculator failure, denied approval).

Get the whole list programmatically:

```python
from dspy_cp2k import tools
for spec in tools.get_tool_specs():
    print(spec["name"], "—", spec["description"].splitlines()[0])
```

---

## Discovery & configuration

### `describe_capabilities() → dict`
Tells you the active backend, available backends, structure sources, built-in
samples, supported tasks and visualization backends. **Call this first.**

```python
tools.describe_capabilities()
# {"ok": True, "active_backend": "mock", "backends": ["mock","xtb","cp2k"], ...}
```

### `set_backend(backend) → dict`
Set the global backend (`"mock"`, `"xtb"`, `"cp2k"`). Unknown names return
`{"ok": False}`.

### `list_samples() → dict`
Names of built-in offline sample structures: `Si, GaN, Cu, TiO2, Pt`.

---

## Structure acquisition

### `fetch_structure(query, source="materials_project", index=0) → dict`
Fetch a structure. See [CONFIGURATION.md](./CONFIGURATION.md#structure-sources)
for `source`/`query` semantics.

Returns: `source`, `ref`, `formula`, `natoms`, `symbols`, `cell`, `pbc`,
`positions`, `structure_id` (stable hash), plus MP metadata when available.

```python
rec = tools.fetch_structure("Si", source="sample")
rec = tools.fetch_structure("mp-149")
rec = tools.fetch_structure("/path/to/mol.xyz", source="local_file")
```

> The returned dict is the **structure payload** all calculation tools accept.

### `summarize_structure(structure) → dict`
Basic statistics: `formula`, `natoms`, `symbols`, `cell`, `pbc`, and (if
periodic) `volume_A3`, `density_g_cm3`.

---

## Molecule building (SMILES → 3D)

### `list_molecule_backends() → dict`
Which builders are installed: `rdkit` and/or `openbabel`.

### `build_molecule(smiles, charge=None) → dict`
Build one molecule. Charge is parsed from the SMILES if not given.

```python
tools.build_molecule("C[I]")      # methyl iodide
tools.build_molecule("[OH-]")     # hydroxide
```

> **Reactions are not auto-assembled.** There is deliberately **no**
> `build_reaction_guess` tool: combining fragments automatically produces naive
> side-by-side geometries that make misleading NEB inputs. Instead, supply one
> `build_molecule(...)` (or `fetch_structure(...)`) result as the start and let a
> human define the reactant/product in ASE-GUI via `prepare_neb_endpoints`.
> (The internal `molecule_builder.compose_reaction` helper still exists for power
> users and tests, but is not part of the agent tool surface.)
>
> Surface/bulk reactions (adsorption on a crystal) also require human
> intervention, because adsorption geometries are non-trivial.

---

## Geometry manipulation (surfaces, supercells, periodicity)

### `build_surface(query, source="materials_project", miller_indices=None,
                   layers=4, vacuum=10.0, supercell=None, sublayers=1,
                   index=0) → dict`
Fetch a bulk structure and cut a slab with `ase.build.surface`. The slab is
periodic in-plane and **non-periodic (vacuum) along the normal**, i.e. ready to
relax.

```python
# m-plane of wurtzite GaN, 4 layers, 10 Å vacuum:
slab = tools.build_surface("GaN", source="materials_project",
                           miller_indices=[1, 0, 0], layers=4, vacuum=10.0)
```

Returns the slab payload (`symbols`/`positions`/`cell`/`pbc`/`natoms`) plus
`miller_indices`, `vacuum_A`, `source_ref`, `bulk_formula`, `note`. With the
CP2K backend the resulting `pbc=[True,True,False]` makes a
neutral slab run in a 3D-periodic cell with the surface-dipole correction along
the vacuum axis (equivalent to a 2D Poisson solver).

### `make_supercell(structure, scaling) → dict`
Scale the cell by an integer vector `[nx, ny, nz]` and replicate the atoms. This
is just "multiply the three lattice vectors and replicate":

```python
big = tools.make_supercell(slab, [2, 2, 1])   # 2x2x1 supercell
```

Returns the supercell payload plus `scaling`, `natoms`, and
`cell_lengths_before_A` / `cell_lengths_after_A`.

### `set_pbc(structure, pbc, vacuum=None) → dict`
Set per-axis periodicity, optionally adding vacuum on the non-periodic axes.

```python
slab = tools.set_pbc(slab, [True, True, False], vacuum=12.0)
```

Returns the updated payload plus `pbc`, `vacuum_A`, `cell_lengths_A`, `note`.
Use this to get an x,y-periodic / z-isolated slab, then relax with the cell
fixed (`run_optimize_geometry`).

---

## Human-in-the-loop: visualization, review, approval

### `list_visualization_backends() → dict`
Usable backends now + the recommended one.

### `visualize_structure(structure, backend=None, outdir=None) → dict`
Show a structure (degrading gracefully to `file`/`text` headlessly). Returns
`backend`, `shown`, `files`, `text`, `note`.

### `visualize_trajectory(structures, backend=None, outdir=None) → dict`
Show a list of structures (e.g. NEB images).

### `review_structure(structure, title="structure", role=None, round_label=None,
                    path=None, stage_dir=None) → dict`
Open **one** structure in **ASE-GUI** for a single human edit round. The user
moves atoms, saves back to the same file, and signals done; the edited geometry
is read back.

The editable file gets a human-readable name: `role="start"` / `"end"` →
`<stage_dir>/start.xyz` (`end.xyz`), or `start.traj`/`end.traj` for periodic
systems. A clear banner (`round_label`, e.g. `"ROUND 1 of 2"`) is printed before
the GUI opens so the user always knows which endpoint they are editing.

Returns `structure` (edited payload), `edited`, `reviewed`, `path`, `file`
(basename), `note`.

> **Interactive by design.** Headless (no `DISPLAY`/`WAYLAND_DISPLAY`) it returns
> `{"ok": False, "interactive_required": True}` — no silent offline fallback.
> It also detects a *stale* save (file mtime unchanged after the user pressed
> Enter) and reports it in `note`, guarding against ASE-GUI's "Save As defaults
> elsewhere" footgun.

### `check_neb_path(reactant, product, nimages=5, min_ok=0.7) → dict`
Interpolate a path and report the **minimum interatomic distance per image**.
Flags images with contacts closer than `min_ok` Å.

Returns `ok`, `min_ok_A`, `min_distance_per_image`, `bad_images`, `note`.

> Use this to decide whether your endpoints are sane *before* an expensive NEB.

### `prepare_neb_endpoints(start, backend=None, relax=True, fmax=0.05,
                           max_steps=200, charge=0, multiplicity=1,
                           fix_bonds=None, fmax_relax=None, stage_dir=None) → dict`
**The recommended NEB endpoint workflow.** You supply **one** start structure;
the tool drives **two explicit human editing rounds** so a person always defines
both endpoints:

1. **Round 1 (reactant):** open `start` in ASE-GUI; the user edits it into the
   reactant and saves → `start.xyz`.
2. **Round 2 (product):** open a **copy of the edited reactant** in ASE-GUI; the
   user edits it into the product and saves → `end.xyz`. Because it starts from a
   copy, the product has the same atoms **in the same order** automatically — the
   user only moves atoms, never reorders them.
3. `relax=True` → relax both endpoints to local minima.
4. Validate the pair is NEB-compatible and return a `path_check`.

A dedicated **per-reaction folder** (`<workdir>/neb_<timestamp>/`, or
`stage_dir`) holds `start.xyz`/`end.xyz` and later the NEB files.

Returns `reactant`, `product`, `relaxed`, `endpoint_energies_eV` (may be `None`),
`path_check`, `reaction_dir`, `start_file`, `end_file`, and `rounds` (per-round
`role`, `file`, `edited`, `note`).

`fix_bonds` is a list of `[i, j]` atom-index pairs held at their starting
distance during relaxation of **both** endpoints (to stop a reactant complex from
collapsing to product); applies to both rounds, so pick pairs sensible in a
shared frame or relax without constraints.

> **Interactive by design.** Headless returns
> `{"ok": False, "interactive_required": True}`.

### `set_approval_policy(...) → dict`
Configure when a human must approve a calculation. Accepts `prompter`,
`policy`, `require_for_tasks`, `require_for_backends`, `always_require`,
`auto_approve`, `visualize`. See [QUICKSTART.md §7](./QUICKSTART.md#7-human-in-the-loop--approval).

### `get_approval_state() → dict`
Current approval configuration.

---

## Calculations

All calculation tools take a **structure payload** (from `fetch_structure`,
`build_molecule`, `review_structure`, or a `prepare_neb_endpoints` output).

### `run_single_point(structure, backend=None, charge=0, multiplicity=1) → dict`
One-shot energy + forces. Returns `energy_eV`, `fmax_eV_per_A`, `forces`,
`converged`, `warnings`.

### `run_optimize_geometry(structure, backend=None, fmax=0.05, max_steps=200,
                           freeze_indices=None, charge=0, multiplicity=1) → dict`
Relax positions at fixed cell with ASE's BFGS. `freeze_indices` holds atoms fixed
(e.g. bottom slab layers). If BFGS fails numerically it restarts from the initial
geometry with FIRE and says so in `warnings`. In a draft the agent proposes BFGS
or FIRE as part of the optimization setting.
Returns `energy_initial_eV`, `energy_final_eV`, `fmax_eV_per_A`, `converged`,
`steps`, `positions`, `cell`, `symbols`, `warnings`.

### `run_optimize_cell(structure, backend=None, fmax=0.05, max_steps=100,
                       charge=0, multiplicity=1) → dict`
Relax cell **and** positions (variable-cell). Needs stress, so use `cp2k`.
Gated by approval by default.

### `run_converge_kpoints(structure, backend=None, grids=None,
                          energy_tol_eV=0.01) → dict`
Scan `n×n×n` Monkhorst-Pack grids (default `[1,2,3,4,6]`) and recommend the
first converged grid. Non-periodic systems short-circuit (k-points are N/A).
Gated by approval by default.

### `run_converge_cutoff(structure, backend=None, cutoffs=None,
                         energy_tol_eV=0.01) → dict`
Scan plane-wave cutoffs in Ry (default `[300,400,500,600,800]`) and recommend a
converged value. Gated by approval by default.

### `run_neb_transition_state(initial, final, backend=None, nimages=3,
                              fmax=0.05, climb=True, freeze_indices=None,
                              charge=0, multiplicity=1) → dict`
Run a nudged-elastic-band search. `initial`/`final` **must contain the same
atoms in the same order** (use `prepare_neb_endpoints`, whose product is a copy
of the reactant so ordering matches automatically). This requirement is checked
here and returns a clear error if violated. The path is initialized with IDPP
interpolation.

Returns:
- `nimages` (total, including endpoints),
- `energies_eV` (per image),
- `barrier_eV`, `reaction_energy_eV`,
- `ts_index` (highest-energy image),
- `ts_positions`, `symbols`,
- `images` (full relaxed path: `[{symbols, positions}, ...]`),
- `converged`.

> The most expensive task; always gated by approval by default.

---

## Results: what "success" looks like

```python
neb = tools.run_neb_transition_state(init, fin, backend="cp2k", nimages=5)
if neb["ok"]:
    print("barrier", neb["barrier_eV"], "eV")
    print("TS at image", neb["ts_index"])
else:
    print("failed:", neb["error"])   # e.g. SCF non-convergence
```
