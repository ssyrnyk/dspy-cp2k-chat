# dspy_cp2k — Configuration

All runtime settings live in one small config object (`dspy_cp2k.config`). You
can set them three ways, in increasing priority:

1. **Environment variables** (read at startup).
2. **`dspy_cp2k.configure(...)`** (programmatic, any time).
3. **Per-call keyword arguments** on a tool (e.g. `backend="xtb"`).

---

## `configure(...)`

```python
from dspy_cp2k import configure

configure(
    backend="xtb",                      # "mock" | "xtb" | "cp2k"
    cp2k_binary="cp2k.psmp",
    xtb_binary="xtb",
    workdir="/scratch/my_project",      # where CP2K/xtb scratch + outputs go
    mp_api_key="YOUR_KEY",
)
```

`configure()` raises `TypeError` if you pass an unknown key (catches typos).

The current settings can be inspected with:

```python
from dspy_cp2k.config import get_config
print(get_config())
```

---

## Settings and environment variables

| setting        | env var                | default        | meaning |
|----------------|------------------------|----------------|---------|
| `backend`      | `DSPY_CP2K_BACKEND`    | `mock`         | which calculator to use by default |
| `cp2k_binary`  | `DSPY_CP2K_BINARY`     | `cp2k.psmp`    | CP2K executable |
| `xtb_binary`   | `DSPY_CP2K_XTB_BINARY` | `xtb`          | xtb executable |
| `workdir`      | `DSPY_CP2K_WORKDIR`    | `./calculations` | where each run's folder is created (see below) |
| `input_viewer` | `DSPY_CP2K_INPUT_VIEWER` | *(none)*     | program that opens the input before you confirm a run, e.g. `kate` |
| `mp_api_key`   | `MP_API_KEY`           | *(none)*       | Materials Project API key |

### Where runs go

Every run the agent starts gets its own folder,
`<workdir>/<title>_<date>_<time>/`, which is never deleted:

| file | contents |
|------|----------|
| `confirmed.txt` | the plan and the input exactly as you confirmed them |
| `run.py` | repeats the calculation without the agent: `python run.py [output folder]`; every setting is written out in it and can be edited |
| `manifest.json` | every setting and the reason given for it |
| `structure.xyz`, `structure.traj` | the starting geometry |
| `plan.inp` | the CP2K input (CP2K runs) |
| `optimization.traj` | every optimisation step with its energy and forces |
| `final.xyz`, `final.traj` | the final geometry |
| `neb_end.traj` | the end point of a NEB |
| `result.json` | the numbers reported |
| `cp2k_*/` or `xtb_*/` | the engine's own working folder and output |

Before you confirm, the input is printed; if `input_viewer` is set it is also
written to `<workdir>/to_review/` and opened there. `workdir` should be on a
disk that survives a reboot: not `/tmp`, which is often cleared.

Setting them via the shell:

```bash
export DSPY_CP2K_BACKEND=xtb
export DSPY_CP2K_WORKDIR=/scratch/$USER/dspy
export MP_API_KEY=...
```

---

## Backends

### `mock` (default, free)
Returns **synthetic** energies/forces. It exists so the whole agent/tool stack
can be developed and tested with no CP2K install, no API key, and no HPC. It is
**deterministic** and **must never be used for scientific conclusions**.

### `xtb` (cheap, real)
Drives the `xtb` binary (GFN2-xTB by default). **Isolated molecules only**:
periodic systems, cutoffs and k-points are refused. Good for fast screening of **intact,
near-equilibrium molecules**. Unreliable for strained or dissociating fragments
(see the caveat in the Quickstart). Needs `xtb` on `$PATH` or
`configure(xtb_binary=...)`.

### `cp2k` (expensive, real)
Drives CP2K via the bundled input templates. This is what to trust for
production single points, relaxations, and NEB barriers. It runs CP2K
externally; make sure `cp2k.psmp` is on `$PATH` or set `cp2k_binary`.

```python
configure(backend="cp2k", cp2k_binary="/opt/cp2k/bin/cp2k.psmp")
```

---

### `cp2k-tb` (tight binding inside CP2K)
GFN2-, GFN1- or IPEA1-xTB run by CP2K through the tblite library (needs a CP2K
built with tblite). Unlike standalone `xtb` it handles slabs and crystals, with
k-points. No basis sets, potentials or cutoff. A periodic cell is treated as
3D periodic (a slab keeps its vacuum, without a dipole correction), and only
neutral periodic cells are accepted. Fermi smearing at 300 K by default, as in
tblite itself, with damped charge mixing; this converged an ibuprofen molecule
on a GaN surface (97 atoms) where the defaults did not. Use it for starting
geometries and screening of systems too large for DFT here, not for final
energies.

## Placing molecules on surfaces

* `add_adsorbate` -- a small molecule from ASE's list (CO, H2O, CH3, ...) or an
  atom on a named site (ontop, bridge, fcc, hcp) at a given height.
* `place_molecule` -- any molecule you built or loaded (e.g. from SMILES) on a
  slab: `flat` or `upright`, which element faces the surface (e.g. O for a
  carboxylic acid), where in the cell, rotation about the normal, and the gap
  to the surface. It refuses atoms closer than 70% of a bond to the surface,
  overlap with the molecule's periodic copies, and too little vacuum above,
  and reports the clearance to the periodic copies (aim for 8 A or more).

## Structure sources

`fetch_structure(query, source=...)` accepts:

| `source`            | `query` is…                                   |
|---------------------|-----------------------------------------------|
| `materials_project` | an MP id (`mp-149`) or formula (`GaN`, `TiO2`) |
| `local_file`        | a path to an `.xyz` / `.cif` / `.vasp` / … file |
| `sample`            | a built-in name (`Si`, `GaN`, `Cu`, `TiO2`, `Pt`) |

Materials Project needs `mp-api` and a key (via `configure(mp_api_key=...)` or
`$MP_API_KEY`). If either is missing you get a clear `{"ok": False, "error": ...}`
— never silently-wrong data.

```python
from dspy_cp2k import tools
print(tools.list_samples()["samples"])           # built-in samples
rec = tools.fetch_structure("TiO2", source="materials_project")
```

---

## On-the-fly molecule building

`build_molecule` turns a single SMILES string into a 3D geometry using
**RDKit** (preferred) or **Open Babel** (`obabel --gen3d`). Multi-fragment
reactions are **not** auto-assembled (no `build_reaction_guess` tool) — a human
defines the two endpoints in ASE-GUI via `prepare_neb_endpoints` (see
[QUICKSTART.md §4](./QUICKSTART.md#4-the-neb-workflow-what-this-harness-is-really-for)).
Check what's available:

```python
from dspy_cp2k import tools
print(tools.list_molecule_backends())
```

Install one of:

```bash
pip install rdkit           # recommended
# or
apt install openbabel       # provides the `obabel` binary
```

---

## Visualization backends

`visualize_structure` picks the nicest backend that works and never blocks:

| backend      | needs | notes |
|--------------|-------|-------|
| `ase_gui`    | display + `ase` | interactive, best on a workstation |
| `nglview`    | Jupyter + `nglview` | notebook 3D |
| `py3dmol`    | Jupyter + `py3Dmol` | notebook 3D |
| `matplotlib` | non-`Agg` backend | static figure |
| `file`       | nothing | writes `.xyz`/`.png` for later |
| `text`       | nothing | ASCII xyz block (always works) |

```python
from dspy_cp2k import tools
print(tools.list_visualization_backends())
```

On a headless cluster you'll get `file`/`text` — perfectly fine; humans can open
the exported files later.

---

## Approval / human-in-the-loop

The approval gate is configured through `set_approval_policy` (see
[QUICKSTART.md §7](./QUICKSTART.md#7-human-in-the-loop--approval)). It is stored
in module state and applies to all subsequent tool calls in the session.

Task → cost tier mapping used by the policy:

| backend | cost tier | requires approval by default? |
|---------|-----------|-------------------------------|
| `mock`  | free      | no |
| `xtb`   | cheap     | no (but scans/NEB are always gated by task) |
| `cp2k`  | very_expensive | **yes** (backend is gated) |

Always-gated tasks by default: `run_neb_transition_state`, `run_optimize_cell`,
`run_converge_kpoints`, `run_converge_cutoff`.
