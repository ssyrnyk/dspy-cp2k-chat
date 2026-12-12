# dspy_cp2k

An agent-toolkit for computational surface chemistry, built around a custom
CP2K/ASE calculator (ported from the original research `CP2KD.py`) and packaged
so a **DSPy** agent can drive it as a set of tools.

The goal: an agent that can automatically

1. **fetch structures** from the Materials Project (or local files / samples),
2. **optimize cell conditions** (geometry, cell, k-point & cutoff convergence),
3. **run a variety of calculations** (single points, relaxations, NEB
   transition-state searches),

all while reasoning over structured results.

## Design

- **One program per calculator.** `CP2KCalculator` drives CP2K;
  `XTBCalculator` drives the `xtb` binary (on `$PATH`); `MockCalculator` is a
  standalone synthetic potential for development. No backend logic is mixed
  into another.
- **Mock by default.** The active backend defaults to `mock` so the whole
  agent can be developed and tested with no CP2K install, no API key, no HPC.
- **Tools are plain functions.** Every agent-facing tool is a typed function
  returning a JSON-serializable dict. Expected failures (no API key, unknown
  material) return `{"ok": False, "error": ...}` instead of raising.
- **DSPy is optional.** The calculator and tool layers work without DSPy; the
  harness imports DSPy lazily and also ships a dependency-free `ScriptedAgent`.

## Layout

```
dspy_cp2k/
  config.py            # runtime configuration (backend, binaries, workdir, keys)
  calculator.py        # CP2KCalculator, XTBCalculator, MockCalculator, CalcResult
  structure_sources.py # Materials Project / local file / built-in samples
  calculations.py      # single_point, optimize_geometry/cell, converge_*, run_neb
  tools.py             # the agent-facing tool surface (plain dicts)
  harness.py           # DSPy agent + ScriptedAgent + factories
  templates/           # bundled CP2K input templates
```

## Quick start

### Without DSPy (just the tools)

```python
from dspy_cp2k import configure, tools

configure(backend="mock")            # or "xtb" / "cp2k"

rec = tools.fetch_structure("Si", source="sample")
print(tools.summarize_structure(rec))
print(tools.run_single_point(rec))
```

### With xtb (real, cheap physics; isolated molecules only)

```python
from dspy_cp2k import configure, tools
configure(backend="xtb")             # uses the `xtb` binary on $PATH
rec = tools.fetch_structure("H2O", source="sample")
print(tools.run_optimize_geometry(rec, backend="xtb"))
```

### With the Materials Project

```python
from dspy_cp2k import configure, tools
configure(mp_api_key="YOUR_KEY")     # or set $MP_API_KEY
rec = tools.fetch_structure("GaN", source="materials_project")
```

### Talking to the agent

```bash
export CP2K_DATA_DIR=/path/to/cp2k/data    # basis sets and potentials
export DSPY_CP2K_BINARY=cp2k
export OPENAI_API_KEY=...                  # or any provider LiteLLM supports
python -m dspy_cp2k chat --lm openai/gpt-4o-mini
```

You describe the goal and set up the geometry (the agent opens ASE-GUI when
atoms must be placed by hand). The agent then

1. searches the CP2K input reference of *your* binary (`cp2k --xml`) and the
   bundled guides, and lists the basis sets and potentials you have installed;
2. presents **one setting at a time**, each with its reason, a sentence quoted
   from the manual (checked to be really there) and the alternatives. You type
   `y`, or say what to change or ask; Enter alone does nothing. Settings cannot
   be skipped or batched, and changing one reopens those that depend on it.
   Invented basis sets, mismatched potentials and impossible spin states are
   refused before you see them;
3. has CP2K parse the complete input (`cp2k --check`);
4. runs it after **you** confirm at the prompt, leaving inputs, outputs, reasons
   and results in `./calculations/<name>/`.

Passing these checks means a plan is consistent, not that it is converged or
that the method is right for the chemistry.

### Dependency-free harness (for tests)

```python
from dspy_cp2k.harness import ScriptedAgent, Step

agent = ScriptedAgent()
result = agent.run([
    Step("fetch_structure", {"query": "Si", "source": "sample"}),
    Step("run_single_point", {"structure": ..., "backend": "mock"}),
])
```

## Configuration

Set via `dspy_cp2k.configure(...)` or environment variables:

| key             | env var                | default        |
|-----------------|------------------------|----------------|
| `backend`       | `DSPY_CP2K_BACKEND`    | `mock`         |
| `cp2k_binary`   | `DSPY_CP2K_BINARY`     | `cp2k.psmp`    |
| `xtb_binary`    | `DSPY_CP2K_XTB_BINARY` | `xtb`          |
| `workdir`       | `DSPY_CP2K_WORKDIR`    | temp dir       |
| `mp_api_key`    | `MP_API_KEY`           | *(none)*       |

## Status / caveats

- The `cp2k` backend shells out to a real CP2K binary. `tests/test_cp2k_backend.py`
  checks its forces and stress against finite differences (about 8 minutes;
  skipped if no binary is found). Set `CP2K_DATA_DIR` if CP2K cannot find its
  basis sets, and `DSPY_CP2K_BINARY` if it is not called `cp2k.psmp`. The `xtb` backend is tested against a real `xtb` install.
- The mock backend returns synthetic energies/forces — never use it for
  scientific conclusions.
- `converge_kpoints` / `run_neb` with the mock backend run the control flow
  but produce numbers that must not be trusted.
