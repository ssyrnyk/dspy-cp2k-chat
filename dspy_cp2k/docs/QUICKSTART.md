# dspy_cp2k — Quickstart

`dspy_cp2k` is a small harness that lets **you talk to an AI agent** and have it
set up sensible NEB (and other) calculations for you. You describe the chemistry
in plain English; the agent fetches/prepares structures, picks sane defaults, and
runs (or proposes) the calculation through a set of safe, structured tools.

This page gets you from zero to a running calculation in a few minutes.

---

## 0. Install

```bash
pip install -r requirements.txt      # ase, numpy, (optional) mp-api, dspy-ai
```

Optional extras:

```bash
pip install dspy-ai                  # to talk to an LLM agent
pip install mp-api                   # Materials Project structures
```

Real physics needs one of:

- **`xtb`** binary on `$PATH` (cheap tight-binding screening), and/or
- **CP2K** installed (`cp2k.psmp` on `$PATH`, or set `DSPY_CP2K_BINARY`).

Everything works with the built-in **`mock`** backend for plumbing/demos with no
external dependencies.

---

## 1. Smoke test (no setup required)

```bash
python -m dspy_cp2k capabilities        # what's available in your env
python -m dspy_cp2k demo --backend mock # end-to-end toy calculation
```

`capabilities` tells you the active backend, which structure sources are live,
and which visualization backends exist (important on a headless cluster — you'll
only get `file`/`text` there).

---

## 2. Use it without an LLM (just the tools)

Every agent-facing action is a plain function that returns a JSON-able `dict`
with `ok: True/False`. You can call them yourself:

```python
from dspy_cp2k import configure, tools

configure(backend="mock")                      # or "xtb" / "cp2k"

rec = tools.fetch_structure("Si", source="sample")
print(tools.summarize_structure(rec)["structure"])
print(tools.run_single_point(rec)["energy_eV"])
```

Failures never raise — you get `{"ok": False, "error": "..."}` so you can branch
on them.

---

## 3. Talk to the AI agent (the main use case)

### Interactive terminal (`chat`)

You are **not tied to any provider**: any model LiteLLM supports works via a
`provider/model` string (deepseek, openai, anthropic, groq, ollama, ...). Provider
keys are read from the usual environment variables.

```bash
pip install dspy-ai
export MP_API_KEY=...            # Materials Project key
export DEEPSEEK_API_KEY=...      # key for the LLM you name below

# DeepSeek only:
python -m dspy_cp2k chat --lm deepseek/deepseek-chat --backend xtb
```

You'll get a `you >` prompt. Type a request and the agent calls the tools for you:

```
you > fetch wurtzite GaN, build its m-plane (1 0 0) slab with 4 layers and
      10 A vacuum, make a 2x2x1 supercell, keep it periodic in x,y only, then
      relax the atoms with cp2k and report the final energy and fmax
```

#### Fallback chains

If the primary model fails (missing key, rate limit, outage), the next one is
tried automatically. List fallbacks with `--fallback-lm` (repeatable) or a
comma-separated `--lm`:

```bash
# DeepSeek first, then OpenAI if DeepSeek errors:
python -m dspy_cp2k chat --lm deepseek/deepseek-chat \
                         --fallback-lm openai/gpt-4o-mini

# equivalent, comma-separated form:
python -m dspy_cp2k chat --lm "deepseek/deepseek-chat,openai/gpt-4o-mini"
```

Models with a provider key already set in the environment are preferred as the
starting point; the rest stay in the chain as backups.

`help` shows examples; `quit` exits. Flags: `--lm`, `--fallback-lm`, `--backend`,
`--mp-api-key`, `--workdir`, `--max-iters`, `--quiet`.

Environment defaults: `DSPY_CP2K_LM` (primary, may be comma-separated) and
`DSPY_CP2K_FALLBACK_LM` (comma-separated fallbacks).

### From Python

The agent is also a normal object wired to all the tools:

```python
from dspy_cp2k.harness import build_agent

agent = build_agent(lm="openai/gpt-4o-mini")   # needs `pip install dspy-ai`
result = agent.run(
    "Fetch wurtzite GaN, converge the k-points with cp2k, then relax the "
    "geometry and report the final energy and fmax."
)
print(result["answer"])
```

Good things to ask it to do:

- *"Relax silicon and tell me if it converged."*
- *"Converge the plane-wave cutoff for TiO2 before a production run."*
- *"Set up an SN2 NEB for OH⁻ + CH₃I → CH₃OH + I⁻ with a sane starting path."*

The agent is instructed to prefer cheap backends (`mock` → `xtb`) while
exploring and reserve `cp2k` for final production.

---

## 4. The NEB workflow (what this harness is really for)

NEB is the most expensive and most error-prone calculation. The supported flow is
**get a start structure → two human edit rounds (ASE-GUI) → relax → run**.

```python
from dspy_cp2k import configure, tools

configure(backend="xtb")     # cheap backend for endpoint preparation
# For unattended runs, auto-approve. In real life leave this off so you get
# prompted (and shown the structure) before spending CPU time.
# tools.set_approval_policy(prompter=AutoApprover(), auto_approve=True)

# 1) Get a starting structure (a molecule or crystal).
start = tools.build_molecule("C[I]")           # or fetch_structure(...)
assert start["ok"], start

# 2) Two interactive edit rounds + relax + path check.
#    Round 1: ASE-GUI on start.xyz  -> you edit the REACTANT.
#    Round 2: ASE-GUI on end.xyz (a copy of the reactant) -> you edit the PRODUCT.
#    Same atom order is guaranteed by construction; both then relax to minima.
prep = tools.prepare_neb_endpoints(start, backend="xtb", relax=True)
assert prep["ok"], prep.get("error")
print("reaction folder:", prep["reaction_dir"])
print("start file:", prep["start_file"], "end file:", prep["end_file"])
print("path_check:", prep["path_check"])

# 3) Run the NEB on the prepared endpoints.
neb = tools.run_neb_transition_state(
    prep["reactant"], prep["product"],
    backend="xtb", nimages=3, fmax=0.05, climb=True,
)
if neb["ok"]:
    print("barrier (eV):", neb["barrier_eV"])
    print("reaction energy (eV):", neb["reaction_energy_eV"])
    print("TS image index:", neb["ts_index"])
else:
    print("NEB failed:", neb["error"])
```

### Which frame is start, and where does it save?

There is **no automatic fragment placement** — a human defines both endpoints.
So the flow makes the two rounds unambiguous and easy to save:

- Before each round it prints a banner — `ROUND 1 of 2: EDIT THE REACTANT`
  (role `START`) or `ROUND 2 of 2: EDIT THE PRODUCT` (role `END`) — with the full
  file path.
- The endpoints are saved as **`start.xyz`** and **`end.xyz`** inside a
  **per-reaction folder** (`<workdir>/neb_<timestamp>/`). Periodic systems use
  `.traj` instead of `.xyz` to keep the cell.
- ASE-GUI's Ctrl-S opens a *Save As* dialog that doesn't default to the file's
  own directory, so the GUI is launched *in the reaction folder* to help, and after
  you press Enter the tool **checks whether the file was actually modified**. If
  not, it re-prompts and tells you the exact path to save to — a mis-saved edit is
  caught, not silently lost. Type `skip` to keep the unchanged guess.

### Why the editing step matters

A blind interpolation between badly placed endpoints often drives atoms onto top
of each other, and tight-binding/DFT calculators then fail or give garbage.
`prepare_neb_endpoints` returns a `path_check`, and you can call `check_neb_path`
yourself: it flags images with contacts closer than `min_ok` (0.7 Å). The human
editing rounds are the "human-in-the-loop" safety net that makes the whole thing
robust.

---

## 5. Backends at a glance

| backend | cost | when to use |
|---------|------|-------------|
| `mock`  | free | development, testing the control flow. **Synthetic numbers — never scientific.** |
| `xtb`   | cheap | fast screening; **good for intact molecules / near-equilibrium geometries**, unreliable for strained or dissociating fragments |
| `cp2k`  | expensive | production energies/forces/barriers |

> **xtb caveat.** GFNn-xTB is parameterized around equilibrium geometries,
> frequencies, and non-covalent interactions. It handles intact molecular
> fragments well, but on **non-equilibrium, strained, or half-formed-bond**
> geometries (exactly what NEB images look like) it can fail to converge its SCF
> or give poor forces. Use `xtb` for a quick first look; use `cp2k` for the NEB
> you will actually trust.

---

## 6. Configuration

```python
from dspy_cp2k import configure
configure(backend="xtb")                       # or set DSPY_CP2K_BACKEND
configure(workdir="/scratch/my_project")
configure(mp_api_key="YOUR_KEY")               # or set MP_API_KEY
configure(xtb_binary="xtb", cp2k_binary="cp2k.psmp")
```

See **[CONFIGURATION.md](./CONFIGURATION.md)** for the full list and env vars.

---

## 7. Human-in-the-loop & approval

Expensive tasks (NEB, cell relaxation, k-point/cutoff scans) and the `cp2k`
backend require **human approval** by default. When something is about to run,
the toolkit shows you the structure and asks you to confirm. On a headless
machine with no TTY it **fails safe (denies)** rather than silently burning CPU.

```python
from dspy_cp2k import tools
from dspy_cp2k.approval import AutoApprover, CallbackPrompter

tools.set_approval_policy(always_require=True)          # be extra cautious
tools.set_approval_policy(auto_approve=True)            # trusted batch runs
tools.set_approval_policy(prompter=AutoApprover())      # non-interactive
# or wire your own GUI/web dialog:
tools.set_approval_policy(
    prompter=CallbackPrompter(lambda req: True)         # return bool / dict / decision
)
```

---

## 8. Next steps

- **[CONFIGURATION.md](./CONFIGURATION.md)** — all knobs and environment variables.
- **[TOOLS.md](./TOOLS.md)** — the complete tool reference (every function, input, output).
- **[NEB_GUIDE.md](./NEB_GUIDE.md)** — detailed NEB recipe and troubleshooting.
