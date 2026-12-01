# dspy_cp2k documentation

Start here depending on what you want to do.

| Doc | Read it when you want to… |
|-----|---------------------------|
| **[QUICKSTART.md](./QUICKSTART.md)** | install, run the smoke test, and do your first AI-driven NEB in minutes |
| **[CONFIGURATION.md](./CONFIGURATION.md)** | change backends, set an MP key, pick a workdir, wire visualization/approval |
| **[TOOLS.md](./TOOLS.md)** | look up the exact signature/return value of any tool |
| **[NEB_GUIDE.md](./NEB_GUIDE.md)** | set up a *good* NEB and troubleshoot when it fails |
| **[../README.md](../README.md)** | the high-level design overview of the toolkit |

## The 30-second version

```python
from dspy_cp2k.harness import build_agent
agent = build_agent(lm="openai/gpt-4o-mini")        # needs `pip install dspy-ai`
print(agent.run(
    "Set up an SN2 NEB for OH- + CH3I -> CH3OH + I- and report the barrier."
)["answer"])
```

Or drive the tools directly without an LLM:

```python
from dspy_cp2k import configure, tools
configure(backend="mock")
rec = tools.fetch_structure("Si", source="sample")
print(tools.run_single_point(rec)["energy_eV"])
```

## Backends

`mock` (free, synthetic) → `xtb` (cheap, real; near-equilibrium only) →
`cp2k` (expensive, real; trust your production numbers to this).

See [CONFIGURATION.md](./CONFIGURATION.md) for details.
