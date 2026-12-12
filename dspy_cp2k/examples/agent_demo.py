"""End-to-end examples for the dspy_cp2k toolkit.

Run this script to see the toolkit in action with no external dependencies:

    python -m dspy_cp2k.examples.agent_demo

It demonstrates:
  * the tool surface (fetch -> summarize -> calculate)
  * the dependency-free ScriptedAgent
  * how you would build the DSPy agent (commented, needs dspy + an LM)

Backend defaults to ``mock``. Set ``--backend xtb --sample H2O`` to
use a real xtb binary (molecules only).
"""

from __future__ import annotations

import argparse
import json

from .. import configure, tools
from ..harness import ScriptedAgent, Step, dspy_available


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="mock", choices=["mock", "xtb", "cp2k"])
    parser.add_argument("--sample", default="GaN")
    args = parser.parse_args()

    configure(backend=args.backend)
    print(f"\n=== backend: {args.backend} | sample: {args.sample} ===\n")

    # 1. Low-level tool usage -------------------------------------------------
    print("-- raw tool call: fetch_structure --")
    rec = tools.fetch_structure(args.sample, source="sample")
    print(json.dumps({k: rec[k] for k in ("ok", "source", "formula", "natoms",
                                          "structure_id") if k in rec}, indent=2))

    # 2. A scripted plan via the dependency-free harness ----------------------
    print("\n-- ScriptedAgent plan --")
    agent = ScriptedAgent()
    results = agent.run([
        Step("set_backend", {"backend": args.backend}),
        Step("describe_capabilities", {}),
        Step("run_single_point", {"structure": rec, "backend": args.backend}),
        Step("run_optimize_geometry",
             {"structure": rec, "backend": args.backend, "fmax": 0.1, "max_steps": 15}),
    ])
    for r in results:
        label = r.get("task", "?")
        if not r.get("ok"):
            print(f"  {label}: FAILED: {r.get('error')}")
        elif label == "single_point":
            print(f"  single_point: E = {r['energy_eV']:.3f} eV")
        elif label == "optimize_geometry":
            print(f"  optimize_geometry: {r['energy_initial_eV']:.3f} -> "
                  f"{r['energy_final_eV']:.3f} eV (converged={r['converged']})")
        elif label == "describe_capabilities":
            print(f"  active_backend = {r['active_backend']}")
        else:
            print(f"  {label}: ok={r.get('ok')}")

    # 3. The DSPy agent (requires dspy + an LM) -------------------------------
    print("\n-- DSPy agent --")
    if dspy_available():
        print("  dspy is installed; build an agent with:")
        print("    from dspy_cp2k.harness import build_agent")
        print('    agent = build_agent(lm="openai/gpt-4o-mini")')
        print('    print(agent.run("...task...")["answer"])')
    else:
        print("  dspy not installed -- skipping (pip install dspy-ai to enable).")


if __name__ == "__main__":
    main()
