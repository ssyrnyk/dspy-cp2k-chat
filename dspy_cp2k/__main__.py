"""Command-line entry point: ``python -m dspy_cp2k``.

Subcommands:

    python -m dspy_cp2k capabilities
    python -m dspy_cp2k demo --backend mock
    python -m dspy_cp2k demo --backend xtb --sample H2O
    python -m dspy_cp2k chat --lm deepseek/deepseek-chat
    python -m dspy_cp2k chat --lm deepseek/deepseek-chat --fallback-lm openai/gpt-4o-mini
    python -m dspy_cp2k chat --lm "deepseek/deepseek-chat,openai/gpt-4o-mini"

``chat`` starts an interactive REPL: type a natural-language request, the
DSPy agent decides which tools to call, and prints the answer. It needs the
``dspy`` package and an LLM. Any provider LiteLLM supports works via a
``provider/model`` string (deepseek, openai, anthropic, groq, ollama, ...).

Provider API keys are read from the usual environment variables
(``DEEPSEEK_API_KEY``, ``OPENAI_API_KEY``, ...). If the primary model fails
(missing key, rate limit, outage), the next model in the chain is tried. Set
``MP_API_KEY`` (or pass ``--mp-api-key``) to use the Materials Project.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from . import style, tools
from .config import configure, get_config


def _cmd_capabilities(args) -> int:
    print(json.dumps(tools.describe_capabilities(), indent=2, default=str))
    return 0


def _cmd_demo(args) -> int:
    configure(backend=args.backend)
    print(f"# backend = {args.backend}, sample = {args.sample}")

    rec = tools.fetch_structure(args.sample, source="sample")
    if not rec.get("ok"):
        print("fetch failed:", rec.get("error"))
        return 1
    print("formula:", rec.get("formula"), "natoms:", rec.get("natoms"))

    summ = tools.summarize_structure(rec)
    print("summary:", json.dumps(summ.get("structure"), default=str))

    sp = tools.run_single_point(rec, backend=args.backend)
    if not sp.get("ok"):
        print("single point failed:", sp.get("error"))
        return 1
    print("single point energy (eV):", _fmt(sp.get("energy_eV")),
          "fmax:", _fmt(sp.get("fmax_eV_per_A")))

    og = tools.run_optimize_geometry(rec, backend=args.backend, fmax=0.1,
                                     max_steps=args.max_steps)
    print("opt: E0 =", _fmt(og.get("energy_initial_eV")),
          "-> E1 =", _fmt(og.get("energy_final_eV")),
          "converged:", og.get("converged"))
    return 0


def _fmt(x):
    try:
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return str(x)


_BANNER = r"""
  dspy_cp2k chat  --  type a request, or 'help' / 'quit'.
  Examples:
    - load slab.xyz and let me place a CO on it, then relax it
    - what would you use for the d-band of Cu, and why?
    - show me the plan's CP2K input / use a bigger basis / go ahead
"""


def _build_lm_chain(args) -> Optional[str]:
    """Combine --lm (possibly comma-separated) and --fallback-lm into one chain."""
    from .harness import parse_lm_chain

    chain: List[str] = []
    if args.lm:
        chain.extend(parse_lm_chain(args.lm))
    for extra in (args.fallback_lm or []):
        chain.extend(parse_lm_chain(extra))
    # De-duplicate, preserving order.
    seen = set()
    ordered = []
    for model in chain:
        if model not in seen:
            seen.add(model)
            ordered.append(model)
    return ",".join(ordered) if ordered else None


def _cmd_chat(args) -> int:
    # --- configuration from flags / env --------------------------------
    if args.mp_api_key:
        configure(mp_api_key=args.mp_api_key)
    if args.workdir:
        configure(workdir=args.workdir)
    if args.backend:
        configure(backend=args.backend)

    from .harness import dspy_available

    if not dspy_available():
        print("The 'chat' command needs the dspy package. Install it with:\n"
              "    pip install dspy-ai\n"
              "You can still use the tools directly from Python, or via\n"
              "    python -m dspy_cp2k capabilities / demo", file=sys.stderr)
        return 2

    from .harness import build_agent

    lm_chain = _build_lm_chain(args)
    if not lm_chain:
        print("No model given. Pass an LLM, e.g.\n"
              "    --lm deepseek/deepseek-chat\n"
              "    --lm deepseek/deepseek-chat --fallback-lm openai/gpt-4o-mini\n"
              "(and export the matching API key, e.g. DEEPSEEK_API_KEY).",
              file=sys.stderr)
        return 2

    cfg = get_config()
    print(_BANNER)
    from .workspace import default_root
    print(f"  runs and edits are saved in: {default_root()}")
    here = os.path.realpath(os.getcwd())
    for place, what in ((sys.prefix, "the Python environment"),
                        (os.path.dirname(os.path.abspath(__file__)), "the package")):
        place = os.path.realpath(place)
        if here == place or here.startswith(place + os.sep):
            print(f"  !! you are inside {what} ({place}). Quit, cd to a folder "
                  "for your project, and start again there.")
    print(f"  Materials Project key: {'set' if cfg.mp_api_key else 'not set'}")
    print(f"  models : {lm_chain}   (tried left-to-right)")
    try:
        agent = build_agent(lm=lm_chain, max_iters=args.max_iters,
                            verbose=not args.quiet)
    except Exception as exc:  # noqa: BLE001
        print(f"Could not build the agent: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 1

    while True:
        try:
            request = input("\n" + style.paint("you >", "bold", "blue") + " ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not request:
            continue
        if request.lower() in ("quit", "exit", "q"):
            break
        if request.lower() in ("help", "?"):
            print(_BANNER)
            continue
        try:
            result = agent.run(request)
        except Exception as exc:  # noqa: BLE001
            print(f"[agent error] {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        answer = result.get("answer") if isinstance(result, dict) else result
        print("\n" + style.paint("agent >", "bold", "green"), answer)
    print("bye.")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dspy_cp2k")
    sub = parser.add_subparsers(dest="command", required=True)

    p_caps = sub.add_parser("capabilities", help="describe the toolkit")
    p_caps.set_defaults(func=_cmd_capabilities)

    p_demo = sub.add_parser("demo", help="end-to-end smoke test")
    p_demo.add_argument("--backend", default="mock",
                        choices=["mock", "xtb", "cp2k"])
    p_demo.add_argument("--sample", default="Si")
    p_demo.add_argument("--max-steps", type=int, default=20)
    p_demo.set_defaults(func=_cmd_demo)

    p_chat = sub.add_parser(
        "chat", help="interactive natural-language agent (needs dspy + an LLM)")
    p_chat.add_argument("--lm", default=None,
                        help="primary LLM, e.g. deepseek/deepseek-chat or a "
                             "comma-separated chain (default: $DSPY_CP2K_LM)")
    p_chat.add_argument("--fallback-lm", action="append", default=None,
                        metavar="MODEL",
                        help="fallback model tried if the primary fails; may be "
                             "repeated (default: $DSPY_CP2K_FALLBACK_LM)")
    p_chat.add_argument("--backend", default=None,
                        choices=["mock", "xtb", "cp2k"],
                        help="compute backend for calculations")
    p_chat.add_argument("--mp-api-key", default=None,
                        help="Materials Project API key (default: $MP_API_KEY)")
    p_chat.add_argument("--workdir", default=None,
                        help="scratch/work directory")
    p_chat.add_argument("--max-iters", type=int, default=80,
                        help="max ReAct tool-calling iterations per request")
    p_chat.add_argument("--quiet", action="store_true",
                        help="suppress agent diagnostics")
    p_chat.set_defaults(func=_cmd_chat)

    args = parser.parse_args(argv)
    # Default the chat LM(s) from the environment if not given on the CLI.
    if getattr(args, "command", None) == "chat":
        if not getattr(args, "lm", None):
            args.lm = os.environ.get("DSPY_CP2K_LM")
        if not getattr(args, "fallback_lm", None):
            env_fb = os.environ.get("DSPY_CP2K_FALLBACK_LM")
            if env_fb:
                from .harness import parse_lm_chain
                args.fallback_lm = parse_lm_chain(env_fb)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
