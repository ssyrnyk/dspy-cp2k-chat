"""A conversational DSPy agent for CP2K.

The agent talks to the user, looks settings up in the CP2K documentation, argues
for its choices in a plan, and runs it once the user approves. Its tools live in
:mod:`dspy_cp2k.session`.

DSPy is an *optional* dependency. Importing this module never fails; the DSPy
symbols are resolved lazily inside :func:`build_agent` / :class:`CP2KAgent` so
that the calculator/tool layers remain usable standalone. If DSPy is missing we
raise a clear, actionable error only when you actually try to build an agent.

Typical use
-----------
>>> from dspy_cp2k.harness import CP2KAgent, build_agent
>>> agent = build_agent(lm="openai/gpt-4o-mini")   # or configure dspy yourself
>>> result = agent.run("Optimize the geometry of silicon and report the energy.")

The harness also ships :class:`ScriptedAgent`, a deterministic, dependency-free
stand-in that follows a fixed tool-call plan. It is useful for testing the
plumbing (and the tools) without an LLM.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from . import tools as _tools


# --------------------------------------------------------------------------- #
#  Provider / LM helpers (provider-agnostic, with fallback chains)
# --------------------------------------------------------------------------- #
# Known providers -> the env var DSPy/LiteLLM reads for the API key, and an
# optional base-URL env var. We don't require keys to be preset; we only *hint*
# when one is missing so the error is actionable. Any provider LiteLLM supports
# (openai, anthropic, deepseek, groq, together_ai, ollama, ...) just works via
# its "provider/model" string.
_PROVIDER_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "azure": "AZURE_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "groq": "GROQ_API_KEY",
    "together_ai": "TOGETHER_API_KEY",
    "together": "TOGETHER_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "cohere": "COHERE_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "google": "GOOGLE_API_KEY",
    "ollama": None,  # local, no key needed
}


def provider_of(model: str) -> str:
    """Return the provider prefix of a DSPy/LiteLLM model string.

    ``"deepseek/deepseek-chat"`` -> ``"deepseek"``; ``"gpt-4o-mini"`` ->
    ``"openai"`` (LiteLLM's default provider for bare model names).
    """
    model = (model or "").strip()
    if "/" in model:
        return model.split("/", 1)[0].lower()
    return "openai"


def key_env_for(model: str) -> Optional[str]:
    """Return the environment variable that should hold this model's API key."""
    return _PROVIDER_KEY_ENV.get(provider_of(model))


def missing_key_hint(model: str) -> Optional[str]:
    """Return a helpful hint if the model's provider key looks unset, else None."""
    env = key_env_for(model)
    if env and not os.environ.get(env):
        return (f"No {env} found for model '{model}'. Set it, e.g. "
                f"`export {env}=...`.")
    return None


def parse_lm_chain(spec: Any) -> List[str]:
    """Normalize an LM spec into an ordered list of model strings.

    Accepts:
      * a single model string: ``"deepseek/deepseek-chat"``
      * a comma-separated string: ``"deepseek/deepseek-chat,openai/gpt-4o-mini"``
      * a list/tuple of model strings
    Empty entries are dropped.
    """
    if spec is None:
        return []
    if isinstance(spec, (list, tuple)):
        out: List[str] = []
        for item in spec:
            out.extend(parse_lm_chain(item))
        return out
    if isinstance(spec, str):
        return [part.strip() for part in spec.split(",") if part.strip()]
    return [spec]  # non-string object (a pre-built dspy.LM) passes through


class FallbackLMError(RuntimeError):
    """Raised when every model in a fallback chain fails."""


class _LMChain:
    """Try a sequence of model strings in order, falling through on failure.

    DSPy's ReAct/Predict read the *global* LM (``dspy.settings.lm``). To support
    a fallback chain we keep the list of candidate ``dspy.LM`` objects and, when
    a call raises, reconfigure the global LM to the next candidate and retry the
    whole operation. This is simple and robust across DSPy versions.
    """

    def __init__(self, models: List[str], *, verbose: bool = True):
        self.models = list(models)
        self.verbose = verbose
        self._lms: Dict[str, Any] = {}
        self._index = 0

    def _lm(self, model: str):
        if model not in self._lms:
            dspy = _require_dspy()
            self._lms[model] = dspy.LM(model)
        return self._lms[model]

    @property
    def active_model(self) -> Optional[str]:
        return self.models[self._index] if self.models else None

    def activate(self, index: Optional[int] = None) -> Optional[str]:
        """Configure the global DSPy LM to the model at ``index`` (default: current)."""
        if not self.models:
            return None
        dspy = _require_dspy()
        if index is not None:
            self._index = index
        model = self.models[self._index]
        dspy.configure(lm=self._lm(model))
        return model

    def call_with_fallback(self, fn: Callable[[], Any]) -> Any:
        """Run ``fn()`` trying each model in order until one succeeds."""
        if not self.models:
            return fn()
        errors: List[str] = []
        start = self._index
        n = len(self.models)
        for offset in range(n):
            idx = (start + offset) % n
            model = self.activate(idx)
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{model}: {type(exc).__name__}: {exc}")
                if self.verbose:
                    hint = missing_key_hint(model or "")
                    print(f"[LM fallback] '{model}' failed "
                          f"({type(exc).__name__}: {exc})."
                          + (f" {hint}" if hint else ""))
                continue
        raise FallbackLMError(
            "All models in the fallback chain failed:\n  " + "\n  ".join(errors)
        )


# --------------------------------------------------------------------------- #
#  DSPy availability
# --------------------------------------------------------------------------- #
def dspy_available() -> bool:
    """Return True if the ``dspy`` package can be imported."""
    try:
        import dspy  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _require_dspy():
    try:
        import dspy
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "The dspy package is required to build an LLM agent. "
            "Install it with `pip install dspy-ai` (or `pip install dspy`). "
            "The calculator and tool layers work without dspy; use "
            "ScriptedAgent for a dependency-free harness."
        ) from exc
    return dspy


# --------------------------------------------------------------------------- #
#  Signature (declared lazily so importing this module never needs dspy)
# --------------------------------------------------------------------------- #
INSTRUCTIONS = """\
You are a computational chemist working with a user through CP2K. The user sets
up the geometry and the goal; you choose sensible settings, explain them, and run
the calculation once the user agrees.

Working method
1. Get the geometry from the user FIRST. Which species, site and termination
   are present is their decision, and the structure they give you is the
   answer: do not second-guess it or suggest adding atoms. Never invent
   coordinates. Build what they ask for with the structure tools yourself
   (build_slab, make_supercell, add_adsorbate when they name a site). Open
   edit_structure only when they want to move or add atoms by hand; it opens
   its own window, so do not call show_structure as well. If they want to do
   something by hand that ASE-GUI cannot do (cutting a surface, making a
   supercell), say so and offer the tool. Tell them the folder an edit or a run
   is saved in; the tools give it to you.
2. Understand the goal: geometry, energy or barrier, spectrum, band structure...
   Read the composition and electron count from the structure; an odd count
   means an open shell. Ask only what neither the structure nor the goal settles
   and what would change the method, such as a net charge or competing spin
   states. Decide and explain the rest.
3. Choose settings for THIS system and THIS goal. Search the documentation
   first; call list_element_options for every element and use its exact names.
   Think about: functional; valence and semicore electrons; basis size against
   cost; cutoff (judged by convergence of the energy); k-points against cell size;
   smearing for metals; spin state and open d or f shells; whether +U, a hybrid
   or spin-orbit coupling matters; electrostatics for slabs and charged cells
   (a dipole correction for an asymmetric slab; a charged slab needs an
   electrode countercharge; a charged bulk cell has a 1/L finite-size error,
   which Makov-Payne corrects to first order for a localised charge). CP2K's
   &EWALD section is for classical force fields and tight binding; in DFT the
   periodic Poisson solver does that job. Cheap settings are right for rough geometries
   and wrong for final energies. GTH potentials already contain scalar
   relativity. CP2K adds spin-orbit coupling after the SCF, so it does not
   change geometries or forces.
4. Call start_draft with the engine (backend) you think fits; the first card
   shows it to the user with your reason. If they want another engine, call
   start_draft again with it. Then go through the settings strictly one at a
   time with present_setting. For EACH setting, on your own initiative: search the docs,
   read the relevant page, decide, and present your value with a reason about
   this system and a sentence quoted from the page. Do not ask the user what
   they want; propose, and let them react. If the documentation does not settle
   it, say 'agent judgement' honestly. Do not list several settings in a chat
   message: the user must see each one by itself.
5. When the user replies instead of accepting, answer them or change the value,
   research again if needed, and present the same setting again. If they accept
   with a remark ("y, and ..."), the result gives it as user_also_said: act on
   it (present an earlier setting again if it asks for a change) and reply to
   it in 'answer' on your next card.
   Any number you derive yourself (a sum, ratio, percentage or comparison) must
   come from the calculate tool; do not do arithmetic in your head.
6. Once every setting is accepted call finish_draft, then run_plan; the user
   confirms once more. Then report the numbers with units, whether it CONVERGED,
   and any warnings.

Rules
- Every number you state about this system or its input must come from a tool
  result: the facts, preview_input, list_element_options or a page you read. If
  no tool can tell you, say "I don't know". Never estimate and present it as
  fact. The card tells the user which numbers you did not look up.
- The input is rendered from a template. Call preview_input before presenting
  scf and extra, and whenever the user asks what the input contains.
- Offer only alternatives that value_format allows.
- Energies from different settings must never be subtracted from each other.
  Use identical settings for everything that will be compared.
- Never present mock numbers as results. xtb is for isolated molecules only.
  For a slab or crystal too big for DFT on this machine (roughly over 100
  atoms), propose cp2k-tb (tight binding inside CP2K) and say it is for
  starting geometries, not final energies.
  With xtb, the CP2K pages do not apply: search with kind 'xtb' and cite
  'xtb:...' refs. Its settings come with passages of the xtb manual that you
  may quote directly.
- If something failed or did not converge, say so first.
- If a calculation is outside what these tools can do, say so.
"""


def _build_signature():
    dspy = _require_dspy()

    class Chat(dspy.Signature):
        task: str = dspy.InputField(desc="the user's message")
        answer: str = dspy.OutputField(desc="your reply to the user")

    return Chat.with_instructions(INSTRUCTIONS)


# --------------------------------------------------------------------------- #
#  Tool registry -> DSPy tools
# --------------------------------------------------------------------------- #
def build_dspy_tools(tool_functions: Optional[List[Callable]] = None) -> List[Any]:
    """Wrap the plain tool functions as ``dspy.Tool`` objects.

    Falls back to the raw callables (with their docstrings) if the installed
    dspy version exposes a different Tool constructor.
    """
    dspy = _require_dspy()
    funcs = tool_functions or _tools.get_tools()
    wrapped = []
    for fn in funcs:
        try:
            wrapped.append(dspy.Tool(fn))
        except Exception:  # noqa: BLE001
            # Older/newer dspy variants: try from a callable explicitly.
            try:
                wrapped.append(dspy.Tool(func=fn))
            except Exception:  # noqa: BLE001
                wrapped.append(fn)
    return wrapped


# --------------------------------------------------------------------------- #
#  The agent
# --------------------------------------------------------------------------- #
class CP2KAgent:
    """A conversational DSPy agent over a :class:`~dspy_cp2k.session.Session`.

    Parameters
    ----------
    lm:
        A configured DSPy LM, or a model string understood by ``dspy.LM``
        (e.g. ``"openai/gpt-4o-mini"``), or a fallback chain of such strings.
    max_iters:
        Maximum tool-calling turns per user message.
    verbose:
        Whether to echo diagnostics.
    session:
        Structures, plans and approval prompter. A new one by default.
    """

    def __init__(self, lm: Any = None, *, max_iters: int = 80, verbose: bool = True,
                 session: Any = None):
        from .session import Session

        dspy = _require_dspy()
        self.dspy = dspy
        self.max_iters = max_iters
        self.verbose = verbose

        # Build the fallback chain from the LM spec (single string, list, or a
        # pre-built LM object). If an object was passed, use it directly.
        self._chain: Optional[_LMChain] = None
        if lm is not None:
            if isinstance(lm, (str, list, tuple)):
                models = parse_lm_chain(lm)
                if models:
                    self._chain = _LMChain(models, verbose=self.verbose)
                    self._configure_first_available()
            else:
                dspy.configure(lm=lm)

        self.session = session or Session()
        self.tool_functions = self.session.tools()
        self.signature = _build_signature()
        self._react = dspy.ReAct(
            self.signature, tools=build_dspy_tools(self.tool_functions),
            max_iters=max_iters)
        # The whole conversation, including tool calls and their results.
        self.history = dspy.History(messages=[])

    # ------------------------------------------------------------------ #
    def _configure_first_available(self) -> Optional[str]:
        """Activate the first model in the chain whose provider key is present.

        Falls back to the first model if none of the keys look set (the call
        will then fail at request time, and ``run`` will try the rest).
        """
        if self._chain is None or not self._chain.models:
            return None
        for i, model in enumerate(self._chain.models):
            hint = missing_key_hint(model)
            if hint is None:
                try:
                    self._chain.activate(i)
                    return model
                except Exception as exc:  # noqa: BLE001
                    if self.verbose:
                        print(f"[CP2KAgent] Could not configure '{model}': {exc}")
        # No key detected for any provider; activate the first and warn.
        first = self._chain.models[0]
        hint = missing_key_hint(first)
        if hint and self.verbose:
            print(f"[CP2KAgent] {hint}")
        try:
            self._chain.activate(0)
        except Exception as exc:  # noqa: BLE001
            if self.verbose:
                print(f"[CP2KAgent] Could not configure '{first}': {exc}")
        return first

    @property
    def lms(self) -> List[str]:
        """The ordered fallback chain of model strings (empty if an object was used)."""
        return list(self._chain.models) if self._chain else []

    def reset(self) -> None:
        """Forget the conversation (structures and plans are kept)."""
        self.history = self.dspy.History(messages=[])

    def run(self, task: str) -> Dict:
        """Handle one user message; earlier messages are remembered.

        Returns ``{"task", "answer", "lm"}``. If the active model fails, the next
        one in the fallback chain continues from the same history, so finished
        tool calls (and calculations) are not repeated.
        """
        def call():
            out = self._react(task=task, history=self.history)
            self.history = out.history
            return out

        out = self._chain.call_with_fallback(call) if self._chain else call()
        return {"task": task, "answer": out.answer,
                "lm": self._chain.active_model if self._chain else "custom"}


# --------------------------------------------------------------------------- #
#  Dependency-free scripted harness (for testing the plumbing)
# --------------------------------------------------------------------------- #
@dataclass
class Step:
    """A single tool call in a scripted plan."""

    tool: str
    kwargs: Dict = field(default_factory=dict)


class ScriptedAgent:
    """Execute a fixed sequence of tool calls; no LLM required.

    Useful for unit-testing the tool plumbing and producing reproducible runs.

    >>> agent = ScriptedAgent()
    >>> out = agent.run([
    ...     Step("set_backend", {"backend": "mock"}),
    ...     Step("fetch_structure", {"query": "Si", "source": "sample"}),
    ... ])
    """

    def __init__(self, tool_functions: Optional[List[Callable]] = None):
        funcs = tool_functions or _tools.get_tools()
        self._by_name = {fn.__name__: fn for fn in funcs}

    def call(self, name: str, **kwargs) -> Dict:
        if name not in self._by_name:
            return {"ok": False, "error": f"unknown tool '{name}'"}
        return self._by_name[name](**kwargs)

    def run(self, steps: List[Step]) -> List[Dict]:
        results = []
        for step in steps:
            res = self.call(step.tool, **step.kwargs)
            results.append(res)
        return results


# --------------------------------------------------------------------------- #
#  Convenience factory
# --------------------------------------------------------------------------- #
def build_agent(lm: Any = None, **kwargs) -> CP2KAgent:
    """Build a :class:`CP2KAgent`.

    ``lm`` may be:

    * a model string, e.g. ``"deepseek/deepseek-chat"`` or
      ``"openai/gpt-4o-mini"`` (any provider LiteLLM supports),
    * a comma-separated fallback chain, e.g.
      ``"deepseek/deepseek-chat,openai/gpt-4o-mini"``, or
    * a list of model strings, tried in order until one works, or
    * a pre-configured ``dspy.LM`` object.

    Requires the ``dspy`` package. Provider API keys are read from the usual
    environment variables (``DEEPSEEK_API_KEY``, ``OPENAI_API_KEY``, ...).
    """
    return CP2KAgent(lm=lm, **kwargs)


def tool_manifest() -> str:
    """A JSON manifest of the tool surface, for prompts/logging."""
    return _tools.get_tools_json()
