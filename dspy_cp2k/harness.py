"""A DSPy agent harness wired to the dspy_cp2k tool surface.

This module defines the *agent*: a ReAct-style loop that can take a natural
language task ("fetch GaN from the Materials Project, converge the k-points,
then relax the geometry") and drive the tools in :mod:`dspy_cp2k.tools` to
accomplish it.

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
#  Signatures (declared lazily so importing this module never needs dspy)
# --------------------------------------------------------------------------- #
def _build_signatures():
    """Construct the DSPy Signatures for planning and answering."""
    dspy = _require_dspy()

    class PlanCalculation(dspy.Signature):
        """You are a computational materials-chemistry agent. You have tools to
        fetch structures (Materials Project / files / samples), build molecules
        from SMILES, build surfaces/slabs, make supercells, set periodicity,
        summarize structures, and run calculations (single point, geometry
        optimization, cell optimization, k-point convergence, cutoff
        convergence, and NEB transition-state searches).

        Geometry-building tools:
        - build_surface(query, miller_indices=...) fetches a bulk and cuts a
          slab (vacuum along the normal). e.g. for a wurtzite m-plane slab use
          build_surface("GaN", source="materials_project", miller_indices=[1,0,0]).
        - make_supercell(structure, scaling=[nx,ny,nz]) just scales the cell by
          an integer vector (a 2x2x1 supercell is scaling=[2,2,1]).
        - set_pbc(structure, pbc=[True,True,False], vacuum=10) sets per-axis
          periodicity and adds vacuum; use it for a slab that should be periodic
          in x,y only. Run geometry optimization with the cell fixed afterwards.

        Decide the next action toward the user's goal. Prefer cheap backends
        ('mock', then 'xtb') for exploratory work and reserve 'cp2k' for final
        production results. Always inspect tool outputs and adapt.

        NEB endpoint handling -- IMPORTANT:
        - Never fabricate or auto-generate reaction endpoints. Instead, ASK the
          user to supply the starting structure (or fetch/build one they name),
          then let them define the reactant and product by hand using the
          interactive tools review_structure / prepare_neb_endpoints. These open
          ASE-GUI and require a human at the screen.
        - The workflow is: get a start structure -> review_structure (user makes
          the reactant) -> prepare_neb_endpoints to relax both endpoints and
          propose a path -> show the relaxed endpoints and ASK the user to
          confirm (or redo with new guesses) -> run_neb_transition_state.
        - Do not try to guess whether the two endpoints are "different enough";
          present them to the user and let them decide.
        """

        task: str = dspy.InputField(desc="the user's overall objective")
        context: str = dspy.InputField(
            desc="a summary of the tool calls and observations so far", default=""
        )
        next_action: str = dspy.OutputField(
            desc="a short description of the next step to take"
        )

    class FinalAnswer(dspy.Signature):
        """Produce the final answer to the user's task, grounded in the tool
        observations. Report concrete numbers and note any caveats (e.g. "
        mock backend used")."""

        task: str = dspy.InputField()
        observations: str = dspy.InputField(desc="everything the tools returned")
        answer: str = dspy.OutputField(desc="a clear, self-contained answer")

    return PlanCalculation, FinalAnswer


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
@dataclass
class AgentConfig:
    """Knobs for the LLM agent."""

    max_iters: int = 12
    verbose: bool = True
    tool_functions: Optional[List[Callable]] = None
    lm: Any = None  # a dspy LM instance or a model string


class CP2KAgent:
    """A ReAct-style DSPy agent over the dspy_cp2k tools.

    Parameters
    ----------
    lm:
        A configured DSPy LM, or a model string understood by ``dspy.LM``
        (e.g. ``"openai/gpt-4o-mini"``). If provided and dspy is installed,
        the global LM is configured accordingly.
    max_iters:
        Maximum ReAct iterations.
    verbose:
        Whether to echo intermediate steps.
    """

    def __init__(self, lm: Any = None, *, max_iters: int = 12, verbose: bool = True):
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
                # A pre-built dspy LM: configure it directly, no fallback chain.
                try:
                    dspy.configure(lm=lm)
                except Exception as exc:  # noqa: BLE001
                    if self.verbose:
                        print(f"[CP2KAgent] Could not configure LM object: {exc}")

        self.tool_functions = _tools.get_tools()
        self.dspy_tools = build_dspy_tools(self.tool_functions)
        PlanCalculation, FinalAnswer = _build_signatures()
        self.plan_signature = PlanCalculation
        self.final_signature = FinalAnswer

        # A ReAct module handles the tool-calling loop for us when available.
        self._react = self._try_build_react()
        self._final = dspy.Predict(FinalAnswer)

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

    def _try_build_react(self):
        try:
            return self.dspy.ReAct(
                self.plan_signature, tools=self.dspy_tools, max_iters=self.max_iters
            )
        except Exception as exc:  # noqa: BLE001
            if self.verbose:
                print(f"[CP2KAgent] ReAct unavailable ({exc}); using manual loop.")

            class _ManualReact:
                def __init__(self, agent):
                    self.agent = agent

                def __call__(self, task):
                    return self.agent._manual_loop(task)

            return _ManualReact(self)

    # ------------------------------------------------------------------ #
    def _with_fallback(self, fn: Callable[[], Any]) -> Any:
        """Run ``fn`` through the LM fallback chain (or directly if no chain)."""
        if self._chain is not None:
            return self._chain.call_with_fallback(fn)
        return fn()

    def run(self, task: str) -> Dict:
        """Run the agent on a natural-language task and return a result dict.

        Returns ``{"task", "answer", "observations", "trajectory", "lm"}``.
        If a fallback chain is configured and the active model fails, the next
        model is tried automatically.
        """
        observations: List[str] = []
        trajectory: List[Any] = []

        def _react_call():
            # ReAct (or the manual fallback) selects and executes tools.
            try:
                out = self._react(task=task)
            except TypeError:
                # Some signatures need positional invocation.
                out = self._react(task)
            return getattr(out, "answer", str(out))

        react_text = self._with_fallback(_react_call)
        observations.append(react_text)

        def _final_call():
            return self._final(task=task, observations="\n".join(observations))

        final = self._with_fallback(_final_call)
        answer = getattr(final, "answer", str(final))

        return {
            "task": task,
            "answer": answer,
            "observations": observations,
            "trajectory": trajectory,
            "lm": self._chain.active_model if self._chain else "custom",
        }

    def _manual_loop(self, task: str) -> str:
        """A minimal manual tool-calling loop (fallback / reference impl).

        This does not use an LLM in the absence of a configured LM; it simply
        returns guidance. When an LM is configured, callers should prefer the
        ReAct module.
        """
        return (
            "No ReAct module available. Available tools: "
            + ", ".join(fn.__name__ for fn in self.tool_functions)
        )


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
