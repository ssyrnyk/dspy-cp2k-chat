"""Human-in-the-loop approval gating.

Expensive calculations (CP2K DFT, long NEB runs) should not start without a
human having looked at the proposed structure/system first. This module
provides a small, testable approval layer:

* :class:`ApprovalPolicy` -- when approval is required (configurable by cost
  tier, estimated cost, and which tasks count as "expensive").
* :func:`request_approval` -- asks a :class:`Prompter` for a decision and
  returns a structured :class:`ApprovalDecision`.
* :class:`Prompter` -- interactive stdin prompt (the default).
* :class:`AutoApprover` -- approves everything (for tests / non-interactive).
* :class:`CallbackPrompter` -- delegates to a user-supplied function (e.g. a
  GUI dialog or a web form).

The design goal: an agent can call ``request_approval(...)`` and get back a
plain dict it can reason over, and the *policy* is data-driven so you can tune
how paranoid it is without touching the agent logic.

IMPORTANT: nothing here blocks when there is no TTY / user. If approval is
required but no interactive prompter is available, the decision is DENIED by
default (fail-safe), and the reason is recorded, so an unattended agent cannot
silently burn CPU time.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional


# Cost tiers, from cheapest to most expensive.
COST_TIERS = ["free", "cheap", "moderate", "expensive", "very_expensive"]

# Sensible defaults for which tasks are considered expensive.
DEFAULT_EXPENSIVE_TASKS = [
    "run_neb_transition_state",
    "run_optimize_cell",
    "run_converge_kpoints",
    "run_converge_cutoff",
]

# Default per-backend cost tier.
BACKEND_COST_TIER = {
    "mock": "free",
    "xtb": "cheap",
    "cp2k": "very_expensive",
}


@dataclass
class ApprovalPolicy:
    """Decide when human approval is required.

    Attributes
    ----------
    require_for_tasks:
        Task names that always need approval.
    require_for_backends:
        Backends that always need approval (e.g. ``["cp2k"]``).
    min_cost_tier:
        Require approval for any task whose backend cost tier is >= this.
    always_require:
        If True, require approval for *every* calculation (maximum caution).
    auto_approve:
        If True, never require approval (for trusted batch runs).
    """

    require_for_tasks: List[str] = field(default_factory=lambda: list(DEFAULT_EXPENSIVE_TASKS))
    require_for_backends: List[str] = field(default_factory=lambda: ["cp2k"])
    min_cost_tier: Optional[str] = None  # e.g. "expensive"
    always_require: bool = False
    auto_approve: bool = False

    def requires_approval(self, task: str, backend: Optional[str] = None,
                          n_atoms: Optional[int] = None) -> bool:
        if self.auto_approve:
            return False
        if self.always_require:
            return True
        if task in self.require_for_tasks:
            return True
        if backend and backend in self.require_for_backends:
            return True
        if self.min_cost_tier and backend:
            tier = BACKEND_COST_TIER.get(backend, "moderate")
            if _tier_index(tier) >= _tier_index(self.min_cost_tier):
                return True
        return False


def _tier_index(tier: str) -> int:
    try:
        return COST_TIERS.index(tier)
    except ValueError:
        return -1


@dataclass
class ApprovalDecision:
    decision: str  # "approved" | "denied" | "skipped"
    reason: str = ""
    approver: str = "unknown"
    edited_kwargs: Optional[Dict] = None

    @property
    def approved(self) -> bool:
        return self.decision == "approved"

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["approved"] = self.approved
        return d


class Prompter:
    """Base class for approval prompters."""

    name = "prompter"

    def ask(self, request: Dict) -> ApprovalDecision:  # pragma: no cover - abstract
        raise NotImplementedError


class CallbackPrompter(Prompter):
    """Delegate the decision to a user-supplied ``callback(request) -> decision``.

    The callback may return an :class:`ApprovalDecision`, a bool, or a dict.
    Useful for wiring a GUI dialog, a web form, or a test stub.
    """

    name = "callback"

    def __init__(self, callback: Callable[[Dict], object]):
        self._callback = callback

    def ask(self, request: Dict) -> ApprovalDecision:
        result = self._callback(request)
        if isinstance(result, ApprovalDecision):
            return result
        if isinstance(result, bool):
            return ApprovalDecision(
                decision="approved" if result else "denied",
                reason="callback boolean", approver=self.name,
            )
        if isinstance(result, dict):
            return ApprovalDecision(
                decision=result.get("decision", "denied"),
                reason=result.get("reason", ""),
                approver=result.get("approver", self.name),
                edited_kwargs=result.get("edited_kwargs"),
            )
        return ApprovalDecision(decision="denied", reason=f"unusable callback result: {result!r}",
                                approver=self.name)


class AutoApprover(Prompter):
    """Approve everything (tests, trusted batch runs)."""

    name = "auto_approver"

    def __init__(self, approve: bool = True, reason: str = ""):
        self._approve = approve
        self._reason = reason

    def ask(self, request: Dict) -> ApprovalDecision:
        return ApprovalDecision(
            decision="approved" if self._approve else "denied",
            reason=self._reason or ("auto-approved" if self._approve else "auto-denied"),
            approver=self.name,
        )


class InteractivePrompter(Prompter):
    """Prompt the human on stdin (the default for a real terminal).

    Shows a summary + optional visualization hint, then asks y/n.
    """

    name = "interactive"

    def __init__(self, show_structure: bool = True):
        self.show_structure = show_structure

    def ask(self, request: Dict) -> ApprovalDecision:
        if not _is_interactive():
            return ApprovalDecision(
                decision="denied",
                reason="no interactive TTY available; failing safe (deny)",
                approver=self.name,
            )
        from . import style
        print("\n" + style.paint("=" * 70, "yellow"))
        print(style.paint("APPROVAL REQUESTED", "bold", "yellow"))
        print(style.paint("=" * 70, "yellow"))
        print(f"  task      : {request.get('task')}")
        print(f"  backend   : {request.get('backend')}")
        print(f"  reason    : {request.get('reason')}")
        print(f"  est. cost : {request.get('cost_tier')}")
        if request.get("n_atoms"):
            print(f"  natoms    : {request.get('n_atoms')}")
        kwargs = request.get("kwargs") or {}
        if kwargs:
            print(f"  kwargs    : {_short(kwargs)}")
        vis = request.get("visualization")
        if vis:
            print(f"  shown via : {vis.get('backend')}  files={vis.get('files')}")
        from . import style
        if request.get("text"):
            print("-" * 70)
            print(style.plan(request["text"]))
        print("-" * 70)
        try:
            answer = input(style.prompt("Proceed? [y/N] ")).strip().lower()
        except EOFError:
            return ApprovalDecision(decision="denied", reason="no input (EOF)",
                                    approver=self.name)
        approved = answer in ("y", "yes")
        return ApprovalDecision(
            decision="approved" if approved else "denied",
            reason="human response",
            approver=self.name,
        )


def _short(obj: Dict) -> str:
    import json

    try:
        s = json.dumps({k: v for k, v in obj.items() if k != "structure"},
                       default=str)
    except Exception:  # noqa: BLE001
        s = str(obj)
    return s[:200] + ("..." if len(s) > 200 else "")


def _is_interactive() -> bool:
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except Exception:  # noqa: BLE001
        return False


def request_approval(
    request: Dict,
    *,
    prompter: Optional[Prompter] = None,
    policy: Optional[ApprovalPolicy] = None,
) -> ApprovalDecision:
    """Return an approval decision for the described calculation.

    Parameters
    ----------
    request:
        A dict describing the action, minimally ``{"task", "backend"}``. May
        also carry ``kwargs``, ``reason``, ``cost_tier``, ``n_atoms``,
        ``visualization`` and ``text``.
    prompter:
        How to ask. Defaults to :class:`InteractivePrompter` (which denies when
        there is no TTY).
    policy:
        When approval is required. If ``None``, approval is *always* requested.

    Returns
    -------
    ApprovalDecision
    """
    prompter = prompter or InteractivePrompter()
    if policy is not None and not policy.requires_approval(
        request.get("task", ""), request.get("backend"),
        request.get("n_atoms"),
    ):
        return ApprovalDecision(
            decision="approved",
            reason="policy did not require approval",
            approver="policy",
        )
    return prompter.ask(request)
