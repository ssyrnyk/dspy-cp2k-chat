"""dspy_cp2k: an agent-toolkit for computational surface chemistry.

This package wraps a custom CP2K/ASE calculator (ported from the original
research ``CP2KD.py``) into a set of DSPy-friendly *tools* that an agent can
call to:

    1. fetch crystal structures from the Materials Project (or local files),
    2. optimize cell / geometry conditions,
    3. run a variety of cheap and expensive calculations (single points,
       geometry relaxation, cell relaxation, k-point / cutoff convergence,
       and nudged-elastic-band transition-state searches).

The design goal is that every user-facing tool is a plain, typed function
returning a JSON-serializable dict, so it can be handed directly to a DSPy
agent (``dspy.ReAct``) with no glue code.

Everything supports a "mock" backend so the whole agent can be developed and
tested without a real CP2K binary, a Materials Project API key, or HPC access.
"""

from .config import configure, get_config, Config
from .calculator import (
    CP2KCalculator,
    XTBCalculator,
    MockCalculator,
    CP2KSECTIONS,
    CalcResult,
    make_calculator,
)
from . import calculator
from . import config
from . import calculations
from . import structure_sources
from . import tools
from . import harness

__all__ = [
    # configuration
    "configure",
    "get_config",
    "Config",
    # calculators
    "CP2KCalculator",
    "XTBCalculator",
    "MockCalculator",
    "CP2KSECTIONS",
    "CalcResult",
    "make_calculator",
    # submodules
    "config",
    "calculator",
    "calculations",
    "structure_sources",
    "tools",
    "harness",
    # tool registry helpers
    "get_tool_list",
    "get_tool_specs",
]

__version__ = "0.1.0"


def get_tool_list():
    """Return the list of agent-facing tool callables."""
    return tools.get_tools()


def get_tool_specs():
    """Return lightweight specs (name + description) for the tool surface."""
    return tools.get_tool_specs()

