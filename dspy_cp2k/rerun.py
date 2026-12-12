"""A stand-alone script that repeats a calculation: ``run.py`` in each run folder.

The script calls the same :mod:`dspy_cp2k.calculations` function with the same
settings the agent's run used (:func:`run_kwargs` builds them for both), written
out as plain Python so they can be read and edited.
"""

from __future__ import annotations

import datetime
import pprint
from typing import Any, Dict

# Settings that point at the original run folder; the script sets its own.
_PATH_KEYS = ("workdir_root", "keep_scratch", "trajectory")


def run_kwargs(plan) -> Dict[str, Any]:
    """Keyword arguments for the task function, without any file locations."""
    kwargs = dict(plan.calc_kwargs, **plan.task_kwargs, backend=plan.backend,
                  charge=plan.settings["charge"],
                  multiplicity=plan.settings["multiplicity"])
    return {k: v for k, v in kwargs.items() if k not in _PATH_KEYS}


def _literal(value) -> str:
    """A Python literal for ``value``; CP2K snippets as readable text blocks."""
    if isinstance(value, str) and "\n" in value and '"""' not in value \
            and "\\" not in value:
        return '"""' + value + '"""'
    return repr(value)


def _settings_block(kwargs: Dict[str, Any]) -> str:
    lines = ["SETTINGS = {"]
    for key, value in kwargs.items():
        lines.append(f"    {key!r}: {_literal(value)},")
    lines.append("}")
    return "\n".join(lines)


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("dspy-cp2k")
    except Exception:  # noqa: BLE001
        return "unknown"


def script(plan) -> str:
    """The text of ``run.py`` for ``plan``."""
    kwargs = run_kwargs(plan)
    settings = _settings_block(kwargs)
    correction = plan.settings.get("charge correction")
    function = "run_neb" if plan.task == "neb" else plan.task
    call_args = "atoms, end" if plan.task == "neb" else "atoms"
    needs = ("CP2K: set CP2K_DATA_DIR to CP2K's data folder and DSPY_CP2K_BINARY to "
             "the CP2K command (e.g. cp2k or 'mpirun -np 4 cp2k.psmp')"
             if plan.backend in ("cp2k", "cp2k-tb") else
             "xtb on your PATH (or DSPY_CP2K_XTB_BINARY)" if plan.backend == "xtb"
             else "nothing else (mock backend: synthetic numbers)")
    lines = [
        "#!/usr/bin/env python3",
        f'"""Repeat this calculation: {plan.title or plan.task}',
        "",
        f"Plan {plan.id}, task {plan.task}, backend {plan.backend}.",
        f"Written by dspy_cp2k {_version()} on "
        f"{datetime.datetime.now().isoformat(timespec='seconds')}.",
        "",
        "Needs the dspy_cp2k package and " + needs + ".",
        "",
        "Usage:  python run.py [output folder]",
        "The output goes to a new folder (default: rerun_<date>_<time> next to this",
        "file); the original results here are left alone. Edit SETTINGS to change",
        "the calculation. plan.inp next to this file is the CP2K input these",
        "settings produce for the starting geometry.",
        '"""',
        "",
        "import datetime",
        "import json",
        "import sys",
        "from pathlib import Path",
        "",
        "from ase.io import read, write",
        "",
        "from dspy_cp2k import calculations",
        "",
        "HERE = Path(__file__).resolve().parent",
        "",
        settings,
        "",
        f"CHARGE_CORRECTION = {pprint.pformat(correction)}",
        "",
        "",
        "def main(out: Path) -> dict:",
        "    out.mkdir(parents=True, exist_ok=True)",
        '    atoms = read(HERE / "structure.traj")',
    ]
    if plan.task == "neb":
        lines.append('    end = read(HERE / "neb_end.traj")')
    lines += [
        "    kwargs = dict(SETTINGS)",
        '    if kwargs["backend"] != "mock":',
        "        # the engine's own files go here, and are kept",
        '        kwargs.update(workdir_root=str(out), keep_scratch=True)',
    ]
    if plan.task in ("optimize_geometry", "optimize_cell"):
        lines += ["    # every optimisation step, with its energy and forces",
                  '    kwargs["trajectory"] = str(out / "optimization.traj")']
    lines += [
        f"    result = calculations.{function}({call_args}, **kwargs)",
        "",
        '    if "positions" in result:',
        "        final = atoms.copy()",
        '        if "cell" in result:',
        '            final.set_cell(result["cell"])',
        '        final.set_positions(result["positions"])',
        '        write(out / "final.xyz", final)',
        '        write(out / "final.traj", final)',
        "    if CHARGE_CORRECTION:",
        "        from dspy_cp2k.charge_corrections import makov_payne",
        '        mp = makov_payne(SETTINGS["charge"], atoms.cell.array,',
        '                         CHARGE_CORRECTION["epsilon"])',
        '        for key in ("energy_eV", "energy_initial_eV", "energy_final_eV"):',
        "            if result.get(key) is not None:",
        '                result[key.replace("_eV", "_corrected_eV")] = (',
        '                    result[key] + mp["correction_eV"])',
        '        result["charge_correction"] = mp',
        '    (out / "result.json").write_text(json.dumps(result, indent=2, default=str))',
        "    return result",
        "",
        "",
        'if __name__ == "__main__":',
        "    stamp = datetime.datetime.now().strftime(\"%Y%m%d_%H%M%S\")",
        '    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / f"rerun_{stamp}"',
        "    result = main(out)",
        '    for key in ("converged", "steps", "energy_eV", "energy_final_eV",',
        '                "energy_corrected_eV", "energy_final_corrected_eV",',
        '                "fmax_eV_per_A", "barrier_eV"):',
        "        if key in result:",
        '            print(f"{key}: {result[key]}")',
        '    print(f"saved in: {out}")',
        "",
    ]
    return "\n".join(lines)
