#!/usr/bin/env python3
"""Make the local xtb documentation the agent reads (``xtb:`` refs).

Two sources, both turned into plain text under ``dspy_cp2k/docs/xtb_manual/``:

* ``man_xtb.txt`` -- the man page of the *installed* xtb, so the command-line
  options match the program that actually runs.
* ``<page>.txt`` -- pages about the xtb program from the official documentation
  (https://github.com/grimme-lab/xtb_docs, CC BY-SA 4.0). Pages about other
  programs (CENSO, ENSO, QCxMS, CREST, ...) are left out.

The docs repository describes the newest xtb; where it disagrees with the man
page, the man page is right for the installed version. ``MANIFEST.json``
records the docs commit, the xtb version and the licence.

Usage
-----
    git clone --depth 1 https://github.com/grimme-lab/xtb_docs.git /some/dir
    python -m dspy_cp2k.fetch_xtb_docs /some/dir
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "docs" / "xtb_manual"
REPO_URL = "https://github.com/grimme-lab/xtb_docs"

# Pages about the xtb program itself.
PAGES = [
    "basics", "commandline", "setup", "sp", "geometry", "optimization",
    "properties", "gbsa", "xcontrol", "periodic_boundary_conditions", "hessian",
    "md", "mtd", "scan", "path", "gfnff", "ptb", "spgfn", "pcem", "oniom",
    "dipro", "xtb_info", "xtb_thermo", "xtb_ir", "xtb_topo", "versions",
]


def rst_to_text(rst: str) -> str:
    """Plain text from reStructuredText, keeping the words and code."""
    out = []
    for line in rst.splitlines():
        if re.match(r"\s*\.\. (_[^:]*:|\|.*\||image::|figure::|toctree::|"
                    r"contents::|tabs::|tab::|raw::)", line):
            continue
        if re.match(r"\s*:(maxdepth|caption|width|align|alt|scale|target):", line):
            continue
        line = re.sub(r"\\ :(?:sub|sup):`([^`]*)`(?:\\ )?", r"\1", line)
        line = re.sub(r":(?:ref|doc|numref):`([^`<]*?)\s*<[^>]*>`", r"\1", line)
        line = re.sub(r":(?:ref|doc|numref|math|code|kbd|file|cite|sub|sup):`([^`]*)`",
                      r"\1", line)
        line = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", line)
        line = re.sub(r"``([^`]*)``", r"\1", line)
        line = re.sub(r"\.\. (?:code-block|code)::\s*\S*", "CODE:", line)
        line = re.sub(r"\.\. (note|warning|important|tip|hint)::",
                      lambda m: m.group(1).upper() + ":", line)
        out.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def man_page(binary: str = "xtb") -> str:
    env = dict(os.environ, MANWIDTH="90", MAN_KEEP_FORMATTING="0")
    text = subprocess.run(["man", "-P", "cat", binary], capture_output=True,
                          text=True, env=env, check=True, timeout=60).stdout
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)  # terminal colours
    return re.sub(r".\x08", "", text)          # overstrike bold/underline


def xtb_version(binary: str = "xtb") -> str:
    out = subprocess.run([binary, "--version"], capture_output=True, text=True,
                         timeout=60).stdout
    m = re.search(r"xtb version (\S+)", out)
    return m.group(1) if m else "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("docs_repo", type=Path, help="a checkout of " + REPO_URL)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--xtb", default="xtb", help="xtb binary for the man page")
    args = ap.parse_args(argv)

    source = args.docs_repo / "source"
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    pages = {}
    for name in PAGES:
        rst = source / f"{name}.rst"
        if rst.exists():
            pages[f"{name}.txt"] = rst_to_text(rst.read_text(errors="replace"))
    for rst in sorted(source.glob("_posts/*/xtb-version-*.rst")):
        pages[f"releases/{rst.stem}.txt"] = rst_to_text(rst.read_text(errors="replace"))
    version = xtb_version(args.xtb)
    pages["man_xtb.txt"] = (f"# xtb man page (installed xtb {version})\n\n"
                            + man_page(args.xtb))
    for rel, text in pages.items():
        (args.out / rel).parent.mkdir(parents=True, exist_ok=True)
        (args.out / rel).write_text(text)
    shutil.copy(args.docs_repo / "LICENSE", args.out / "LICENSE")
    commit = subprocess.run(["git", "-C", str(args.docs_repo), "log", "-1",
                             "--format=%H %cs"], capture_output=True, text=True,
                            timeout=60).stdout.split()
    manifest = {
        "source": REPO_URL, "commit": commit[0] if commit else None,
        "commit_date": commit[1] if len(commit) > 1 else None,
        "licence": "CC BY-SA 4.0 (see LICENSE); text converted from reStructuredText",
        "man_page": f"from the installed xtb {version}",
        "fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pages": sorted(pages),
    }
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(pages)} pages to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
