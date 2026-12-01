#!/usr/bin/env python3
"""Download the CP2K manual into a local, offline, searchable plain-text corpus.

Why a local copy?
-----------------
An agent that picks calculation settings ("what CUTOFF for gold?") needs the
real documentation, not a recollection. Fetching it live fails on HPC compute
nodes (no outbound internet), is slow, and can silently change under you when
the docs are updated. A local snapshot is fast, deterministic, works offline,
and can be pinned to the CP2K release you actually run.

What it produces
----------------
    dspy_cp2k/docs/cp2k_manual/
      MANIFEST.json          # source URL, fetch time, page count, versions
      index.json             # [{title, path, url, section, chars}] for search
      <section>/<page>.txt   # one plain-text file per manual page

The plain-text files keep the heading/keyword structure (``&SECTION`` paths and
``Type:/Default:/Usage:`` blocks) so the agent can quote real keyword
documentation rather than a garbled HTML dump.

Usage
-----
    python -m dspy_cp2k.fetch_cp2k_docs                 # default: 'trunk'
    python -m dspy_cp2k.fetch_cp2k_docs --version 2024.1
    python -m dspy_cp2k.fetch_cp2k_docs --input-only    # skip prose guides
    python -m dspy_cp2k.fetch_cp2k_docs --offline-check # verify a local copy

Requires ``requests`` and ``beautifulsoup4`` (``pip install requests bs4``).
The downloader is polite: it sleeps between requests and identifies itself.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

BASE_BY_VERSION = "https://manual.cp2k.org/{version}/"
USER_AGENT = (
    "dspy_cp2k-docs-fetcher/1.0 (local documentation snapshot for an "
    "agent toolkit; https://manual.cp2k.org/)"
)

# Top-level sections of the manual we treat as prose "guides". These are the
# pages that actually explain *how to choose* settings (convergence, cutoff,
# k-points, NEB, geometry optimisation) and are therefore the most valuable to
# an agent.
GUIDE_PREFIXES = (
    "getting-started/", "methods/", "technologies/", "units.html",
    "acronyms.html", "versions.html",
)

# Curated pages that matter most for the tasks this toolkit performs. They are
# fetched first and marked `priority=True` in the index so that retrieval can
# prefer them when many pages match a query.
PRIORITY_PAGES = {
    "methods/dft/convergence.html",
    "methods/dft/cutoff.html",
    "methods/dft/k-points.html",
    "methods/dft/gpw.html",
    "methods/dft/gapw.html",
    "methods/dft/basis_sets.html",
    "methods/dft/pseudopotentials.html",
    "methods/optimization/geometry_and_cell_opt.html",
    "methods/optimization/nudged_elastic_band.html",
    "getting-started/first-calculation.html",
    "getting-started/troubleshooting.html",
}


# --------------------------------------------------------------------------- #
#  HTML -> plain text
# --------------------------------------------------------------------------- #
def html_to_text(html: str) -> Tuple[str, str]:
    """Convert a manual HTML page into (title, plain_text).

    Keeps the meaningful structure: heading text, keyword names, and the
    ``Type:``/``Default:``/``Usage:``/``Description:`` blocks that label every
    CP2K input keyword. Drops navigation, scripts and "Edit on GitHub" noise.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for junk in soup(["script", "style", "nav", "header", "footer", "form"]):
        junk.decompose()

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    main = (
        soup.find("article")
        or soup.find("div", {"class": "section"})
        or soup.find("div", {"role": "main"})
        or soup.find("body")
    )
    if main is None:
        return title, ""

    lines: List[str] = []
    for line in main.get_text("\n").splitlines():
        line = line.strip()
        if not line:
            continue
        # Drop the boilerplate / icon glyphs that surround every Sphinx page
        # (the link icon is a private-use codepoint, often rendered as 'ï').
        if line in {"Edit on GitHub", "Previous", "Next", "[", "]",
                    "\uf0c1", "\uf0c1 Edit on GitHub"}:
            continue
        if "Edit on GitHub" in line and len(line) < 30:
            continue
        lines.append(line)

    return title, "\n".join(lines)


# --------------------------------------------------------------------------- #
#  Link discovery
# --------------------------------------------------------------------------- #
def _get(session, url: str, *, timeout: int = 30) -> Optional[str]:
    """GET a URL, returning text or None on any failure (never raises).

    The manual is served as UTF-8 but without a charset in some responses, so
    ``resp.text`` guesses wrong and produces mojibake (e.g. ``â`` for an en
    dash). We decode the raw bytes as UTF-8 explicitly, falling back to the
    server-declared encoding only if that fails.
    """
    try:
        resp = session.get(url, timeout=timeout,
                           headers={"User-Agent": USER_AGENT})
        if resp.status_code != 200:
            return None
        ctype = resp.headers.get("Content-Type", "text/html")
        if "text/html" not in ctype:
            return None
        try:
            return resp.content.decode("utf-8")
        except UnicodeDecodeError:
            return resp.text
    except Exception:  # noqa: BLE001
        return None


def discover_pages(session, base: str, *, include_input: bool = True
                   ) -> Tuple[List[str], List[str]]:
    """Return (guide_paths, input_reference_paths) relative to ``base``."""
    index_html = _get(session, urljoin(base, "index.html"))
    if index_html is None:
        raise RuntimeError(f"Could not fetch {urljoin(base, 'index.html')}")

    from bs4 import BeautifulSoup

    soup = BeautifulSoup(index_html, "lxml")
    seen = set()
    guides: List[str] = []
    inputs: List[str] = []

    for a in soup.find_all("a", href=True):
        href = a["href"].split("#")[0]
        if not href.endswith(".html"):
            continue
        if urlparse(href).scheme or href.startswith(".."):
            continue
        if href in seen:
            continue
        seen.add(href)
        if href.startswith("CP2K_INPUT/"):
            if include_input:
                inputs.append(href)
        elif href.startswith(GUIDE_PREFIXES):
            guides.append(href)

    # Priority pages first, then alphabetical for deterministic output.
    guides.sort(key=lambda p: (p not in PRIORITY_PAGES, p))
    inputs.sort()
    return guides, inputs


def discover_input_tree(session, base: str, seed: str,
                        *, max_pages: int = 2000) -> List[str]:
    """Crawl the ``CP2K_INPUT`` section tree breadth-first to enumerate pages.

    The input reference is a deep tree; the index lists only the top levels, so
    we walk it rather than guessing file names.

    Link resolution: pages link to subsections with *relative* hrefs of several
    shapes -- ``MIXING.html`` (bare), ``SCF/MIXING.html`` (relative with a
    subdir), ``../QMMM/FORCE_MIXING.html`` (up-and-over), and fully qualified
    ``CP2K_INPUT/...`` paths. The only correct way to handle all of them is to
    resolve each href against the current page's URL and then normalise back to
    a path relative to ``base`` -- so we use ``urljoin`` + ``urlparse`` rather
    than string-matching on the raw href.
    """
    from bs4 import BeautifulSoup

    base_path = urlparse(base).path  # e.g. "/trunk/"

    def _to_rel(abs_url: str) -> Optional[str]:
        """Map an absolute URL to a CP2K_INPUT-relative path, or None."""
        p = urlparse(abs_url)
        if p.netloc != urlparse(base).netloc:
            return None
        path = p.path
        if not path.startswith(base_path):
            return None
        rel = path[len(base_path):]
        rel = rel.split("#")[0]
        if not rel.endswith(".html"):
            return None
        if not rel.startswith("CP2K_INPUT"):
            return None
        return rel

    seen = set()
    queue = [seed]
    found: List[str] = []
    while queue and len(found) < max_pages:
        path = queue.pop(0)
        if path in seen:
            continue
        seen.add(path)
        url = urljoin(base, path)
        html = _get(session, url)
        if html is None:
            continue
        found.append(path)
        soup = BeautifulSoup(html, "lxml")
        for a in soup.find_all("a", href=True):
            href = a["href"].split("#")[0]
            if not href or href.startswith(("http://", "https://", "mailto:")):
                continue
            nxt = _to_rel(urljoin(url, href))
            if nxt and nxt not in seen:
                queue.append(nxt)
    return found


# --------------------------------------------------------------------------- #
#  Main fetch
# --------------------------------------------------------------------------- #
def fetch_docs(
    out_dir: str,
    *,
    version: str = "trunk",
    include_input: bool = True,
    input_depth: Optional[int] = None,
    delay: float = 0.15,
    limit: Optional[int] = None,
    verbose: bool = True,
) -> Dict:
    """Download the manual to ``out_dir`` and write MANIFEST.json + index.json.

    Parameters
    ----------
    input_depth:
        If given, cap how deep into the ``CP2K_INPUT`` tree to crawl. ``None``
        fetches the whole reference (a few hundred pages, a few MB of text).
    limit:
        Hard cap on the number of pages fetched (for quick tests).
    """
    try:
        import requests
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "The docs fetcher needs `requests` and `beautifulsoup4`. "
            "Install with `pip install requests beautifulsoup4`."
        ) from exc

    base = BASE_BY_VERSION.format(version=version)
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    guides, index_inputs = discover_pages(session, base,
                                          include_input=include_input)
    pages: List[str] = list(guides)

    if include_input:
        # Crawl the input tree seeded from its root page.
        tree = discover_input_tree(session, base, "CP2K_INPUT.html")
        if input_depth is not None:
            tree = [p for p in tree if p.count("/") <= input_depth]
        pages.extend(tree)
        if verbose:
            print(f"  discovered {len(tree)} input-reference pages")

    if limit:
        pages = pages[:limit]

    index: List[Dict] = []
    failed: List[str] = []
    t0 = time.time()
    for i, rel in enumerate(pages, 1):
        url = urljoin(base, rel)
        html = _get(session, url)
        if html is None:
            failed.append(rel)
            continue
        title, text = html_to_text(html)
        if not text.strip():
            failed.append(rel)
            continue

        # Mirror the URL path under out_dir as a .txt file.
        rel_txt = rel[:-5] + ".txt" if rel.endswith(".html") else rel + ".txt"
        target = out / rel_txt
        target.parent.mkdir(parents=True, exist_ok=True)
        header = f"# {title or rel}\n# source: {url}\n\n"
        target.write_text(header + text)

        index.append({
            "title": title or rel,
            "path": rel_txt,
            "url": url,
            "section": rel.split("/", 1)[0],
            "chars": len(text),
            "priority": rel in PRIORITY_PAGES,
            "kind": "input_reference" if rel.startswith("CP2K_INPUT/")
                    else "guide",
        })
        if verbose and i % 25 == 0:
            print(f"  {i}/{len(pages)} pages ({time.time() - t0:.0f}s)")
        time.sleep(delay)

    manifest = {
        "source_base": base,
        "version": version,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "n_pages": len(index),
        "n_failed": len(failed),
        "failed": failed[:20],
        "include_input": include_input,
        "total_chars": sum(p["chars"] for p in index),
    }
    (out / "index.json").write_text(json.dumps(index, indent=2))
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))

    if verbose:
        print(f"  wrote {len(index)} pages to {out} "
              f"({manifest['total_chars']//1024} KB of text)")
        if failed:
            print(f"  {len(failed)} pages failed (see MANIFEST.json)")
    return manifest


def check_local(out_dir: str) -> Dict:
    """Verify a local snapshot exists and report its provenance."""
    out = Path(out_dir).expanduser()
    manifest = out / "MANIFEST.json"
    index = out / "index.json"
    if not manifest.exists() or not index.exists():
        return {"ok": False, "error": f"no snapshot found in {out}",
                "dir": str(out)}
    data = json.loads(manifest.read_text())
    pages = json.loads(index.read_text())
    return {"ok": True, "dir": str(out), "manifest": data,
            "n_indexed": len(pages)}


def default_out_dir() -> str:
    return str(Path(__file__).resolve().parent / "docs" / "cp2k_manual")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Download the CP2K manual into a local text corpus.")
    parser.add_argument("--out", default=None,
                        help=f"output directory (default: {default_out_dir()})")
    parser.add_argument("--version", default="trunk",
                        help="manual version, e.g. trunk or 2024.1")
    parser.add_argument("--input-only", action="store_true",
                        help="only the CP2K_INPUT keyword reference")
    parser.add_argument("--no-input", action="store_true",
                        help="only the prose guides (skip the keyword reference)")
    parser.add_argument("--input-depth", type=int, default=None,
                        help="cap the depth of the CP2K_INPUT crawl")
    parser.add_argument("--limit", type=int, default=None,
                        help="fetch at most N pages (for quick tests)")
    parser.add_argument("--delay", type=float, default=0.15,
                        help="seconds to sleep between requests")
    parser.add_argument("--offline-check", action="store_true",
                        help="just report on an existing local snapshot")
    args = parser.parse_args(argv)

    out = args.out or default_out_dir()

    if args.offline_check:
        info = check_local(out)
        print(json.dumps(info, indent=2))
        return 0 if info.get("ok") else 1

    if args.input_only and args.no_input:
        print("--input-only and --no-input are mutually exclusive")
        return 2

    include_input = not args.no_input
    manifest = fetch_docs(
        out, version=args.version, include_input=include_input,
        input_depth=args.input_depth, delay=args.delay, limit=args.limit,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
