"""Searchable CP2K documentation for the agent.

Two sources, addressed by a ``ref`` string the agent can cite:

* ``input:FORCE_EVAL/DFT/SCF/SMEAR`` -- the input reference, exported by the
  *installed* CP2K (``cp2k --xml``), so it is complete and matches the version
  that will run. A trailing keyword name is allowed.
* ``guide:methods/dft/cutoff.txt`` -- prose guides from the bundled manual
  snapshot (see :mod:`dspy_cp2k.fetch_cp2k_docs`).
* ``xtb:man_xtb.txt``, ``xtb:sp.txt`` -- the xtb program: the installed
  version's man page and the official xtb docs (see
  :mod:`dspy_cp2k.fetch_xtb_docs`). These describe the standalone xtb, not the
  xTB inside CP2K.
"""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import get_config

MANUAL_DIR = Path(__file__).resolve().parent / "docs" / "cp2k_manual"
XTB_DIR = Path(__file__).resolve().parent / "docs" / "xtb_manual"
_CHUNK = 1800


def _tokens(text: str) -> List[str]:
    out = []
    for word in re.findall(r"[A-Za-z][A-Za-z0-9+]*(?:[_\-][A-Za-z0-9]+)*|\d+", text):
        word = word.lower()
        out.append(word)
        parts = re.split(r"[_\-]", word)
        if len(parts) > 1:
            out.extend(parts)
    return out


def _title(text: str) -> str:
    """First line with words in it (skips RST over/underlines)."""
    for line in text.splitlines():
        line = line.strip().lstrip("# ")
        if re.search(r"[A-Za-z]", line):
            return line
    return ""


class _Section:
    """One input section: its own text and its subsections."""

    def __init__(self, path: str, element):
        self.path = path
        self.description = (element.findtext("DESCRIPTION") or "").strip()
        self.subsections = sorted(
            n for n in (s.findtext("NAME") for s in element.findall("SECTION")) if n)
        self.keywords: Dict[str, str] = {}
        tags = ("SECTION_PARAMETERS", "DEFAULT_KEYWORD", "KEYWORD")
        for tag in tags:
            for kw in element.findall(tag):
                names = [n.text for n in kw.findall("NAME") if n.text]
                if names and not names[0].startswith("__"):
                    self.keywords[names[0]] = self._keyword_text(kw, names)

    @staticmethod
    def _keyword_text(kw, names) -> str:
        lines = [names[0] + (f" (aliases: {', '.join(names[1:])})" if names[1:] else "")]
        if kw.findtext("DEFAULT_VALUE") is not None:
            lines.append(f"  default: {kw.findtext('DEFAULT_VALUE')}")
        if kw.findtext("DEFAULT_UNIT"):
            lines.append(f"  unit: {kw.findtext('DEFAULT_UNIT')}")
        if kw.findtext("DESCRIPTION"):
            lines.append("  " + " ".join(kw.findtext("DESCRIPTION").split()))
        for item in kw.iter("ITEM"):
            desc = " ".join((item.findtext("DESCRIPTION") or "").split())
            lines.append(f"    {item.findtext('NAME')}: {desc}")
        return "\n".join(lines)

    def text(self) -> str:
        out = [f"&{self.path}", self.description]
        if self.subsections:
            out.append("Subsections: " + ", ".join(self.subsections))
        out += self.keywords.values()
        return "\n".join(out)


class Docs:
    """Search and read the documentation. Build through :func:`get_docs`."""

    def __init__(self, manual_dir: Optional[Path] = MANUAL_DIR,
                 xml_path: Optional[Path] = None,
                 xtb_dir: Optional[Path] = XTB_DIR):
        self.version: Optional[str] = None
        self.sections: Dict[str, _Section] = {}
        self.guides: Dict[str, str] = {}
        if xml_path is not None:
            root = ET.parse(str(xml_path)).getroot()
            self.version = root.findtext("CP2K_VERSION")
            self._walk(root, "")
        if manual_dir is not None and Path(manual_dir).is_dir():
            for page in sorted(Path(manual_dir).rglob("*.txt")):
                rel = page.relative_to(manual_dir).as_posix()
                if not rel.startswith("CP2K_INPUT"):
                    self.guides[rel] = page.read_text(errors="replace")
        self.xtb: Dict[str, str] = {}
        if xtb_dir is not None and Path(xtb_dir).is_dir():
            for page in sorted(Path(xtb_dir).rglob("*.txt")):
                self.xtb[page.relative_to(xtb_dir).as_posix()] = page.read_text(
                    errors="replace")
        self._build_index()

    def _walk(self, element, prefix: str) -> None:
        for child in element.findall("SECTION"):
            name = child.findtext("NAME")
            if not name:
                continue
            path = f"{prefix}/{name}" if prefix else name
            self.sections[path] = _Section(path, child)
            self._walk(child, path)

    # ------------------------------------------------------------------ #
    def _build_index(self) -> None:
        self._entries: List[Tuple[str, str, int]] = []  # (ref, title, offset)
        texts: List[str] = []
        for path, sec in self.sections.items():
            # Output-control sections are thousands of near-duplicates.
            if re.search(r"/(PRINT|EACH)(/|$)", path) or path.endswith("/PRINT"):
                continue
            self._entries.append((f"input:{path}", path, 0))
            name = path.rsplit("/", 1)[-1]
            texts.append(f"{path} {name} {name} {sec.text()[:4000]}")
        pages = [("guide", rel, text) for rel, text in self.guides.items()]
        pages += [("xtb", rel, text) for rel, text in self.xtb.items()]
        for kind, rel, text in pages:
            title = _title(text) or rel
            if kind == "xtb":
                title = "xtb: " + title
            for start in range(0, max(len(text), 1), _CHUNK):
                self._entries.append((f"{kind}:{rel}", title, start))
                texts.append(title + " " + text[start:start + _CHUNK + 200])
        self._tf = [Counter(_tokens(t)) for t in texts]
        self._len = [sum(c.values()) for c in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 1.0
        self._df: Counter = Counter()
        for c in self._tf:
            self._df.update(c.keys())

    def search(self, query: str, limit: int = 6, kind: Optional[str] = None
               ) -> List[Dict]:
        """BM25 search; one hit per page. ``kind`` is 'guide', 'input' or 'xtb'."""
        words = set(_tokens(query))
        n = len(self._tf)
        scored = []
        for i, tf in enumerate(self._tf):
            ref, _, _ = self._entries[i]
            if kind and not ref.startswith(kind + ":"):
                continue
            score = 0.0
            for w in words:
                if w in tf:
                    idf = math.log(1 + (n - self._df[w] + 0.5) / (self._df[w] + 0.5))
                    f = tf[w]
                    score += idf * f * 2.2 / (
                        f + 1.2 * (0.25 + 0.75 * self._len[i] / self._avg))
            if score > 0:
                # Prefer the general section over deep specialised copies.
                if ref.startswith("input:"):
                    score /= 1 + 0.06 * ref.count("/")
                scored.append((score, i))
        scored.sort(reverse=True)
        hits, seen = [], set()
        for score, i in scored:
            ref, title, offset = self._entries[i]
            if ref in seen:
                continue
            seen.add(ref)
            hits.append({"ref": ref, "title": title, "offset": offset,
                         "snippet": self._snippet(ref, offset, words)})
            if len(hits) >= limit:
                break
        return hits

    def _full_text(self, ref: str) -> Optional[str]:
        kind, _, path = ref.partition(":")
        if kind == "guide":
            return self.guides.get(path)
        if kind == "xtb":
            return self.xtb.get(path)
        if kind != "input":
            return None
        path = path.strip("/").replace("CP2K_INPUT/", "").upper()
        if path in self.sections:
            return self.sections[path].text()
        parent, _, last = path.rpartition("/")
        sec = self.sections.get(parent)
        if sec and last in sec.keywords:
            return f"&{parent}\n{sec.keywords[last]}"
        return None

    def _snippet(self, ref: str, offset: int, words) -> str:
        text = (self._full_text(ref) or "")[offset:offset + _CHUNK]
        best = max(text.splitlines() or [""],
                   key=lambda ln: (len(words & set(_tokens(ln))), -len(ln)))
        return best.strip()[:300]

    def exists(self, ref: str) -> bool:
        return self._full_text(ref) is not None

    def contains(self, ref: str, quote: str) -> bool:
        """Whether ``quote`` occurs in the page, ignoring case and whitespace."""
        text = self._full_text(ref) or ""
        # The manual snapshot breaks lines around links, even before commas.
        squash = lambda s: "".join(s.lower().split())  # noqa: E731
        return bool(quote.strip()) and squash(quote) in squash(text)

    def read(self, ref: str, offset: int = 0, find: str = "",
             max_chars: int = 4000) -> Optional[Dict]:
        """Return part of a page; ``find`` jumps to the first match."""
        text = self._full_text(ref)
        if text is None:
            return None
        if find:
            pos = text.lower().find(find.lower(), offset)
            if pos < 0:
                return {"ref": ref, "text": "", "total_chars": len(text),
                        "note": f"'{find}' does not occur in this page"}
            offset = max(0, pos - 200)
        part = text[offset:offset + max_chars]
        end = offset + len(part)
        return {"ref": ref, "text": part, "total_chars": len(text),
                "next_offset": end if end < len(text) else None}


@lru_cache(maxsize=4)
def _load(command: Tuple[str, ...]) -> Docs:
    with tempfile.TemporaryDirectory(prefix="cp2k_xml_") as tmp:
        xml: Optional[Path] = None
        try:
            subprocess.run([*command, "--xml"], cwd=tmp, timeout=120,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            candidate = Path(tmp) / "cp2k_input.xml"
            xml = candidate if candidate.exists() else None
        except (OSError, subprocess.TimeoutExpired):
            pass
        return Docs(xml_path=xml)


def get_docs() -> Docs:
    """Documentation for the configured CP2K (cached per command)."""
    return _load(tuple(get_config().cp2k_command()))
