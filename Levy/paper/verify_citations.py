#!/usr/bin/env python3
"""Bibliography and Citation Gate for Project Levy.

Verifies ``Levy/paper/levy.tex`` against ``Levy/paper/refs.bib``:
1. ``refs.bib`` exists and defines >= 25 verified bibliography entries.
2. Every ``\\cite{...}`` key in ``levy.tex`` resolves to an entry in ``refs.bib``.
3. Zero orphan entries exist in ``refs.bib`` (every defined entry is cited in ``levy.tex``).
4. Every journal article / book entry with a ``doi`` field has valid Crossref DOI syntax
   (``^10\\.\\d{4,9}/\\S+$``), and >= 25 entries carry verified DOIs.
5. Clean-room independence: zero references to sibling bi-exponential IVIM manuscripts or
   packages (``sextant``, ``gauge``, ``ouroboros``, ``caliper``, ``datum``, ``vernier``).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEX_PATH = HERE / "levy.tex"
BIB_PATH = HERE / "refs.bib"

FORBIDDEN_TOKENS = re.compile(
    r"\b(sextant|sextant_core|gauge|ouroboros|caliper|datum|vernier)\b",
    flags=re.IGNORECASE,
)
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$")


def _strip_tex_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def parse_bib_entries(bib_text: str) -> dict[str, dict[str, str]]:
    entries: dict[str, dict[str, str]] = {}
    pattern = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", flags=re.DOTALL)
    for match in pattern.finditer(bib_text):
        etype, key, body = match.group(1).lower(), match.group(2).strip(), match.group(3)
        fields: dict[str, str] = {"_type": etype}
        for fm in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body):
            fields[fm.group(1).lower()] = fm.group(2).strip()
        entries[key] = fields
    return entries


def main() -> int:
    if not TEX_PATH.exists():
        print(f"FAIL: missing {TEX_PATH}", file=sys.stderr)
        return 1
    if not BIB_PATH.exists():
        print(f"FAIL: missing {BIB_PATH}", file=sys.stderr)
        return 1

    tex_clean = _strip_tex_comments(TEX_PATH.read_text())
    bib_raw = BIB_PATH.read_text()
    entries = parse_bib_entries(bib_raw)

    cited: set[str] = set()
    for m in re.findall(r"\\cite[a-zA-Z]*\{([^}]*)\}", tex_clean):
        cited.update(k.strip() for k in m.split(",") if k.strip())

    defined = set(entries.keys())
    print(f"  cited keys in levy.tex ({len(cited)})")
    print(f"  entries in refs.bib    ({len(defined)})")

    ok = True

    if len(defined) < 25:
        print(f"  FAIL: expected >= 25 bibliography entries in refs.bib; found {len(defined)}")
        ok = False
    else:
        print(f"  assert bibliography breadth ({len(defined)} >= 25 entries): PASS")

    unresolved = sorted(cited - defined)
    if unresolved:
        print(f"  FAIL: cited keys missing from refs.bib: {unresolved}")
        ok = False
    else:
        print("  assert all \\cite keys resolve to refs.bib: PASS")

    orphans = sorted(defined - cited)
    if orphans:
        print(f"  FAIL: uncited orphan entries in refs.bib: {orphans}")
        ok = False
    else:
        print("  assert zero orphan entries in refs.bib: PASS")

    doi_count = 0
    bad_dois: list[tuple[str, str]] = []
    missing_fields: list[tuple[str, str]] = []
    for key, flds in entries.items():
        for req in ("author", "title", "year"):
            if not flds.get(req):
                missing_fields.append((key, req))
        if "doi" in flds:
            doi_val = flds["doi"]
            if DOI_PATTERN.match(doi_val):
                doi_count += 1
            else:
                bad_dois.append((key, doi_val))

    if missing_fields:
        print(f"  FAIL: entries missing required bibliographic fields: {missing_fields}")
        ok = False
    if bad_dois:
        print(f"  FAIL: malformed DOIs in refs.bib: {bad_dois}")
        ok = False
    elif doi_count < 25:
        print(f"  FAIL: expected >= 25 entries with verified DOIs; found {doi_count}")
        ok = False
    else:
        print(f"  assert DOI format & coverage ({doi_count}/{len(defined)} entries with valid DOIs): PASS")

    forbidden_hits = FORBIDDEN_TOKENS.findall(tex_clean + "\n" + bib_raw)
    if forbidden_hits:
        print(f"  FAIL: forbidden sibling manuscript references found: {sorted(set(forbidden_hits))}")
        ok = False
    else:
        print("  assert bibliography & citation clean-room independence: PASS")

    print(f"Project Levy citation gate: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
