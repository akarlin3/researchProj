#!/usr/bin/env python3
"""Verify citation integrity and zero sibling overlap in Procrustes/paper/refs.bib and procrustes.tex."""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIB = HERE / "refs.bib"
TEX = HERE / "procrustes.tex"

DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
FORBIDDEN_TERMS = ("ivim", "gauge", "sextant", "lebihan", "casali", "osipi")


def parse_bib(text: str) -> dict[str, dict[str, str | None]]:
    entries: dict[str, dict[str, str | None]] = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,]+),", text):
        etype, key = m.group(1).lower(), m.group(2).strip()
        start = m.end()
        i = m.start(0) + text[m.start(0) :].index("{") + 1
        depth, j = 1, i
        while j < len(text) and depth:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        body = text[start : j - 1]
        dm = re.search(r"doi\s*=\s*[{\"]([^}\"]+)[}\"]", body, re.I)
        doi = dm.group(1).strip() if dm else None
        entries[key] = {"type": etype, "doi": doi}
    return entries


def main() -> int:
    if not BIB.exists() or not TEX.exists():
        print("Citation check failed: missing refs.bib or procrustes.tex", file=sys.stderr)
        return 1

    bib_txt = BIB.read_text()
    tex_txt = TEX.read_text()
    entries = parse_bib(bib_txt)

    fails: list[str] = []
    for term in FORBIDDEN_TERMS:
        if re.search(rf"\b{term}\b", bib_txt, re.I) or re.search(rf"\b{term}\b", tex_txt, re.I):
            fails.append(f"Forbidden sibling/domain overlap token found: {term!r}")

    for key, meta in sorted(entries.items()):
        if meta["doi"] is not None and not DOI_RE.match(meta["doi"]):
            fails.append(f"Malformed DOI on {key}: {meta['doi']!r}")

    used_groups = re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex_txt)
    used_keys = {k.strip() for grp in used_groups for k in grp.split(",") if k.strip()}
    undefined = sorted(used_keys - set(entries))
    if undefined:
        fails.append(f"Undefined citation keys in procrustes.tex: {undefined}")

    if fails:
        for f in fails:
            print(f"CITATION FAIL: {f}", file=sys.stderr)
        return 1

    print(f"CITATION GATE: PASS ({len(used_keys)}/{len(entries)} keys cited, all DOIs well-formed, zero sibling overlap)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
