#!/usr/bin/env python3
"""Check C provenance bookkeeping for the Rust port (see REFACTOR_PLAN.md).

1. Every `rust` name in ccc_mapping.toml must still exist as a Rust fn, and
   every `other` (C) name must exist in hmmer/src or hmmer/easel.
2. Every function in library modules (src/, excluding src/subcmd and
   src/main.rs and test modules) should carry a `/// C:` provenance line in
   its doc comment. Functions whose docs cite C in an older free-form way
   ("Port of `p7_...`", "Counterpart to C's ...") are reported as legacy.

Usage:
  scripts/check_provenance.py            # report only, exit 0
  scripts/check_provenance.py --strict   # exit 1 on any problem
  scripts/check_provenance.py --list FILE  # list functions lacking `/// C:`
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
C_DIRS = [ROOT / "hmmer" / "src", ROOT / "hmmer" / "easel"]

FN_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:unsafe\s+)?(?:extern\s+\"C\"\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)")
PROVENANCE_RE = re.compile(r"^\s*///\s*C:\s*\S")
LEGACY_RE = re.compile(
    r"(\bC\b|Easel|HMMER's|\bp7_[A-Za-z]|\besl_[a-z]|\.c[`:)])", re.IGNORECASE
)


def library_files():
    for path in sorted(SRC.rglob("*.rs")):
        rel = path.relative_to(SRC).as_posix()
        if rel.startswith("subcmd/") or rel == "main.rs":
            continue
        yield path


def strip_tests(lines):
    """Drop `#[cfg(test)]` modules at top level (the usual layout here)."""
    for i, line in enumerate(lines):
        if line.startswith("#[cfg(test)]"):
            return lines[:i]
    return lines


def rust_fn_index():
    """Map fn name -> set of file paths (relative to src/) defining it."""
    index = {}
    for path in SRC.rglob("*.rs"):
        rel = path.relative_to(SRC).as_posix()
        for line in path.read_text(errors="replace").splitlines():
            m = FN_RE.match(line)
            if m:
                index.setdefault(m.group(1), set()).add(rel)
    return index


def mapping_entry_exists(entry, index):
    """Honour `Type::method` names and the optional `rust_path` suffix."""
    name = entry.get("rust", "").rsplit("::", 1)[-1]
    files = index.get(name, set())
    suffix = entry.get("rust_path")
    if suffix:
        return any(f == suffix or f.endswith("/" + suffix) for f in files)
    return bool(files)


def c_identifiers():
    ids = set()
    ident = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    for d in C_DIRS:
        if not d.is_dir():
            continue
        for path in d.rglob("*.[ch]"):
            for m in ident.finditer(path.read_text(errors="replace")):
                ids.add(m.group(1))
    return ids


def parse_mapping():
    entries = []
    cur = {}
    path = ROOT / "ccc_mapping.toml"
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line == "[[entries]]":
            if cur:
                entries.append(cur)
            cur = {}
        elif "=" in line:
            key, val = (s.strip() for s in line.split("=", 1))
            cur[key] = val.strip('"')
    if cur:
        entries.append(cur)
    return entries


def doc_block(lines, idx):
    """Doc-comment lines directly above line idx (skipping attributes)."""
    out = []
    j = idx - 1
    while j >= 0:
        s = lines[j].strip()
        if s.startswith("#[") or s.startswith("#!["):
            j -= 1
            continue
        if s.startswith("///"):
            out.append(lines[j])
            j -= 1
            continue
        break
    return list(reversed(out))


def scan_library():
    """Yield (file, fn_name, status) with status in {ok, legacy, missing}."""
    for path in library_files():
        lines = strip_tests(path.read_text(errors="replace").splitlines())
        for i, line in enumerate(lines):
            m = FN_RE.match(line)
            if not m:
                continue
            docs = doc_block(lines, i)
            if any(PROVENANCE_RE.match(d) for d in docs):
                status = "ok"
            elif any(LEGACY_RE.search(d) for d in docs):
                status = "legacy"
            else:
                status = "missing"
            yield path.relative_to(ROOT).as_posix(), m.group(1), status


def main(argv):
    strict = "--strict" in argv
    list_file = None
    if "--list" in argv:
        list_file = argv[argv.index("--list") + 1]

    problems = 0

    # 1. mapping file
    rust_index = rust_fn_index()
    c_names = c_identifiers()
    entries = parse_mapping()
    missing_rust = [e for e in entries if not mapping_entry_exists(e, rust_index)]
    missing_c = [e for e in entries if c_names and e.get("other") not in c_names]
    print(f"ccc_mapping.toml: {len(entries)} entries")
    for e in missing_rust:
        print(f"  missing Rust fn: {e.get('rust')} (C {e.get('other')})")
    for e in missing_c:
        print(f"  missing C fn:    {e.get('other')} (Rust {e.get('rust')})")
    problems += len(missing_rust) + len(missing_c)

    # 2. provenance lines
    per_file = {}
    for rel, name, status in scan_library():
        per_file.setdefault(rel, {"ok": 0, "legacy": 0, "missing": 0, "fns": []})
        per_file[rel][status] += 1
        per_file[rel]["fns"].append((name, status))
    tot = {k: sum(v[k] for v in per_file.values()) for k in ("ok", "legacy", "missing")}
    print(
        f"library fns: {sum(tot.values())} total, {tot['ok']} with `/// C:`, "
        f"{tot['legacy']} legacy C citation, {tot['missing']} without"
    )
    if list_file:
        for name, status in per_file.get(list_file, {}).get("fns", []):
            if status != "ok":
                print(f"  {status:7} {name}")
    else:
        worst = sorted(per_file.items(), key=lambda kv: -(kv[1]["missing"] + kv[1]["legacy"]))
        for rel, v in worst[:15]:
            print(f"  {rel:40} ok={v['ok']:4} legacy={v['legacy']:4} missing={v['missing']:4}")
    problems += tot["legacy"] + tot["missing"]

    if strict and problems:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
