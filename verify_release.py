"""Check this release against MANIFEST.sha256 and the pre-registration hash chain.

Usage (from the repository root): python3 verify_release.py

MANIFEST.sha256: every shipped file must match.
groundbench/PREREG.sha256: for each path it names, the LAST recorded hash is the one in force (earlier entries are
amendments it superseded). Each path is reported as
  match       shipped and equal to its last recorded hash
  redacted (restorable)              groundbench.jsonl as shipped (its last entry); groundbench/restore_pudghost.py
                                     rebuilds the pre-registered file
  match (pre-registered, restored)   groundbench.jsonl after restore_pudghost.py (equals its first entry)
  differs (disclosed in chain)       edited after its last entry; the chain's release block says so
  not shipped hashed in the chain but not redistributed (training sets, superseded drafts; see README.md)
  MISMATCH    shipped but different -- this should not happen
"""
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    bad = 0
    gb_prereg = next(re.match(r"^([0-9a-f]{64})", l).group(1)
                     for l in (ROOT / "groundbench/PREREG.sha256").read_text().splitlines()
                     if l.endswith("  groundbench/groundbench.jsonl"))       # the pre-registered benchmark (line 6)
    for line in (ROOT / "MANIFEST.sha256").read_text().splitlines():
        h, f = line.split("  ", 1)
        ok = (ROOT / f).is_file() and sha(ROOT / f) in ({h, gb_prereg} if f == "groundbench/groundbench.jsonl" else {h})
        if not ok:
            print("MANIFEST MISMATCH", f)
            bad += 1
    last, first, disclosed = {}, {}, set()
    for line in (ROOT / "groundbench/PREREG.sha256").read_text().splitlines():
        d = re.match(r"^# disclosed-mismatch: (\S+)", line)
        if d:
            disclosed.add(d.group(1))
        m = re.match(r"^([0-9a-f]{64})\s+(\S+)", line)
        if m:
            first.setdefault(m.group(2), m.group(1))
            last[m.group(2)] = m.group(1)
    status = {}
    for f, h in sorted(last.items()):
        p = ROOT / f
        if not p.is_file():
            s = "not shipped" if not f.endswith(".tar.gz") else "not shipped (arXiv bundle)"
        elif f == "groundbench/groundbench.jsonl":
            # shipped redacted (last entry); after restore_pudghost.py it equals the pre-registered first entry
            s = ("match (pre-registered, restored)" if sha(p) == first[f] else
                 "redacted (restorable)" if sha(p) == h else "MISMATCH")
        elif sha(p) == h:
            s = "match"
        elif f in disclosed:
            s = "differs (disclosed in chain)"
        else:
            s = "MISMATCH"
        status.setdefault(s, []).append(f)
        bad += s == "MISMATCH"
    for s, fs in sorted(status.items()):
        print(f"{s:28s} {len(fs):3d}" + ("" if s == "match" else "  " + ", ".join(fs)))
    print("OK" if not bad else f"{bad} problem(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
