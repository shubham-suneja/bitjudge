#!/usr/bin/env python3
"""Verify the baseline instance's final pull BEFORE destroying it (PROTOCOL.md §9; round-4 rule).

Usage: python3 verify_bl_pull.py <run_dir> <user@host> <port> <done|failed> [all|ours]   (ours: amendment A4 run)
1. Remote manifest (size + sha256) of every file under /workspace/bl/{out,logs} + STATUS must exist locally, equal.
2. done mode: for every model either a FAILED marker or complete outputs (platt 300 + subset 750 rows that pass
   check_rows; ours-gpu subset 750 only); smoke outputs 20 + 20; STATUS == DONE.
Exit 0 = safe to destroy. Never deletes or modifies anything.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ["qwen2.5-1.5b", "llama3.2-1b", "gemma2-2b", "llama3.2-3b", "phi3.5-mini", "bitnet-2b4t", "qwen2.5-7b",
        "llama3.1-8b", "minicheck-7b"]
SSH = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=20", "-o", "LogLevel=ERROR"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def check(f, n):
    return subprocess.run([sys.executable, str(HERE / "check_rows.py"), str(f), str(n)], capture_output=True).returncode == 0


def main(run, host, port, mode, scope="all"):
    run, errs = Path(run), []
    cmd = "cd /workspace/bl && find out logs STATUS -type f ! -name '*.tmp' -exec sha256sum {} +"
    r = subprocess.run(["ssh", *SSH, "-p", port, host, cmd], capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not r.stdout.strip():
        print("cannot read remote manifest:", r.stderr[-300:]); return 1
    n = 0
    for line in r.stdout.strip().splitlines():
        h, f = line.split(None, 1)
        lf = run / f
        n += 1
        if not lf.exists():
            errs.append(f"missing locally: {f}")
        elif sha(lf) != h:
            errs.append(f"sha256 differs: {f}")
    if mode == "done":
        if (run / "STATUS").read_text().strip() != "DONE":
            errs.append("STATUS != DONE")
        if scope == "ours":
            if not check(run / "out/ours-gpu/subset.jsonl", 750):
                errs.append("ours-gpu incomplete")
            for mk in ("phi3.5-mini", "minicheck-7b"):                    # A6, A7
                for name, k in (("platt", 300), ("subset", 750)):
                    if not check(run / f"out/{mk}/{name}.jsonl", k):
                        errs.append(f"{mk} {name} incomplete")
            print(f"remote files {n}; problems {len(errs)}"); [print("  ", e) for e in errs]
            return 0 if not errs else 1
        for k in ("qwen2.5-1.5b", "minicheck-7b"):
            if not check(run / f"out/smoke/{k}/smoke.jsonl", 20):
                errs.append(f"smoke {k} incomplete")
        if not ((run / "out/ours-gpu/FAILED").exists() or check(run / "out/ours-gpu/subset.jsonl", 750)):
            errs.append("ours-gpu incomplete")
        for k in KEYS:
            d = run / "out" / k
            if (d / "FAILED").exists():
                print(f"note: {k} marked FAILED (reported as such)")
                continue
            for name, m in (("platt", 300), ("subset", 750)):
                if not check(d / f"{name}.jsonl", m):
                    errs.append(f"{k} {name} incomplete")
    print(f"remote files {n}; problems {len(errs)}")
    for e in errs:
        print("  ", e)
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:6]))
