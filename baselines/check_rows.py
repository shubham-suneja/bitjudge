#!/usr/bin/env python3
"""Row check for one output file: exactly N rows, unique pair_ids, p_logit finite in [0, 1], verdict Yes/No, meta file
present. Exit 0 = ok. Usage: check_rows.py <out.jsonl> <N>"""
import json
import math
import os
import sys

f, n = sys.argv[1], int(sys.argv[2])
try:
    rows = [json.loads(l) for l in open(f)]
    ids = [r["pair_id"] for r in rows]
    assert len(rows) == n, f"{len(rows)} rows, expected {n}"
    assert len(set(ids)) == n, "duplicate pair_ids"
    for r in rows:
        p = r["p_logit"]
        assert isinstance(p, float) and math.isfinite(p) and 0 <= p <= 1, f"bad p_logit {p} ({r['pair_id']})"
        assert r["verdict"] in ("Yes", "No"), r["verdict"]
        if r.get("p_verbal") is not None:
            assert 0 <= r["p_verbal"] <= 1
    assert os.path.exists(f + ".meta.json") or "ours-gpu" in f, "meta file missing"
    print(f"OK {f} {n}")
except Exception as e:  # noqa: BLE001
    print(f"CHECK FAILED {f}: {e}")
    sys.exit(1)
