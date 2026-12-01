"""Verify a round-4 instance's final pull BEFORE its instance is destroyed (Shubham 2026-10-09 18:43 CEST).

Usage: python3 verify_r4_pull.py <run_dir> <user@host> <port> <seedA> <seedB> <done|failed>
1. Remote manifest: size + sha256 of every file under /workspace/r4/{out,logs} + STATUS + logs_job.out, excluding the
   residual cache and *.tmp. Training-state checkpoints ckpt_seed*.pt are excluded in "done" mode: after DONE they are
   superseded by best_seed*.pt (the selected students) + train_seed*.json (full history); in "failed" mode they are
   REQUIRED (they are what a resume needs).
2. Every manifest file must exist locally with the same size and sha256.
3. "done" mode content checks, per arm (qwen, bitnet) and seed: student_{val,gate,rt,gb,platt}.jsonl with exactly
   493 / 2,974 / 2,700 / 412 / 300 lines, every line valid JSON whose probabilities are finite and in [0, 1] and sum
   to 1 per question; best_seed<s>.pt; train_seed<s>.json with a stop_reason; selection.json listing both seeds;
   STATUS == DONE.
Exit 0 = safe to destroy; anything else = do NOT destroy. Never deletes or modifies anything.
"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

EXPECT = {"val": 493, "gate": 2974, "rt": 2700, "gb": 412, "platt": 300}
SSHOPT = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=20",
          "-o", "LogLevel=ERROR"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(run, host, port, sa, sb, mode):
    run, errs = Path(run), []
    excl = "! -name '*.tmp'" + (" ! -name 'ckpt_seed*.pt'" if mode == "done" else "")
    cmd = (f"cd /workspace/r4 && find out logs STATUS logs_job.out -type f ! -path 'cache/*' {excl} "
           f"-exec sha256sum {{}} + && find out logs STATUS logs_job.out -type f ! -path 'cache/*' {excl} -printf '%s %p\\n'")
    r = subprocess.run(["ssh", *SSHOPT, "-p", port, host, cmd], capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        print("VERIFY FAIL: remote manifest unavailable:", r.stderr.strip()[:300]); return 2
    shas, sizes = {}, {}
    for line in r.stdout.splitlines():
        a, b = line.split(" ", 1)
        if len(a) == 64 and b.startswith(" "):
            shas[b.strip()] = a
        else:
            sizes[b.strip()] = int(a)
    assert set(shas) == set(sizes), "manifest mismatch"
    for rel, h in sorted(shas.items()):
        lp = run / rel
        if not lp.exists():
            errs.append(f"missing locally: {rel}")
        elif lp.stat().st_size != sizes[rel]:
            errs.append(f"size differs: {rel} local {lp.stat().st_size} remote {sizes[rel]}")
        elif sha(lp) != h:
            errs.append(f"sha256 differs: {rel}")
    if mode == "done":
        if (run / "STATUS").read_text().strip() != "DONE":
            errs.append("STATUS is not DONE")
        for arm in ("qwen", "bitnet"):
            o = run / "out" / arm
            sel = json.load(open(o / "selection.json")) if (o / "selection.json").exists() else {"seeds": {}}
            for s in (sa, sb):
                if str(s) not in sel["seeds"]:
                    errs.append(f"{arm}: selection.json lacks seed {s}")
                for f in (f"best_seed{s}.pt", f"train_seed{s}.json"):
                    if not (o / f).exists() or (o / f).stat().st_size == 0:
                        errs.append(f"{arm}: {f} missing/empty")
                if (o / f"train_seed{s}.json").exists() and not json.load(open(o / f"train_seed{s}.json")).get("stop_reason"):
                    errs.append(f"{arm}: train_seed{s}.json has no stop_reason")
                for name, n in EXPECT.items():
                    p = o / f"seed{s}" / f"student_{name}.jsonl"
                    if not p.exists():
                        errs.append(f"{arm} seed {s}: {p.name} missing"); continue
                    k = 0
                    for line in open(p):
                        k += 1
                        try:
                            for q in json.loads(line)["probs"].values():
                                v = list(q.values())
                                assert all(math.isfinite(x) and 0 <= x <= 1 for x in v) and abs(sum(v) - 1) < 1e-3
                        except Exception:
                            errs.append(f"{arm} seed {s}: bad line {k} in {p.name}"); break
                    if k != n:
                        errs.append(f"{arm} seed {s}: {p.name} has {k} lines, expected {n}")
    print(f"verify[{mode}] {run.name}: {len(shas)} remote files checked (size+sha256)"
          + (", content checks on 2 arms x 2 seeds x 5 prediction files" if mode == "done" else ""))
    if errs:
        print("VERIFY FAIL:\n  " + "\n  ".join(errs[:30])); return 1
    print("VERIFY OK"); return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:7]))
