#!/usr/bin/env python3
"""Poll gated-repo access with Shubham's read token (/root/.hf_token; never printed or logged) every 15 min. When a
repo's files become downloadable, fetch the OFFICIAL versions of the files the mirrors could not byte-verify
(PROTOCOL.md §3.1) and compare them with what the run actually used. Writes baselines/gate_verify.json; exits when all
three checks are done. Runs locally only — the token never goes to the vast instance.
  - llama3.2-3b: official config.json vs the mirror config + config_fix actually used (key-level diff)
  - llama3.1-8b: official chat template vs the template used (official Llama-3.2, date pinned): rendered turn-2 prompt
                 string equality on every smoke item
  - gemma2-2b:   official config.json + generation_config.json vs the mirror's (key-level diff)
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt as P  # noqa: E402
import run_baseline as R  # noqa: E402

TOKEN = Path("/root/.hf_token").read_text().strip()
OUT = HERE / "gate_verify.json"
LOG = HERE / "gate_poll.log"
REV = json.load(open(HERE / "official_revisions.json"))
IGNORE = {"transformers_version", "_name_or_path", "unsloth_fixed", "unsloth_version"}


def log(s):
    with open(LOG, "a") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + s + "\n")


def can_download(repo, rev):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    try:
        get_hf_file_metadata(hf_hub_url(repo, "config.json", revision=rev), token=TOKEN)
        return True
    except Exception as e:  # noqa: BLE001
        return type(e).__name__ + ":" + str(getattr(getattr(e, "response", None), "status_code", "?"))


def dl(repo, f, rev, token=None):
    from huggingface_hub import hf_hub_download
    return json.load(open(hf_hub_download(repo, f, revision=rev, token=token)))


def keydiff(a, b):
    return {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if k not in IGNORE and a.get(k) != b.get(k)}


def check(key):
    off = REV[key]["official_repo"]; orev = REV[key]["official_revision"]
    m = R.MODELS[key]
    if key == "llama3.2-3b":
        used = dl(m["repo"], "config.json", m["rev"])
        used.update(m["config_fix"])
        used = {k: v for k, v in used.items() if v is not None}
        return {"file": "config.json", "diff_official_vs_used": keydiff(dl(off, "config.json", orev, TOKEN), used)}
    if key == "gemma2-2b":
        return {f: keydiff(dl(off, f, orev, TOKEN), dl(m["repo"], f, m["rev"]))
                for f in ("config.json", "generation_config.json")}
    if key == "llama3.1-8b":
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        offtok = AutoTokenizer.from_pretrained(snapshot_download(off, revision=orev, token=TOKEN,
                                                                 allow_patterns=["tokenizer*", "special_tokens_map.json"]))
        used = AutoTokenizer.from_pretrained(snapshot_download(R.L32_TOK[0], revision=R.L32_TOK[1], allow_patterns=["tokenizer*", "special_tokens_map.json"]))
        items = [json.loads(l) for l in open(HERE / "smoke.jsonl")]
        same = [R.render(offtok, P.turn2(r["prompt"], r["response"], v), True) ==
                R.render(used, P.turn2(r["prompt"], r["response"], v), True) for r in items for v in ("Yes", "No")]
        t1 = R.render(offtok, P.turn1("c", "r"), True); t2 = R.render(used, P.turn1("c", "r"), True)
        return {"file": "tokenizer_config.json (chat template)", "rendered_equal": f"{sum(same)}/{len(same)}",
                "official_head": t1[:240], "used_head": t2[:240]}


def main():
    res = json.load(open(OUT)) if OUT.exists() else {}
    todo = [k for k in ("llama3.2-3b", "llama3.1-8b", "gemma2-2b") if k not in res]
    log(f"poller start; pending {todo}")
    while todo:
        for k in list(todo):
            st = can_download(REV[k]["official_repo"], REV[k]["official_revision"])
            log(f"{k}: {'ACCESS' if st is True else st}")
            if st is True:
                try:
                    res[k] = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **check(k)}
                    json.dump(res, open(OUT, "w"), indent=1)
                    todo.remove(k)
                    log(f"{k}: verified -> gate_verify.json")
                except Exception as e:  # noqa: BLE001
                    log(f"{k}: check error {type(e).__name__}: {str(e)[:200]}")
        if todo:
            time.sleep(900)
    log("all checks done")


if __name__ == "__main__":
    main()
