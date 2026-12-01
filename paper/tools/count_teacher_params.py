"""Count Clef-27B's parameters from its safetensors headers (no weights downloaded).

Each safetensors file starts with an 8-byte little-endian header length and a JSON header giving every tensor's
shape. Two HTTP Range requests per file are enough. Groups: the language model's layers and final norm, input
embedding, lm_head, vision tower ('.visual.'), and the separate joint_head file (the classification head).

Usage: python3 paper/tools/count_teacher_params.py --out results/teacher_param_count.json
"""
import argparse
import collections
import json
import math
import struct
import urllib.request

REPO, REV = "Cloudflare/clef", "171287b2571042abec9e7b99752aee58216b0ed0"   # revision current on 2026-11-27
FILES = [f"model-{i:05d}-of-00012.safetensors" for i in range(1, 13)] + ["joint_head.safetensors"]


def rng(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "param-count/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def group(fname, key):
    if fname.startswith("joint"):
        return "joint_head"
    if ".visual." in key:
        return "visual"
    if key.startswith("lm_head"):
        return "lm_head"
    if "embed_tokens" in key:
        return "embed"
    return "lm_layers+norm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = f"https://huggingface.co/{REPO}/resolve/{REV}/"
    tot = collections.Counter()
    for f in FILES:
        n = struct.unpack("<Q", rng(base + f, 0, 7))[0]
        for k, v in json.loads(rng(base + f, 8, 8 + n - 1)).items():
            if k != "__metadata__":
                tot[group(f, k)] += math.prod(v["shape"])
    s = sum(v for k, v in tot.items() if k != "joint_head")
    with open(a.out, "w") as fh:
        json.dump({"revision": REV, "counts": dict(tot), "backbone_files_total": s}, fh, indent=1)
        fh.write("\n")
    print(dict(tot), "backbone files total", s)


if __name__ == "__main__":
    main()
