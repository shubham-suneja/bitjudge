"""Fetch arXiv abstracts into groundbench/sources/raw and extract them to sources/abstracts.jsonl.

Raw HTML/XML is kept so the extracted text is auditable. Re-running only fetches missing files.
Usage: python fetch_sources.py ids <id> [<id> ...]      # abs pages
       python fetch_sources.py search <tag> <query> <n>  # arXiv API search, raw XML kept
       python fetch_sources.py extract                   # rebuild abstracts.jsonl from raw/
"""
import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "sources" / "raw"
OUT = HERE / "sources" / "abstracts.jsonl"
UA = "bitjudge-research/0.1"


def get(url: str) -> bytes:
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # 429s and transient errors: back off
            wait = 15 * (attempt + 1)
            print(f"  {url}: {e}; retry in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed: {url}")


def fetch_ids(ids):
    for i in ids:
        p = RAW / f"abs_{i}.html"
        if p.exists():
            continue
        p.write_bytes(get(f"https://arxiv.org/abs/{i}"))
        print("fetched", i)
        time.sleep(4)


def fetch_search(tag, query, n):
    p = RAW / f"search_{tag}.xml"
    if not p.exists():
        q = urllib.parse.quote(query)
        p.write_bytes(get(f"https://export.arxiv.org/api/query?search_query={q}"
                          f"&sortBy=submittedDate&sortOrder=descending&max_results={n}"))
        print("fetched search", tag)


def clean(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def extract():
    rows = {}
    for p in sorted(RAW.glob("abs_*.html")):
        t = p.read_text(errors="replace")
        aid = p.stem[4:]
        title = re.search(r'<meta name="citation_title" content="([^"]*)"', t)
        abst = re.search(r'<blockquote class="abstract[^"]*">(.*?)</blockquote>', t, re.S)
        cats = re.search(r'<span class="primary-subject">([^<]*)</span>', t)
        if not (title and abst):
            print("WARN no abstract in", p.name, file=sys.stderr)
            continue
        a = clean(abst.group(1))
        a = re.sub(r"^Abstract:\s*", "", a)
        rows[aid] = {"arxiv_id": aid, "title": html.unescape(title.group(1)), "abstract": a,
                     "primary": cats.group(1) if cats else None, "raw": f"raw/{p.name}", "via": "abs"}
    for p in sorted(RAW.glob("search_*.xml")):
        t = p.read_text(errors="replace")
        for e in re.findall(r"<entry>(.*?)</entry>", t, re.S):
            aid = re.search(r"<id>http[s]?://arxiv.org/abs/([^<]+?)(v\d+)?</id>", e).group(1)
            if aid in rows:
                continue
            prim = re.search(r'<arxiv:primary_category[^>]*term="([^"]+)"', e)
            rows[aid] = {"arxiv_id": aid, "title": clean(re.search(r"<title>(.*?)</title>", e, re.S).group(1)),
                         "abstract": clean(re.search(r"<summary>(.*?)</summary>", e, re.S).group(1)),
                         "primary": prim.group(1) if prim else None, "raw": f"raw/{p.name}",
                         "via": p.stem}
    with OUT.open("w") as f:
        for r in rows.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} abstracts -> {OUT}")


if __name__ == "__main__":
    import urllib.parse
    RAW.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "ids":
        fetch_ids(sys.argv[2:])
    elif cmd == "search":
        fetch_search(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif cmd == "extract":
        extract()
