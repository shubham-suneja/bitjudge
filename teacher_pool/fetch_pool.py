"""Phase 3 teacher-label SOURCE POOL: arXiv abstracts disjoint from every GROUNDBENCH source.

Bulk metadata via arXiv OAI-PMH (1,300 records/request; the per-page abs endpoint is too slow and
the search API rate-limits this box). Raw XML is kept for provenance. Disjointness is enforced by
arXiv id against groundbench/sources.jsonl + every arXiv id cited by bitdram's real seed set.

Usage: python3 fetch_pool.py fetch   # resumable; one raw XML per page under raw/
       python3 fetch_pool.py extract # -> pool_abstracts.jsonl
"""
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
GB = HERE.parent / "groundbench"
UA = "bitjudge-research/0.1"
# Same broad fields as GROUNDBENCH (7 arXiv fields) so the distillation distribution matches.
SETS = ["cs", "eess", "q-bio", "stat", "physics:physics", "math"]
FROM, UNTIL = "2026-09-01", "2026-10-02"
MAX_PAGES_PER_SET = 3


def get(url):
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except Exception as e:
            wait = 30 * (attempt + 1)
            print(f"  {e}; retry in {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)
    raise RuntimeError(url)


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for s in SETS:
        token, page = None, 0
        while page < MAX_PAGES_PER_SET:
            out = RAW / f"oai_{s.replace(':', '_')}_{page:02d}.xml"
            if out.exists():
                body = out.read_text(errors="replace")
            else:
                if token:
                    url = f"https://oaipmh.arxiv.org/oai?verb=ListRecords&resumptionToken={token}"
                else:
                    url = (f"https://oaipmh.arxiv.org/oai?verb=ListRecords&metadataPrefix=arXiv&set={s}"
                           f"&from={FROM}&until={UNTIL}")
                body = get(url).decode("utf-8", errors="replace")
                out.write_text(body)
                print(f"fetched {s} page {page}: {body.count('<record>')} records", flush=True)
                time.sleep(10)
            m = re.search(r"<resumptionToken[^>]*>([^<]+)</resumptionToken>", body)
            if not m:
                break
            token = urllib.parse.quote(html.unescape(m.group(1)), safe="")
            page += 1


def clean(s):
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def excluded_ids():
    ids = set()
    for line in (GB / "sources.jsonl").open():
        sid = json.loads(line)["source_id"]
        if sid.startswith("arxiv:"):
            ids.add(sid[6:])
    for line in (GB / "sources" / "abstracts.jsonl").open():  # everything fetched for GROUNDBENCH,
        ids.add(json.loads(line)["arxiv_id"])                  # incl. sources judged unsuitable
    return ids


def extract():
    excl = excluded_ids()
    rows, seen = [], set()
    for p in sorted(RAW.glob("oai_*.xml")):
        for rec in re.findall(r"<record>(.*?)</record>", p.read_text(errors="replace"), re.S):
            aid = re.search(r"<id>([^<]+)</id>", rec)
            ab = re.search(r"<abstract>(.*?)</abstract>", rec, re.S)
            ti = re.search(r"<title>(.*?)</title>", rec, re.S)
            cats = re.search(r"<categories>([^<]+)</categories>", rec)
            if not (aid and ab and ti):
                continue
            aid = aid.group(1).strip()
            if aid in seen or aid in excl or not re.match(r"^26(09|10)\.", aid):
                continue  # new Sept/Oct-2026 submissions only, never a GROUNDBENCH source
            a = clean(ab.group(1))
            n = len(a.split())
            if not 100 <= n <= 320:
                continue
            seen.add(aid)
            rows.append({"arxiv_id": aid, "title": clean(ti.group(1)), "abstract": a,
                         "categories": cats.group(1).split() if cats else [], "raw": p.name})
    with (HERE / "pool_abstracts.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    assert not ({r["arxiv_id"] for r in rows} & excl), "overlap with GROUNDBENCH"
    print(f"{len(rows)} pool abstracts (excluded {len(excl)} GROUNDBENCH/fetched ids)")


if __name__ == "__main__":
    {"fetch": fetch, "extract": extract}[sys.argv[1]]()
