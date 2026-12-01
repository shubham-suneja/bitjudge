"""Restore the two PuDGhost passages that the public release of groundbench.jsonl leaves out.

Why: six distill_dev cases quote two full-text passages of PuDGhost (Tokuda et al., arXiv:2606.19119), which is
under arXiv's non-exclusive licence and so cannot be redistributed. The released groundbench.jsonl carries a
placeholder in their `excerpt` field. This script rebuilds them the way they were built (real_seed.py): it fetches
the paper's v1 PDF from arXiv, runs pdftotext, applies real_seed.py's own normalisation, repairs and start/end
markers, checks each passage's SHA-256, puts them back, and checks the whole file against the SHA-256
pre-registered in PREREG.sha256 (line 6) on 2026-10-03.

Usage (from the repository root):
    python3 groundbench/restore_pudghost.py            # fetch the PDF from arxiv.org, restore in place
    python3 groundbench/restore_pudghost.py --pdf 2606.19119v1.pdf   # use a PDF you downloaded yourself
    python3 groundbench/restore_pudghost.py --check     # only report whether the file is redacted/restored
Needs poppler's `pdftotext` (tested with 24.02.0; any version that reproduces the passage hashes works).
No held-out (heldout_test) case is affected; the redacted file is usable as is for every held-out evaluation.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
GB = HERE / "groundbench.jsonl"
PDF_URL = "https://arxiv.org/pdf/2606.19119v1"
PREREG_SHA256 = "3223f78cdb98eb77bc7becab7c0d1b25b96a7c23342c79592c76dec9c409296e"   # PREREG.sha256 line 6
PASSAGES = {   # key: (start marker, end marker, SHA-256 of the UTF-8 passage) -- markers as in real_seed.py
    "pudghost:screening": ("Results. Figure 20 shows the distribution",
                           "unreliable columns affected by interference from adjacent rows.",
                           "c83eed0800cdc238474587ca0b578b274f967c0095b5853074d4b0f74040e4b6"),
    "pudghost:gemv": ("NMSE increases with larger N", "and 1.3 · 10^3× for BER.",
                      "ac634e036a4cb243e210a0fd991b8da5327d76a83f91d8a5317cad7c59495f45"),
}


def placeholder(key):
    return (f"[REDACTED: full-text passage '{key}' of arXiv:2606.19119 (arXiv non-exclusive licence). "
            f"Run groundbench/restore_pudghost.py to restore it.]")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def passages_from_pdf(pdf):
    sys.path.insert(0, str(HERE))
    import real_seed  # the builder's own text handling: _pdf_text() reads sources/raw/pudghost_pdftotext.txt
    raw = HERE / "sources" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdf), str(raw / "pudghost_pdftotext.txt")], check=True)
    text = real_seed._repair(real_seed._pdf_text())
    out = {}
    for key, (start, end, want) in PASSAGES.items():
        p = real_seed._cut(text, start, end)
        if sha(p.encode()) != want:
            raise SystemExit(f"{key}: extracted passage does not match its SHA-256; your pdftotext "
                             f"({subprocess.run(['pdftotext', '-v'], capture_output=True, text=True).stderr.splitlines()[0]}) "
                             f"extracts this PDF differently from the one used to build GROUNDBENCH. Nothing was changed.")
        out[key] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, help="local copy of arXiv:2606.19119v1 (default: download it)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data = GB.read_bytes()
    text = data.decode()
    todo = [k for k in PASSAGES if json.dumps(placeholder(k), ensure_ascii=False) in text]
    if sha(data) == PREREG_SHA256:
        print("groundbench.jsonl is complete and matches its pre-registered SHA-256.")
        return
    if not todo:
        raise SystemExit("groundbench.jsonl is neither the redacted release file nor the pre-registered file.")
    print(f"redacted passages: {todo}")
    if a.check:
        return
    with tempfile.TemporaryDirectory() as td:
        pdf = a.pdf
        if pdf is None:
            pdf = Path(td) / "2606.19119v1.pdf"
            req = urllib.request.Request(PDF_URL, headers={"User-Agent": "groundbench-restore/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                pdf.write_bytes(r.read())
        got = passages_from_pdf(pdf)
    for k in todo:
        text = text.replace(json.dumps(placeholder(k), ensure_ascii=False), json.dumps(got[k], ensure_ascii=False))
    new = text.encode()
    if sha(new) != PREREG_SHA256:
        raise SystemExit("restored file does not match the pre-registered SHA-256; nothing was written.")
    GB.write_bytes(new)
    print("restored; groundbench.jsonl now matches its pre-registered SHA-256", PREREG_SHA256)


if __name__ == "__main__":
    main()
