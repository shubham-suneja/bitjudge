"""Assemble the public release of the bitjudge study and the arXiv source bundle.

Inputs
  --archive  a read-only copy of the study archive (the layout PREREG.sha256 paths are relative to). The release
             never writes into it.
  --paper    this paper folder (main.tex/.pdf, generated .tex inputs, refs.bib, main.bbl, figures/, tools/, results/).
  --extra    release_src/ (README, licences, GROUNDBENCH restore script and attribution) copied over the tree.
  --out      output folder; gets repo/ (the release), arxiv/ (upload source) and arxiv-source.tar.gz.

What is left out, and why, is listed in EXCLUDE below and in repo/README.md. GROUNDBENCH's two PuDGhost passages
are replaced by placeholders (groundbench/restore_pudghost.py restores them). PREREG.sha256 is copied unchanged and
a dated block with the final hashes is appended to the copy. MANIFEST.sha256 covers every shipped file.

Usage: python3 tools/build_release.py --archive ARCHIVE --paper . --extra release_src --out ../bitjudge-release
"""
import argparse
import datetime
import fnmatch
import gzip
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

EXCLUDE = {
    # private or operational, not part of the study record
    "files": [".bitjudge-memory.md", ".loss-update-state", "BRIEF.md", "REVIEW_EXTERNAL.md",
              "paper/PAPER_PLAN.md", "paper/TITLE_OPTIONS.md"],
    "globs": ["*.log", "*.out", "*/instance.txt", "*/gpu.txt", "*/kernel-metadata.json", "*/dataset-metadata.json",
              "*/__pycache__/*", "*.pyc", ".claude/*", "blog/*", "*/logs/*",
              # superseded paper drafts and build products (their hashes stay in the chain)
              "paper/main.v1.*", "paper/main.v2.*", "paper/main.pre-baselines.tex", "paper/build/*",
              "paper/main.log", "paper/main.blg", "paper/.venv/*", "paper/bin/*",
              # third-party text and data that are not ours to redistribute, or too large
              "groundbench/sources/raw/*", "ragtruth/raw/*", "ragtruth/corpus/*", "teacher_pool/raw/*",
              "kaggle/dataset/*", "kaggle/student_dataset/*", "kaggle/r*_dataset/st_*",
              "latency/llama.cpp/*", "latency/bitnet.cpp/*", "latency/venv/*", "latency/models/*",
              "*.pt", "*.pt.tmp", "*.safetensors", "*.gguf", "*.bin"],
}
KEEP_LOGS = ["results/*.log", "results/replay_logs/*.log"]   # results logs (one is hashed); replay re-run stdout
PAPER_FILES = ["main.tex", "main.pdf", "main.bbl", "refs.bib", "baselines_macros.tex", "baselines_table.tex",
               "baselines_ablation.tex", "baselines_cost.tex", "r4_macros.tex", "aux_macros.tex",
               "appendix_perseed.tex"]
PAPER_TOOLS = ["compute_aux_macros.py", "export_aux_results.py", "count_teacher_params.py",
               "strip_tex_comments.py", "build_release.py", "set_release_url.py"]
TEX_INPUTS = ["main.tex", "baselines_macros.tex", "r4_macros.tex", "aux_macros.tex", "baselines_table.tex",
              "baselines_ablation.tex", "baselines_cost.tex", "appendix_perseed.tex"]
FIGURES = ["f1_ppl_collapse.pdf", "f2_latent_distance.pdf", "f3_layer_cosine.pdf", "f4_gates_across_rounds.pdf",
           "f5_seed_spread.pdf", "f6_reliability.pdf"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def excluded(rel):
    if any(fnmatch.fnmatch(rel, g) for g in KEEP_LOGS):
        return False
    return rel in EXCLUDE["files"] or any(fnmatch.fnmatch(rel, g) for g in EXCLUDE["globs"])


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def redact_groundbench(repo):
    sys.path.insert(0, str(repo / "groundbench"))
    import restore_pudghost as R
    gb = repo / "groundbench/groundbench.jsonl"
    text = gb.read_text()
    assert sha(gb) == R.PREREG_SHA256, "archive groundbench.jsonl is not the pre-registered file"
    n = 0
    for line in text.splitlines():
        row = json.loads(line)
        for key, (start, end, h) in R.PASSAGES.items():
            if row["excerpt"].startswith(start) and row["excerpt"].endswith(end):
                assert hashlib.sha256(row["excerpt"].encode()).hexdigest() == h
                assert row["split"] == "distill_dev"
                n += 1
    for key, (start, end, h) in R.PASSAGES.items():
        rows = [json.loads(l)["excerpt"] for l in text.splitlines()]
        passage = next(e for e in rows if hashlib.sha256(e.encode()).hexdigest() == h)
        enc = json.dumps(passage, ensure_ascii=False)
        assert text.count(enc) == 3
        text = text.replace(enc, json.dumps(R.placeholder(key), ensure_ascii=False))
    assert n == 6 and all(s not in text for s, _, _ in R.PASSAGES.values())
    gb.write_text(text)
    return n


def deterministic_tar(src_dir, out):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                ti = tf.gettarinfo(str(p), arcname=str(p.relative_to(src_dir)))
                ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname, ti.mode = 0, 0, 0, "", "", 0o644
                with open(p, "rb") as fh:
                    tf.addfile(ti, fh)
    with open(out, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
        gz.write(buf.getvalue())


def build_arxiv(paper, out):
    arx = out / "arxiv"
    if arx.exists():
        shutil.rmtree(arx)
    arx.mkdir(parents=True)
    subprocess.run([sys.executable, "-I", str(paper / "tools/strip_tex_comments.py"),
                    *[str(paper / f) for f in TEX_INPUTS], "--out-dir", str(arx)], check=True, capture_output=True)
    copy(paper / "main.bbl", arx / "main.bbl")
    for f in FIGURES:
        copy(paper / "figures" / f, arx / "figures" / f)
    # compile check in a scratch copy; arXiv runs pdflatex on main.tex with the shipped .bbl
    chk = out / ".arxiv_compile_check"
    if chk.exists():
        shutil.rmtree(chk)
    shutil.copytree(arx, chk)
    for _ in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=chk,
                           capture_output=True, text=True)
    log = (chk / "main.log").read_text(errors="replace")
    bad = [l for l in log.splitlines() if l.startswith("!") or "undefined" in l.lower()]
    if r.returncode or bad:
        raise SystemExit(f"arXiv bundle does not compile cleanly: {bad[:5]}")
    shutil.rmtree(chk)
    deterministic_tar(arx, out / "arxiv-source.tar.gz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--paper", type=Path, required=True)
    ap.add_argument("--extra", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    arch, paper, out = a.archive.resolve(), a.paper.resolve(), a.out.resolve()
    repo = out / "repo"
    if repo.exists():
        shutil.rmtree(repo)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. the archive, minus EXCLUDE
    left_out = []
    for p in sorted(arch.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(arch))
        (left_out.append(rel) if excluded(rel) else copy(p, repo / rel))
    # 2. final paper over the archive's paper/ (old drafts are excluded above)
    for f in PAPER_FILES:
        copy(paper / f, repo / "paper" / f)
    for f in PAPER_TOOLS:
        copy(paper / "tools" / f, repo / "paper/tools" / f)
    # 3. results: archive copies must equal the paper's copies; add the new files and the replay logs
    for p in sorted((paper / "results").rglob("*")):
        if p.is_file():
            rel = p.relative_to(paper)
            tgt = repo / rel
            if tgt.exists():
                assert sha(tgt) == sha(p), f"{rel} differs between archive and paper folder"
            else:
                copy(p, tgt)
    # 4. release-only files (README, licences, restore script, attribution)
    for p in sorted(a.extra.resolve().rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            copy(p, repo / p.relative_to(a.extra.resolve()))
    # 5. GROUNDBENCH: redact the two PuDGhost passages
    n_red = redact_groundbench(repo)
    # 6. arXiv bundle
    build_arxiv(paper, out)
    # 7. append final hashes to the release copy of the hash chain
    final = (["paper/" + f for f in PAPER_FILES] + ["paper/tools/" + f for f in PAPER_TOOLS] +
             sorted(str(p.relative_to(repo)) for p in (repo / "results").rglob("*")
                    if p.is_file() and not (arch / p.relative_to(repo)).exists()) +
             ["groundbench/restore_pudghost.py", "groundbench/ATTRIBUTION.md"])
    chain = repo / "groundbench/PREREG.sha256"
    assert sha(chain) == sha(arch / "groundbench/PREREG.sha256")
    lines = [f"# {stamp} release package: final paper (comments stripped, date and AI disclosure updated, "
             f"GROUNDBENCH licence handled; no result number changed vs the 2026-11-27 arXiv-ready pass), results "
             f"files added in that pass, and release tooling. Appended to the release copy; the archive copy is "
             f"unchanged up to this line."]
    lines += [f"{sha(repo / f)}  {f}  {stamp}" for f in final]
    # archived files that differ from their last recorded hash: disclosed, never re-hashed
    last = {}
    for i, l in enumerate((arch / "groundbench/PREREG.sha256").read_text().splitlines(), 1):
        parts = l.split()
        if len(parts) >= 2 and len(parts[0]) == 64 and all(c in "0123456789abcdef" for c in parts[0]):
            last[parts[1]] = (parts[0], i)
    for f, (h, i) in sorted(last.items()):
        if (arch / f).is_file() and sha(arch / f) != h and not f.startswith("paper/"):
            lines.append(f"# disclosed-mismatch: {f} as archived does not match its last recorded hash (line {i}); "
                         f"it was edited after that entry and the hashed version was not kept. Shipped as archived, "
                         f"current SHA-256 {sha(arch / f)}.")
    lines += [f"{sha(out / 'arxiv-source.tar.gz')}  arxiv-source.tar.gz  {stamp}  (arXiv upload bundle, not in this repository)",
              f"{sha(repo / 'groundbench/groundbench.jsonl')}  groundbench/groundbench.jsonl  {stamp}  "
              f"release copy with {n_red} cases' PuDGhost passages redacted; groundbench/restore_pudghost.py "
              f"rebuilds the pre-registered file 3223f78c... (line 6)"]
    with open(chain, "a") as fh:
        fh.write("\n".join(lines) + "\n")
    # 8. manifest of every shipped file
    files = sorted(str(p.relative_to(repo)) for p in repo.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
    (repo / "MANIFEST.sha256").write_text("".join(f"{sha(repo / f)}  {f}\n" for f in files))
    (out / "LEFT_OUT.txt").write_text("\n".join(left_out) + "\n")
    size = sum((repo / f).stat().st_size for f in files)
    print(f"repo: {len(files)} files, {size / 1e6:.1f} MB; left out {len(left_out)} archive files; "
          f"redacted {n_red} cases; arXiv bundle {sha(out / 'arxiv-source.tar.gz')[:12]}")


if __name__ == "__main__":
    main()
