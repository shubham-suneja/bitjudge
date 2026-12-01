"""Strip TeX comments for the arXiv upload (arXiv distributes the .tex source).

A comment starts at the first % not escaped by a backslash (an odd number of preceding backslashes escapes it).
Comment-only lines are deleted (TeX ignores them entirely, newline included). On a line with code before the
comment, the comment text is removed but the % is kept, so end-of-line space suppression (e.g. `}%`) is unchanged.
No input used by this paper has verbatim material, a comment environment, or a % inside \\url/\\path; the script
refuses files that do, rather than guess.

Usage: python3 tools/strip_tex_comments.py IN.tex [IN2.tex ...] --out-dir DIR
"""
import argparse
import re
from pathlib import Path

UNESCAPED = re.compile(r"(?<!\\)(?:\\\\)*%")


def strip(text):
    if re.search(r"\\begin\{(verbatim|comment|lstlisting|minted)\}|\\(url|path|href)\{[^}]*%", text):
        raise SystemExit("verbatim-like material or % inside \\url/\\path: strip by hand")
    out = []
    for line in text.splitlines(keepends=True):
        m = UNESCAPED.search(line)
        if not m:
            out.append(line)
            continue
        cut = m.end() - 1                      # index of the % itself
        code = line[:cut]
        if code.strip():
            out.append(code + "%\n")
        # else: comment-only line, dropped
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for f in a.files:
        s = strip(f.read_text())
        (a.out_dir / f.name).write_text(s)
        assert not UNESCAPED.search(s.replace("%\n", "\n")), f"comment left in {f}"
        print(f"{f.name}: {f.read_text().count(chr(10))} -> {s.count(chr(10))} lines")


if __name__ == "__main__":
    main()
