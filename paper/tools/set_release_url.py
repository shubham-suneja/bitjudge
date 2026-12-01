"""Fill in the release URL, the one item the release package leaves open, and rebuild everything that depends on it.

  1. main.tex: \\releaseurl becomes \\url{URL} (it is a red [AUTHOR: release URL] flag until then);
  2. release_src/README.md: RELEASE_URL_TBD becomes URL;
  3. rebuild main.pdf (pdflatex, bibtex, pdflatex x2) and check the log;
  4. rebuild the release (tools/build_release.py): repo/, arxiv/, arxiv-source.tar.gz, and a new hash block in the
     release copy of PREREG.sha256.

Usage (from the paper folder):
  python3 tools/set_release_url.py https://github.com/<owner>/<repo> --archive ARCHIVE_COPY --out ../bitjudge-release
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
FLAG = r"\newcommand{\releaseurl}{\flag{release URL}}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not re.fullmatch(r"https://[A-Za-z0-9._~/:@!$&'()*+,;=-]+", a.url):
        raise SystemExit("expected a plain https URL without %, #, braces or spaces")
    tex = HERE / "main.tex"
    s = tex.read_text()
    if FLAG not in s:
        raise SystemExit("main.tex has no release-URL placeholder (already set?)")
    tex.write_text(s.replace(FLAG, r"\newcommand{\releaseurl}{\url{" + a.url + "}}"))
    readme = HERE / "release_src/README.md"
    r = readme.read_text()
    assert r.count("RELEASE_URL_TBD") == 1
    readme.write_text(r.replace("RELEASE_URL_TBD", a.url))
    for cmd in (["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], ["bibtex", "main"],
                ["pdflatex", "-interaction=nonstopmode", "main.tex"], ["pdflatex", "-interaction=nonstopmode", "main.tex"]):
        subprocess.run(cmd, cwd=HERE, check=True, capture_output=True)
    log = (HERE / "main.log").read_text(errors="replace")
    bad = [l for l in log.splitlines() if l.startswith("!") or "undefined" in l.lower()]
    if bad or "AUTHOR:" in subprocess.run(["pdftotext", "main.pdf", "-"], cwd=HERE, capture_output=True, text=True).stdout:
        raise SystemExit(f"paper build problem or flag left: {bad[:5]}")
    subprocess.run([sys.executable, "-I", str(HERE / "tools/build_release.py"), "--archive", str(a.archive),
                    "--paper", str(HERE), "--extra", str(HERE / "release_src"), "--out", str(a.out)], check=True)
    print("release URL set; main.pdf, repo/, arxiv/ and arxiv-source.tar.gz rebuilt")


if __name__ == "__main__":
    main()
