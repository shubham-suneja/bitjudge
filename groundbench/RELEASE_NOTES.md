# GROUNDBENCH v1: release notes

`README.md` and `AUTHORING.md` in this folder are the pre-registered documents (hashed in `PREREG.sha256` on
2026-10-03) and are unchanged. These notes describe only how the public copy differs from the archived one.

## One redaction: PuDGhost full-text passages

- **What.** Six `distill_dev` cases (3 per passage) quote two full-text passages of *PuDGhost* (Tokuda et al.,
  arXiv:2606.19119): `pudghost:screening` (968 characters, from its Results section on Figure 20) and `pudghost:gemv`
  (586 characters, its GEMV error discussion). The paper is under arXiv's perpetual non-exclusive licence 1.0, which
  gives no redistribution right to anyone but arXiv, so the public `groundbench.jsonl` carries a placeholder in
  those cases' `excerpt` field. Every other field, and every other case, is as pre-registered.
- **Restore.** `python3 groundbench/restore_pudghost.py` downloads arXiv:2606.19119v1, runs `pdftotext`, applies
  `real_seed.py`'s own normalisation, repairs and markers, checks each passage's SHA-256, and writes the file only if
  the result matches the pre-registered SHA-256 (`3223f78c…`, `PREREG.sha256` line 6).
- **Effect.** None on any reported number: all six cases are in `distill_dev`, which was used only for teacher
  selection and early stopping. The 219 `heldout_test` cases are complete.

## Not shipped: `sources/raw/`

The fetched arXiv HTML pages and full texts are not covered by arXiv's CC0 metadata licence. `sources/abstracts.jsonl`
(the extracted abstracts, CC0) is shipped; `fetch_sources.py` re-fetches the pages.

## Licence

CC BY 4.0 for the benchmark as a whole (see `../LICENSE-DATA.md`); third-party excerpts keep their own licences, listed
per source in `ATTRIBUTION.md`.
