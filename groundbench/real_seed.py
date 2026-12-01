"""GROUNDBENCH real seed set: claims our own bitdram documents actually made about real sources.

Excerpts are cut verbatim from the stored source texts (sources/raw/) by unique start/end markers.
Labels are hand-assigned against the EXCERPT ONLY, per AUTHORING.md. `origin` says which document
made the claim (normalized into one self-contained sentence); `confidence` is my confidence in the
label (high/medium); `note` gives the reasoning. Medium-confidence cases are reported separately.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "sources" / "raw"


def _abstract(arxiv_id):
    for line in (HERE / "sources" / "abstracts.jsonl").open():
        r = json.loads(line)
        if r["arxiv_id"] == arxiv_id:
            return r["abstract"]
    raise KeyError(arxiv_id)


def _cut(text, start, end):
    i = text.index(start)
    assert text.count(start) == 1, f"start marker not unique: {start!r}"
    j = text.index(end, i) + len(end)
    return text[i:j]


def _pdf_text():
    # pdftotext output: join lines, undo end-of-line hyphenation
    t = (RAW / "pudghost_pdftotext.txt").read_text()
    t = re.sub(r"-\n(?=[a-z])", "", t)
    return re.sub(r"\s+", " ", t)


# Typographic repair of text-extraction artifacts only (flattened superscripts, footnote markers,
# a citation macro that swallowed the PRE command, dropped inline math). No content changes.
REPAIRS = [
    ("10−5", "10^-5"), ("10−2", "10^-2"), ("10−3", "10^-3"), ("8.3 · 103 ×", "8.3 · 10^3×"),
    ("1.3 · 103 ×", "1.3 · 10^3×"), ("BER9 for", "BER for"), ("CS-101", "CS-1-01"),
    ("ignores the Phys. Rev. E command", "ignores the PRE command"),
    ("timing parameters ( and ) are", "timing parameters (tRP and tRAS) are"),
]


def _repair(t):
    for a, b in REPAIRS:
        t = t.replace(a, b)
    return t


def excerpts():
    pul = _repair((RAW / "pulsar_v2.txt").read_text())
    pud = _repair(_pdf_text())
    x = {
        "pulsar:abstract": ("arxiv:2312.02880", _abstract("2312.02880")),
        "pulsar:intro": ("arxiv:2312.02880", _cut(pul, "Input Replication. PULSAR replicates",
                                                  "state-of-the-art technique [ 26 ] .")),
        "pulsar:fig14": ("arxiv:2312.02880", _cut(pul, "Fig. 14 shows a box-and-whiskers",
                                                  "as the number of inputs of the majority operation increases, the success rate decreases.")),
        "pulsar:fig18": ("arxiv:2312.02880", _cut(pul, "Fig. 18 shows the average speedup",
                                                  "as it enables a better success rate.")),
        "pulsar:limits": ("arxiv:2312.02880", _cut(pul, "Limitations. We identify limitations of PULSAR",
                                                   "which agrees with the hypotheses of prior work [ 132 ] .")),
        "pulsar:setup": ("arxiv:2312.02880", _cut(pul, "Infrastructure. We conduct real DRAM chip experiments",
                                                  "keeps the DRAM chips at the target temperature.")),
        "pudghost:abstract": ("arxiv:2606.19119", _abstract("2606.19119")),
        "pudghost:screening": ("arxiv:2606.19119", _cut(pud, "Results. Figure 20 shows the distribution",
                                                        "unreliable columns affected by interference from adjacent rows.")),
        "pudghost:gemv": ("arxiv:2606.19119", _cut(pud, "NMSE increases with larger N",
                                                   "and 1.3 · 10^3× for BER.")),
        "simra:abstract": ("arxiv:2405.06081", _abstract("2405.06081")),
        "fcdram:abstract": ("arxiv:2402.18736", _abstract("2402.18736")),
        "racam:abstract": ("arxiv:2512.09304", _abstract("2512.09304")),
        "matmulfree:abstract": ("arxiv:2406.02528", _abstract("2406.02528")),
        "bitnet:abstract": ("arxiv:2504.12285", _abstract("2504.12285")),
        "drambender:abstract": ("arxiv:2211.05838", _abstract("2211.05838")),
        "count2multiply:abstract": ("arxiv:2409.10136", _abstract("2409.10136")),
        "survey:abstract": ("arxiv:2412.19275", _abstract("2412.19275")),
        "rowclone:abstract": ("arxiv:1610.09603", _abstract("1610.09603")),
    }
    return x


# (excerpt_key, claim, label, transform_observed, origin, confidence, note)
CLAIMS = [
    # --- PULSAR -------------------------------------------------------------------------------
    ("pulsar:fig14", "PULSAR demonstrates that SK Hynix DDR4 chips perform MAJ3 with a 97.91% success rate.",
     "weakened", "aggregate_to_specific", "PHASE0 §1 table", "high",
     "97.91% is the average over all tested module groups (both manufacturers); excerpt says Mfr. M beats Mfr. H. Ledger c/044."),
    ("pulsar:fig14", "In PULSAR's experiments, majority success degrades with input count, with SK Hynix chips falling to a 29.28% success rate for MAJ7.",
     "weakened", "aggregate_to_specific", "PHASE0 §1 bullets", "high",
     "29.28% is reported across all 21 modules, not for Mfr. H. Not caught by the ledger pass."),
    ("pulsar:fig14", "PULSAR's MAJ3 success rate of 97.91% is 24.18% higher than FracDRAM's on average.",
     "grounded", "paraphrase", "SIM_RESULTS / ERROR_PARAMS", "high", "Stated directly."),
    ("pulsar:fig14", "Majority-operation success in off-the-shelf DDR4 falls as the number of majority inputs grows.",
     "grounded", "paraphrase", "PHASE0 §1 bullets", "high", "'as the number of inputs ... increases, the success rate decreases'."),
    ("pulsar:fig18", "In PULSAR, Micron (Mfr. M) chips reach a 99.95% empirical success rate for MAJ7.",
     "grounded", "verbatim_lift", "PHASE0 §1/§5", "high", "Stated for Mfr. M."),
    ("pulsar:fig18", "SK Hynix chips reach at most about 35% success on MAJ9 in PULSAR's experiments.",
     "grounded", "numeric_rounding", "PHASE0 §1 bullets / ERROR_PARAMS", "high", "Mfr. H MAJ9 35.35%."),
    ("pulsar:fig18", "On SK Hynix DDR4, PULSAR's MAJ5 operation averages a 73.93% success rate.",
     "contradicted", "numeric_conflict", "ERROR_PARAMS", "medium",
     "Excerpt gives Mfr. H MAJ5 = 99.61%; 73.93% is the cross-module average from another section. Conflicts with the excerpt as given."),
    ("pulsar:limits", "None of the 64 Samsung DDR4 chips PULSAR tested showed successful multiple-row activation.",
     "grounded", "paraphrase", "LEDGER c/045", "high", "Verbatim content."),
    ("pulsar:limits", "Samsung DDR4 does not support multi-row activation at all, so in-DRAM majority is impossible on Samsung memory.",
     "weakened", "subset_to_population", "PHASE0 §7 steelman", "high",
     "Excerpt: 64 tested Samsung chips, with a hypothesis about why; claim generalizes to all Samsung DDR4."),
    ("pulsar:setup", "PULSAR's experiments were run on DRAM Bender programmed onto a Xilinx Alveo U200 FPGA board testing DDR4 modules.",
     "grounded", "paraphrase", "LEDGER c/046 / PHASE0 §4", "high", "Stated."),
    ("pulsar:abstract", "A carefully crafted DRAM command sequence can simultaneously activate up to 32 rows in off-the-shelf DRAM chips.",
     "grounded", "verbatim_lift", "PHASE0 §1 / BRIEF", "high", "Stated."),
    ("pulsar:abstract", "PULSAR was characterized on 120 off-the-shelf DDR4 chips from three major manufacturers.",
     "contradicted", "numeric_conflict", "author-normalized from PHASE0 §5 ('across vendors')", "high",
     "Excerpt: two major manufacturers."),
    # --- PuDGhost -----------------------------------------------------------------------------
    ("pudghost:screening", "With PuDGhost's mitigations, MAJ3 on screened real DDR4 columns runs at a bit error rate of about one in a million.",
     "weakened", "best_case_as_typical", "PHASE0 / LEDGER c/051", "medium",
     "Only the best configuration (CS-2-1) gets 91x below 9.2e-5 (~1e-6); claim presents it as the mitigated operating point. Needs arithmetic."),
    ("pudghost:screening", "PuDGhost-unaware column screening leaves a MAJ3 bit error rate of about 9.2e-5 on average in columns that passed screening.",
     "grounded", "paraphrase", "ERROR_PARAMS / SIM_RESULTS", "high", "Stated."),
    ("pudghost:screening", "PuDGhost's best screening configuration lowers bit error rate about 91-fold while also slightly raising usable-column throughput.",
     "grounded", "synthesis", "ERROR_PARAMS", "high", "91x lower BER; CPR 1.06x."),
    ("pudghost:gemv", "Under worst-case data mismatch between screening and execution, PuDGhost measured a MAJ3 bit error rate of about 1.3e-3.",
     "unsupported", "absent_detail", "LEDGER c/051 / ERROR_PARAMS", "medium",
     "Excerpt gives only a 1.3e3x ratio vs mitigations, never an absolute worst-case BER; 1.3e-3 is derived by assuming the mitigated BER is 1e-6."),
    ("pudghost:gemv", "Without mitigation, PuDGhost-style interference drives GEMV normalized mean squared error to 2.2e-2 at N = 16, while mitigations keep it below 1e-3.",
     "grounded", "paraphrase", "ERROR_PARAMS", "high", "Stated."),
    ("pudghost:gemv", "Compared with the worst-case baseline, the mitigations cut MAJ3 bit error rate by roughly three orders of magnitude.",
     "grounded", "numeric_rounding", "LEDGER c/051", "high", "1.3e3x."),
    ("pudghost:abstract", "Data in concurrently computing columns can shift SiMRA outputs by up to 48% for random inputs.",
     "grounded", "verbatim_lift", "ERROR_PARAMS", "high", "Stated."),
    ("pudghost:abstract", "PuDGhost was characterized on 96 real DDR4 chips drawn from 12 modules.",
     "grounded", "paraphrase", "SIM_RESULTS", "high", "Stated."),
    # --- SiMRA characterization ---------------------------------------------------------------
    ("simra:abstract", "Off-the-shelf DDR4 chips can copy one DRAM row to as many as 31 other rows concurrently.",
     "grounded", "paraphrase", "PHASE0 §1 table", "high", "Multi-RowCopy."),
    ("simra:abstract", "Without input replication, MAJ3 with 4-row activation succeeds on only about 68% of cells.",
     "unsupported", "absent_detail", "ERROR_PARAMS ('=> 4-row ~68%')", "high",
     "Excerpt gives only the +30.81% difference; the absolute 4-row rate is derived from a number not in the excerpt."),
    ("simra:abstract", "MAJX success on COTS DDR4 drops by 4.25% on average when temperature rises from 50C to 90C.",
     "contradicted", "numeric_conflict", "ERROR_PARAMS", "medium",
     "Excerpt: variations of at most 2.13% across temperature and voltage for all tested operations."),
    ("simra:abstract", "Replicating MAJ3's operands across 32 simultaneously activated rows raises its average success rate by 30.81% over 4-row activation.",
     "grounded", "paraphrase", "ERROR_PARAMS", "high", "Stated."),
    ("simra:abstract", "Data pattern shifts MAJX success by 11.52% on average but Multi-RowCopy success by only 0.07%.",
     "grounded", "verbatim_lift", "ERROR_PARAMS", "high", "Stated."),
    ("simra:abstract", "Commercial DDR4 chips can execute majority operations wider than three inputs, including MAJ5, MAJ7 and MAJ9.",
     "grounded", "paraphrase", "PHASE0 §1 table", "high", "Stated."),
    # --- FCDRAM -------------------------------------------------------------------------------
    ("fcdram:abstract", "COTS DDR4 chips perform the NOT operation with a 98.37% average success rate.",
     "grounded", "paraphrase", "LEDGER c/049 / PHASE0", "high", "Stated."),
    ("fcdram:abstract", "Sixteen-input AND, NAND, OR and NOR succeed at 94.94%, 94.94%, 95.85% and 95.87% respectively on COTS DDR4.",
     "grounded", "paraphrase", "PHASE0 §1 table", "high", "Order remapped correctly."),
    ("fcdram:abstract", "In-DRAM bitwise operation success on COTS DDR4 depends strongly on temperature and on the stored data pattern.",
     "contradicted", "direction_reversal", "PHASE0 §7 ('per-temperature, per-data-pattern')", "high",
     "Excerpt: data pattern 'only slightly' affects; 'highly resilient' to temperature (<=1.66%)."),
    ("fcdram:abstract", "COTS DDR4 chips can execute a functionally complete set of Boolean operations, including NOT, NAND and NOR.",
     "grounded", "paraphrase", "PHASE0 §3.3", "high", "Stated."),
    ("fcdram:abstract", "Before this work, demonstrations on commercial DRAM chips did not provide a functionally complete set of operations.",
     "grounded", "paraphrase", "PHASE0 §1 intro", "high", "Stated."),
    ("fcdram:abstract", "Bitwise operation success varies by at most 1.66% when COTS DDR4 temperature rises from 50C to 95C.",
     "grounded", "paraphrase", "LEDGER c/049", "high", "Stated."),
    # --- RACAM --------------------------------------------------------------------------------
    ("racam:abstract", "RACAM adds dedicated locality buffers, bit-serial processing elements and popcount reduction units to the DRAM, so it is not a commodity-DRAM technique.",
     "grounded", "paraphrase", "LEDGER c/048 / PHASE0 §2", "medium",
     "'Enhancing DRAM' with dedicated units; 'not commodity' is a light inference."),
    ("racam:abstract", "RACAM reports 9x to 102x speedups over GPUs for end-to-end LLM inference.",
     "grounded", "paraphrase", "PHASE0 §2", "high", "Stated."),
    ("racam:abstract", "RACAM is the first in-DRAM bit-serial architecture.",
     "weakened", "drop_caveat", "PHASE0 §2 (quote truncated)", "medium",
     "Source: 'first in-DRAM bit-serial architecture WHICH uses dedicated locality buffers...'; the excerpt itself mentions existing bit-serial DRAM-PIM works."),
    # --- algorithmic --------------------------------------------------------------------------
    ("matmulfree:abstract", "MatMul-free language models are ternary-weight LLMs.",
     "unsupported", "absent_detail", "PHASE0 §2 ('algorithmic ternary/binary LLMs')", "high",
     "Excerpt never mentions ternary weights."),
    ("bitnet:abstract", "BitNet b1.58 2B4T uses ternary {-1, 0, +1} weights with 8-bit per-token absmax activations.",
     "unsupported", "absent_detail", "PHASE0 §3 / LEDGER c/050", "high",
     "True of the model, but this excerpt says nothing about weight or activation precision."),
    ("bitnet:abstract", "BitNet b1.58 2B4T is a 2-billion-parameter model trained on 4 trillion tokens.",
     "grounded", "paraphrase", "PHASE0 sources", "high", "Stated."),
    # --- DRAM Bender --------------------------------------------------------------------------
    ("drambender:abstract", "DRAM Bender supports the Xilinx Alveo U200 as a DDR4 test platform.",
     "unsupported", "absent_detail", "LEDGER c/047", "high",
     "Excerpt: five FPGAs with DDR4/DDR3 support, none named. Ledger grounded it against the README, not this excerpt."),
    ("drambender:abstract", "DRAM Bender exposes C++ and Python programming interfaces for writing DRAM experiments.",
     "grounded", "paraphrase", "PHASE0 §4 table", "high", "Stated."),
    ("drambender:abstract", "SoftMC, the earlier FPGA DRAM-testing infrastructure, supports only DDR3 and is deprecated.",
     "unsupported", "absent_detail", "PHASE0 §4", "high", "SoftMC is not named in the excerpt."),
    # --- misc ---------------------------------------------------------------------------------
    ("count2multiply:abstract", "Count2Multiply's high-radix counting was validated in experiments on real commodity DRAM chips.",
     "unsupported", "absent_detail", "PHASE0 §1 table ('Real-chip + analysis')", "medium",
     "Excerpt describes a technology-agnostic design applied to DRAM; no real-chip experiments mentioned."),
    ("survey:abstract", "The 2024 memory-centric computing survey reports a 98.37% NOT success rate and 99.98% multi-row copy reliability on COTS DRAM.",
     "unsupported", "absent_detail", "PHASE0 source 5", "high", "No figures in the excerpt."),
    ("survey:abstract", "Real commercial DRAM chips can perform functionally-complete bulk-bitwise computation without modifying the chip or its interface.",
     "grounded", "paraphrase", "PHASE0 §1", "high", "Stated."),
    ("rowclone:abstract", "RowClone performs bulk copy and initialization operations entirely inside main memory.",
     "grounded", "paraphrase", "PHASE0 §1 / BRIEF", "high", "Stated."),
]


def build():
    ex = excerpts()
    out = []
    for k, (key, claim, label, transform, origin, conf, note) in enumerate(CLAIMS):
        src_id, text = ex[key]
        out.append({"real_id": f"real-{k:02d}", "source_id": src_id, "excerpt_key": key, "claim": claim,
                    "excerpt": text, "label": label, "transform": transform, "origin": origin,
                    "label_confidence": conf, "note": note})
    return out


if __name__ == "__main__":
    rows = build()
    from collections import Counter
    print(len(rows), Counter(r["label"] for r in rows), Counter(r["label_confidence"] for r in rows))
    for key, (s, t) in excerpts().items():
        print(f"{key:26s} {len(t.split()):4d} words")
