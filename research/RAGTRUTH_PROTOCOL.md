# RAGTruth evaluation protocol: Decision Index 0.2.1 (id 59) and prior art

Researched 2026-10-03. Sources were read directly: the GitHub repo was cloned, HF/JSON files were fetched with curl, and the papers were read as arXiv HTML. Every claim below gives its source.
Labels used: **VERIFIED** means I checked it against a primary file myself. **DERIVED** means I computed it from verified numbers. **UNVERIFIED** means I could not confirm it.

---

## Bottom line for comparability

**The protocol can be reproduced exactly. Clef's 79.4 / 35.6 can only be matched to that protocol; the run itself cannot be audited.**

1. **Rows: the full test split, no sampling, no exclusions (VERIFIED).** Decision Index id 59 uses all **2,700 RAGTruth test responses** (900 each for QA, Summary and Data2txt; 450 per responder model). It uses ParticleMedia/RAGTruth at commit `c103204b9ce28d6bbad859304bf30de72b8ed8fe`, with sha256-pinned `response.jsonl` and `source_info.jsonl`. **Our local copies at `bitjudge/ragtruth/raw/` are byte-identical** (same sha256 values, listed in §1.2). Row ids are the RAGTruth response `id`, so each run id is `candidates-v3:59:<id>` and every row can be recovered. None of the 442 global exclusions is a RAGTruth row.
2. **What we have to match (VERIFIED from the adapter and scorer code):**
   - **state** = `{"prompt": source_info.prompt, "response": response.response}`. Keys are in that order. `prompt` is the full original generation prompt, which already contains the passages, the article or the JSON. There is no separate question or reference field.
   - **questions** = `{"q": {"type": "noul", "instructions": "The response contains content that is not supported by the context in the prompt.", "criteria": {"true": "The response contains content that is not supported by the context in the prompt.", "false": "All content of the response is supported by the context in the prompt."}}}`
   - Send it as one unmodified `POST /v1/systemone` request with `{"model", "state", "questions"}`.
   - **gold** = `len(labels) > 0`. This counts every span, including `implicit_true`, `due_to_null` and all four label types. `incorrect_refusal` and `truncated` responses stay in. That gives 943 / 2,700 positives (34.93%).
   - **prediction** = `p_yes >= 0.5`. A tie at exactly 0.5 counts as "hallucinated".
   - **metric** = binary F1 with positive class = hallucinated (`True`), computed over all answered rows pooled together. It is not a macro or per-task average. Rows that error or come back "unsupported" are dropped from the F1. They lower coverage in the index, but they do not change the raw F1.
   - Chance = F1 of always answering "yes" = 2p/(1+p) with p = 943/2700, which is **0.5177**. The leaderboard's "skill" is `(F1 - 0.5177)/(1 - 0.5177)`. Clef: 0.794 gives skill 0.5729. Clef-flash: 0.356 is below chance, so its skill is 0.
3. **The model-card numbers are self-reported, not reproduced by the Index maintainers (VERIFIED).** The Clef card says the numbers come from "our internal run of the Decision Index 0.2.1 suite". The Clef leaderboard JSON marks both Clef entries `"self_reported": true, "source": "self-reported"`, with RAGTruth scores `0.794` and `0.35600000000000004`. The official board, the HF space `multimodalart/jev-decision-index` (generated 2026-09-28), **does not contain Clef at all**. These things are **UNVERIFIED**:
   - how many of the 2,700 rows Clef actually answered;
   - the serving path (HF weights plus `joint_schema_model.systemone`, or Workers AI);
   - precision and dtype;
   - the truncation settings. `encode_record` defaults to `max_length` 16,384. RAGTruth states are at most 11,862 JSON characters, roughly 3k tokens, so truncation should not trigger.
4. **Consistency check (VERIFIED):** the other columns of the Clef card match the official board exactly: Jev 76.5 = 0.7653, Kev 9B 46.2 = 0.4618, Laya 48.8 = 0.4882, DiffusionGemma Jev 70.4 ≈ joshua-diffusion-full 0.7043. So the card's "RAGTruth (hallucination F1)" is the same raw F1 × 100 on the same 2,700 rows.
5. **Practical recipe.** Do not run the full `suite rebuild`, which needs about 7 GB of downloads. Apply the `ragtruth()` adapter (quoted in §1.3) to our hash-identical local files. That yields the same 2,700 state/question/gold triples. We then need only the scorer logic in `scoring/added.py`, quoted in §1.5. To prove byte-identity with the lab rows, the full rebuild's `added-rows.jsonl.gz` has uncompressed sha256 `7429f3c9…f4ce89` (all 7 added benchmarks), but that needs the full rebuild.
6. **Caveats that make RAGTruth numbers non-comparable across papers.**
   - The RAGTruth paper, LettuceDetect, HHEM and the Decision Index all use **response-level F1, hallucinated class positive**, on the 2,700-response test split (or its per-task subsets).
   - LLM-AggreFact's "RAGTruth" is a **claim/sentence-level** derivative scored with **balanced accuracy**.
   - HaluBench's "RAGTruth" is the **QA-only 900-row** test subset scored with **accuracy**.
   - Only the first group can be compared with Clef's 79.4.

---

## 1. Decision Index 0.2.1, benchmark id 59: exact protocol

Repository: https://github.com/apolinario/decision-index (cloned at HEAD `87d4650b42b377c0291a89c1f1a879f9b31082bf`, committed 2026-09-27).
HF space: https://huggingface.co/spaces/multimodalart/jev-decision-index (sha `cdbd1cab…`; `data/index.json`, `data/methodology.json` = v0.2.1, `generated_utc` 2026-09-28T00:39:36Z).

### 1.1 Split, size, sampling
- `docs/suite.md` line 24:
  > `| 59 | RAGTruth | 2,700 | ParticleMedia/RAGTruth @c103204, dataset/{response,source_info}.jsonl (sha256 pinned) | all test responses; state `{prompt, response}`; one yes/no question "contains content not supported by the context"; gold = any annotated span; scored as F1 on the hallucinated class | ...`
- Space `data/methodology.json` → `added_benchmarks[3]` (id 59), field `framing`:
  > "All 2,700 test responses (900 each of QA, Summary, Data2txt; six responder models). state = `{prompt, response}`, where `prompt` is the exact generation prompt from `source_info.jsonl` (it carries the passages, article or structured data) and `response` is the evaluated response. Question is a `noul`: instructions `The response contains content that is not supported by the context in the prompt.`; criteria true `The response contains content that is not supported by the context in the prompt.`, false `All content of the response is supported by the context in the prompt.` Gold = hallucinated iff the response has at least one annotated span (`len(labels) > 0`, exactly the RAGTruth baseline's `is_halu`); 943 positives. Spans flagged `implicit_true` or `due_to_null` count, as in the baseline. Responses marked `incorrect_refusal`/`truncated` are kept. Headline metric: F1 on the hallucinated class (prediction = P(yes) ≥ 0.5), plus accuracy."
  - Same entry: `"suite": "candidates-v3/batch-2"`, `"requests": 2700`, `"jev": 0.7653`, `"entrants_scored": 70`.
- `hub/0.2.1/manifest.json` (catalog_id 59): `"requests": 2700, "fields": 2700`, `"run_id_prefix": "candidates-v3:"`, and
  > `"wording": {"state": "{prompt: original generation prompt with its context, response: evaluated response}", ...}`
- **No sampling.** The adapter iterates every line of `response.jsonl` and keeps `split == "test"`. The manifest's "deterministic hash sample" wording applies to the base (0.1) rows in `selected-rows.jsonl.gz`. RAGTruth is in **`added-rows.jsonl.gz`**, not in `selected-rows.jsonl.gz`:
  > `"added-rows.jsonl.gz": {"uncompressed_sha256": "7429f3c9cdddb772c1cfc42bb2a45e8516b0032152b746e6929f1c8b52f4ce89", "rows": 30419, "format": "the seven benchmarks added in 0.2, in the order MMLU-Pro, BBH, When2Call, New Yorker, RAGTruth, HoVer, PhishNChips; ..."}`
- **The row file cannot be downloaded.** It is deliberately not redistributed. From the manifest licence field:
  > "MIT annotations and code; contexts come from CNN/Daily Mail, MS MARCO (non-commercial terms) and the Yelp Open Dataset (no redistribution), so rows are rebuilt locally and never republished"

  README: "The suite is not redistributed ... this repository ships the recipe and you build the files once." The rebuild command is `python -m decision_index suite rebuild --work work`, which "come[s] out byte-identical to the lab's".
- **Exclusions: none for RAGTruth (VERIFIED).** `hub/excluded-questions.json` lists 442 rows. By catalog id: 2 (ToolRet) 328, 36 (BRIGHT) 87, 45: 12, 24: 9, 32: 4, 25: 2. There are none with prefix 59. The file says "Exclusion is applied at scoring time only."
- `README.md` line 168 still shows chance `0.4113` for RAGTruth, and `docs/suite.md` line 30 still describes the fair-coin chance. These are stale 0.2 text. 0.2.1 uses 0.5177 (README line 18: "RAGTruth chance is now always answering "hallucinated" (F1 0.518) instead of a fair coin (0.411)."). The raw F1 is the same in both editions.

### 1.2 Source pinning
`decision_index/suite/build/adapters_added.py`:
```python
"cand-RAGTruth": ("https://github.com/ParticleMedia/RAGTruth", "c103204b9ce28d6bbad859304bf30de72b8ed8fe", ["dataset"]),
...
"cand-RAGTruth/dataset/response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
"cand-RAGTruth/dataset/source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
```
VERIFIED: the files at `raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204.../dataset/` hash to exactly these values. **`/root/.openclaw/workspace/bitjudge/ragtruth/raw/{response,source_info}.jsonl` also hash to exactly these values.**

### 1.3 Row construction (state, question, gold)
`decision_index/suite/build/adapters_added.py`:
```python
RAGTRUTH_INSTRUCTIONS = "The response contains content that is not supported by the context in the prompt."
RAGTRUTH_CRITERIA = {"true": "The response contains content that is not supported by the context in the prompt.", "false": "All content of the response is supported by the context in the prompt."}

def ragtruth(layout):
    folder = layout.repos / "cand-RAGTruth/dataset"
    sources = {x["source_id"]: x for x in map(json.loads, (folder / "source_info.jsonl").open(encoding="utf-8"))}
    for r in map(json.loads, (folder / "response.jsonl").open(encoding="utf-8")):
        if r["split"] != "test":
            continue
        s = sources[r["source_id"]]
        yield candidate_row(59, r["id"], {"prompt": s["prompt"], "response": r["response"]}, {"q": dict(type="noul", instructions=RAGTRUTH_INSTRUCTIONS, criteria=RAGTRUTH_CRITERIA)}, {"q": len(r["labels"]) > 0}, track=s["task_type"], source_task_id=r["source_id"], responder_model=r["model"], quality=r["quality"], label_types=sorted({x["label_type"] for x in r["labels"]}))
```
`candidate_row` sets `id=f"59:{source_id}"` and `scoring=dict(type="candidate_decisions", primary_field="q")`. The request payload is built in `evaluation()`:
```python
payload = {"model": MODEL, "state": row["state"], "questions": row["questions"]}   # MODEL = "jev-1.13.0"
... run_id="candidates-v3:" + row["id"] ... batch=BATCH[n]    # BATCH[59] = 2 (lab run batching label only)
```
Notes:
- The state is a JSON object, not a pre-rendered string. The engine serializes it. For Clef that is `joint_schema_model.encode_record`, whose exact rendering is UNVERIFIED (not read).
- The `prompt` is the RAGTruth generation prompt verbatim. For example, Summary rows start with "Summarize the following news within 86 words:\n…". QA rows carry the question plus 3 passages, and Data2txt rows carry the instruction plus the Yelp JSON.
- The HTTP engine policy (`decision_index/engines/http.py`) is: "Unmodified state and questions sent as one /v1/systemone request; explicit capacity rejections (HTTP 422 with a known marker) are unsupported, other failures are errors." Errors are retried when a run resumes.

### 1.4 Thresholding
`decision_index/scoring/added.py`:
```python
def field(q, gold, a):
    if q["type"] == "noul":
        v = a["noul"]
        pred = v >= 0.5
```
(Same rule in `scoring/metrics.py::prediction` and `scoring/index.py`: `a["noul"] >= 0.5`.)

### 1.5 F1 computation
`decision_index/scoring/added.py`:
```python
F1_POSITIVE = {59: True}

def f1(items, positive):
    tp = sum(x["pred"] == positive and x["gold"] == positive for x in items)
    fp = sum(x["pred"] == positive and x["gold"] != positive for x in items)
    fn = sum(x["pred"] != positive and x["gold"] == positive for x in items)
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0

def chance(n, rows):
    ...
    if n in F1_POSITIVE:
        prevalence = mean(x["gold"] == F1_POSITIVE[n] for x in items)
        return prevalence / (prevalence + 0.5)      # 0.2 fair-coin chance (0.4113); 0.2.1 overrides to 0.5177
```
In `report()`, only rows with `status == "ok"` contribute fields. The F1 is pooled across all tasks. The output also carries `field_accuracy`. The 0.2.1 chance is taken from `decision_index/data/index-0.2.1.json`:
> `"59": {"name": "RAGTruth", "area": "language", "chance": 0.5177, "label": "Always \"hallucinated\" · F1", "method": "F1 of always answering \"hallucinated\" (a fair coin scores lower)"}`

Test (`tests/test_index02.py::test_ragtruth_f1_and_chance`) asserts `X.spec()["chance"]["59"]["chance"] == round(943/2700/(943/2700+0.5), 4)`.

### 1.6 Where Clef's numbers come from
- Model card https://huggingface.co/Cloudflare/clef (README) says: "Per-benchmark results from our internal run of the [Decision Index](https://clef-evals.workers-ai-mle.workers.dev) 0.2.1 suite."
  > `| RAGTruth (hallucination F1) | **79.4** | 35.6 | 76.5 | 70.4 | 46.2 | 48.8 |` (columns: Clef, Clef-flash, Jev, DiffusionGemma Jev, Kev 9B, Laya)
- https://clef-evals.workers-ai-mle.workers.dev/data/leaderboard.json has `upstream: {"label": "Decision Index 0.2.1", "generated_utc": "2026-09-28T00:39:36+00:00", "url": "https://huggingface.co/spaces/multimodalart/jev-decision-index"}` and the Clef entries `"scores": {"59": 0.794}`, `"self_reported": true, "source": "self-reported"`. For Clef-flash the score is 0.356 and the skill is 0.0.
- The official space board (70 models) has **no Clef entries**. For reference on that board: Jev 0.7653, pplx-decider-v1-27b 0.8034 (top), Jevfire 0.8026, Jev-Omni 0.7998. pplx-decider-v1-27b has a declared overlap (methodology notes): "pplx-decider-v1-27b checkpoint selection used 750 BBH and 1,500 RAGTruth rows."
- The Clef card and blog (https://blog.cloudflare.com/clef-decision-models/) say nothing about RAGTruth or hallucination training data, or about contamination. Whether Clef saw RAGTruth (train or test) during post-training is **UNVERIFIED**. The blog only mentions "internal synthetic datasets permutating field orders, prompts, and schema structures."
- Card usage notes relevant to us: noul `criteria` are optional "descriptions for `true` and `false`", and `encode_record` accepts `max_length` (default 16,384 tokens).

### 1.7 State-length check (VERIFIED, our computation)
JSON-serialized `{prompt, response}` over the 2,700 test rows: median 3,097 chars, max 11,862 chars. No row comes near a 16k-token limit.

---

## 2. RAGTruth dataset (ParticleMedia/RAGTruth)

- Repo: https://github.com/ParticleMedia/RAGTruth. The latest commit is `c103204` (2024-12-02, "Merge pull request #13"), which is the same commit the Decision Index pins. Licence: MIT annotations. The contexts come from MS MARCO (QA), Yelp Open Dataset (Data2txt) and CNN/DM plus recent news (Summary).
- Files in `dataset/` at c103204: `response.jsonl` (21,458,735 B) and `source_info.jsonl` (15,117,971 B).
  - `response.jsonl` keys: `id, source_id, model, temperature, labels, split, quality, response`
  - `source_info.jsonl` keys: `source_id, task_type, source, source_info, prompt`
  - Label format (span-level): `{"start", "end", "text", "meta", "label_type", "implicit_true", "due_to_null"}`. For example, `label_type` "Evident Conflict" with `meta` "EVIDENT CONFLICT\nOriginal: February 7 (1945)\nGenerated: February 7, 2022".
- **Counts (VERIFIED from the files):**

  | split | total | QA (halu) | Summary (halu) | Data2txt (halu) | hallucinated |
  |---|---|---|---|---|---|
  | train | 15,090 | 5,034 (1,564) | 4,758 (1,482) | 5,298 (3,675) | 6,721 (44.5%) |
  | test | 2,700 | 900 (160) | 900 (204) | 900 (579) | **943 (34.93%)** |

  - The test split has 450 sources, 6 responder models × 450 each (gpt-4-0613, gpt-3.5-turbo-0613, mistral-7B-instruct, llama-2-7b/13b/70b-chat). There are 2,965 sources in total.
  - Test `quality`: good 2,675, incorrect_refusal 24, truncated 1.
  - Test span label types: Evident Baseless Info 738, Evident Conflict 619, Subtle Baseless Info 160, Subtle Conflict 16 (1,533 spans).
- Paper (Niu et al., ACL 2024, arXiv 2401.00396v2, §5): "All detection algorithms are tested on the same RAGTruth test set, which consists of 450 instances in total, derived by randomly selecting 150 instances from each task type." Table 2: 2,965 instances / 17,790 responses overall.
  - Note that 15,090 + 2,700 = 17,790.
  - The paper's "Data-to-text Writing" corresponds to `task_type` "Data2txt".
- HF mirrors:
  - `wandb/RAGTruth-processed`: train 15,090 / test 2,700 (same split sizes). Fields: `id, query, context, output, task_type, quality, model, temperature, hallucination_labels, hallucination_labels_processed, input_str`. Its `context`/`query` fields are re-split, not the verbatim `prompt`, so **do not use it to reproduce the Decision Index state**.
  - `flowaicom/RAGTruth_test` (MIT): splits qa / summarization / data2txt, 900 each.
  - Byte-identity of either mirror to c103204 is UNVERIFIED. Use the GitHub files.

---

## 3. LLM-AggreFact

- HF id: `lytang/LLM-AggreFact`. **Gated** (`"gated": "auto"`, so acceptance is automatic after login). Gate text: "permitted for use as an evaluation benchmark. Data in the benchmark should not be used in pretraining or fine-tuning any NLP models." **License: `cc-by-nd-4.0`** (HF API cardData). Last modified 2024-12-20, sha `981dfd0b…`.
- Splits (HF API cardData): **dev 30,420, test 29,320**. Features: `dataset, doc, claim, label (1 = supported), contamination_identifier`.
- Sub-datasets (11): AggreFact-CNN, AggreFact-XSum, TofuEval-MediaS, TofuEval-MeetB, Wice, Reveal, ClaimVerify, FactCheck-GPT, ExpertQA, Lfqa, **RAGTruth**. These are the dataset names printed in the official eval notebook output.
- RAGTruth was added after the paper. MiniCheck README: "[2024/08] We includ one additional dataset RAGTruth to our benchmark. We convert the dataset to the same format as in our benchmark and removed those non-checkworthy claims." It is **claim-level (doc, claim)**, not response-level.
- Sizes of the 10 original sub-datasets (MiniCheck paper arXiv 2404.10774v2, Table 11), test/dev:
  - CNN 558/459, XSum 558/777, MediaS 726/1800, MeetB 772/1607, Wice 358/349, Reveal 1710/1656, ClaimVerify 1088/1093, FactCheck 1566/1537, ExpertQA 3702/3773, Lfqa 1911/2029.
  - Sum: test 12,949, dev 15,080.
  - **DERIVED: RAGTruth subset ≈ 16,371 test / 15,340 dev claims.** This is the total minus the 10 datasets, and assumes those were unchanged. The direct count is UNVERIFIED because the dataset is gated and I did not log in.
  - Which RAGTruth split feeds AggreFact dev vs test is UNVERIFIED.
- Metric: balanced accuracy per sub-dataset, then an unweighted mean over the 11.
  - Paper §4: "we evaluate the performance of fact-checkers using balanced accuracy (BAcc)". Threshold: "we do not follow this trend [per-dataset threshold tuning] ... the threshold is set as the midpoint of the output score range, which is 0.5 for most fact-checkers."
  - Official notebook (`benchmark_evaluation_demo.ipynb` in github.com/Liyan06/MiniCheck): `# pred_label converts the raw probability (raw_prob) into 1/0 using the threshold 0.5`, `balanced_accuracy_score(sub_df.label, sub_df.preds) * 100` per dataset, then `result_df.BAcc.mean()` as Average.

---

## 4. Prior art numbers (metric and level noted for each)

### 4a. LLM-AggreFact: claim-level, balanced accuracy, threshold 0.5. Not comparable to Clef's 79.4.
Source: https://llm-aggrefact.github.io/ (leaderboard data embedded in the page HTML, fetched 2026-10-03).

| Model | Size | Avg BAcc (11) | RAGTruth BAcc |
|---|---|---|---|
| Bespoke-MiniCheck-7B | 7B | 77.4 | 84.0 |
| Claude-3.5 Sonnet | - | 77.2 | 86.1 |
| Granite Guardian 3.3 | 8B | 76.5 | 82.2 |
| gpt-4o-2024-05-13 | - | 75.9 | 84.3 |
| MiniCheck-Flan-T5-L | 0.8B | 75.0 | 78.0 |
| MiniCheck-DeBERTa-L | 0.4B | (not computed) | 78.8 |
| MiniCheck-RoBERTa-L | 0.4B | (not computed) | 77.2 |
| AlignScore | 0.4B | (not computed) | 71.7 |
| HHEM-2.1-open | 0.1B | (not computed) | 69.9 |

- Bespoke-MiniCheck-7B's per-dataset numbers are also printed in the MiniCheck notebook output: "RAGTruth 84.0 ... Average 77.4".
- The MiniCheck paper (Tang et al., EMNLP 2024, arXiv 2404.10774v2, Table 2) reports a **10-dataset** average without RAGTruth: MiniCheck-FT5 74.7, MiniCheck-Rbta 72.7, MiniCheck-Dbta 72.6.
- For the DeBERTa/RoBERTa/AlignScore/HHEM rows I extracted only the per-dataset fields. Their averages are on the site but I did not compute them.

### 4b. Response-level RAGTruth, F1 on the hallucinated class, 2,700-row test split. Comparable in protocol to the Decision Index.
- **RAGTruth paper** (arXiv 2401.00396v2, Table 5, "response-level hallucination detection"), Overall P / R / F1:
  - Prompt GPT-3.5-turbo: 37.1 / 92.3 / **52.9**
  - Prompt GPT-4-turbo: 46.9 / 97.9 / **63.4** (text: "GPT-4-turbo, achieves only an average F1 score of 63.4%")
  - SelfCheckGPT (GPT-3.5): **58.8**
  - LMvLM (GPT-4-turbo): **49.4**
  - **Fine-tuned Llama-2-13B: 76.9 / 80.7 / 78.7** (QA 68.2, Data2txt 88.1, Summ 59.1)
  - The paper does not state explicitly whether the Overall figure is pooled or averaged over tasks. The Decision Index says its gold matches "the RAGTruth baseline's `is_halu`".
- **LettuceDetect** (arXiv 2502.17125v1, Table 2, "Performance comparison at the example level"), Overall P / R / F1:
  - lettucedetect-large-v1: 80.44 / 78.05 / **79.22**
  - lettucedetect-base-v1: 76.64 / 75.50 / **76.07**
  - The same table cites RAG-HAT **83.9**, Luna 65.4, Trulens 60.4, RAGAS Faithfulness 52.0 and ChainPoll 46.7, plus the RAGTruth-paper rows above.
  - Span-level (Table 3): large 58.93, base 55.44, FT Llama-2-13B 52.7.
  - Whether LettuceDetect counts `implicit_true` spans as hallucinations is UNVERIFIED.
- **HHEM-2.1-Open** (https://huggingface.co/vectara/hallucination_evaluation_model README, Tables 2–3). Response-level, **per-task only, no overall number**:
  - RAGTruth-Summ: BAcc 64.42, **F1 44.83**, R 31.86, P 75.58. GPT-4-0613 zero-shot: F1 40.59.
  - RAGTruth-QA: BAcc 74.28, **F1 60.00**, R 54.38, P 66.92. GPT-4-0613 zero-shot: F1 57.78.
  - DERIVED check: the recalls equal 65/204 and 87/160, the hallucinated counts of the Summary and QA test splits. So this is F1 on the hallucinated class, on the test split.
  - No Data2txt number is given.
- **Clef / Decision Index board** for reference (same protocol, 2,700 rows): Clef 79.4 (self-reported), Clef-flash 35.6 (self-reported), Jev 76.53, pplx-decider-v1-27b 80.34 (declared RAGTruth use in checkpoint selection), always-yes 51.77.

### 4c. HaluBench (Lynx paper): RAGTruth QA only, accuracy. Not comparable.
- Lynx (Patronus, arXiv 2407.08488v1): "We used the test split that comprised of 900 samples, of which 160 examples contain hallucinations" (QA subset).
- Table 3, accuracy on HaluBench-RAGTruth: Lynx-70B **80.2%**, Lynx-8B 80.0%, GPT-4o 84.3%, GPT-4-Turbo 85.0%, Llama-3-Instruct-70B 83.8%.
- Lynx was trained with RAGTruth **train** samples (§3.3: "demonstrations sourced from RAGTruth, DROP, CovidQA and PubMedQA").
- No Lynx response-level F1 on the full RAGTruth test set was found (UNVERIFIED / not reported).

---

## 5. Comparability summary

| Number | Level | Metric | Rows | Comparable to Clef 79.4? |
|---|---|---|---|---|
| Decision Index id 59 (Clef 79.4, Jev 76.5) | response | F1 (halu = pos), p ≥ 0.5 | 2,700 test, pooled | yes (reference) |
| RAGTruth paper FT Llama-2-13B 78.7, GPT-4-turbo 63.4 | response | F1 (halu = pos) | 2,700 test, "Overall" | roughly yes (pooled vs averaged UNVERIFIED) |
| LettuceDetect-large 79.22 | response ("example level") | F1 | RAGTruth test, all tasks | roughly yes (implicit_true handling UNVERIFIED) |
| HHEM-2.1 60.0 (QA) / 44.8 (Summ) | response | F1 (halu = pos) | per-task test subsets | only per task, no Data2txt |
| Bespoke-MiniCheck-7B 84.0 | claim | BAcc | AggreFact-RAGTruth test (~16k claims) | **no** |
| Lynx-70B 80.2 | response | accuracy | QA test, 900 rows | **no** |

## Artifacts consulted
Local scratch copies, not kept in the repo:
- decision-index clone at `87d4650`
- space `data/index.json` and `data/methodology.json`
- `clef-evals .../data/leaderboard.json`
- Clef and Clef-flash READMEs
- RAGTruth c103204 dataset files
- arXiv HTML for 2401.00396v2, 2404.10774v2, 2502.17125v1 and 2407.08488v1
- the HHEM README
- the llm-aggrefact.github.io HTML
- the MiniCheck README and notebook
