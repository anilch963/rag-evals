# rag-evals

Learning **RAG evaluation** one concept at a time. Each concept lives on its own branch and builds on the one before it.

## Roadmap (one branch per concept)

| # | Branch | Concept | Needs an LLM? |
|---|--------|---------|---------------|
| 01 | `01-retrieval-metrics` | Golden dataset + Hit Rate, Precision@k, Recall@k, MRR, MAP, NDCG | No |
| 02 | `02-dense-vs-sparse` | Compare BM25 vs embeddings vs hybrid with the same metrics | Embeddings only |
| 03 | `03-generation-metrics` | Faithfulness, answer relevancy, correctness (LLM-as-judge from scratch) | Yes |
| 04 | `04-context-metrics` | Context precision / context recall (claim-level) | Yes |
| 05 | `05-ragas` | Same metrics with the RAGAS library, compare to our versions | Yes |
| 06 | `06-deepeval` | DeepEval + pytest-style assertions for RAG | Yes |
| 07 | `07-synthetic-testset` | Generating a golden dataset with an LLM | Yes |
| 08 | `08-judge-calibration` | Checking the judge itself: agreement with human labels | Yes |
| 09 | `09-ci-regression` | Eval gates in GitHub Actions (fail the build if scores drop) | Optional |
| 10 | `10-tracing-observability` | Langfuse / LangSmith traces + online evals | Yes |

---

## Branch 01: Retrieval metrics

### Why start here?
A RAG answer can only be as good as the context it was given. If the retriever misses the right document, no LLM can fix it. So **retrieval is measured first**, separately from generation. These metrics come from classic information retrieval, need no API keys, and are cheap enough to run on every commit.

### Golden dataset
`data/eval_dataset.json` holds the ground truth for each question:

```json
{"qid": "q04", "question": "How does hybrid search merge dense and keyword results?",
 "relevant": {"doc_06": 3, "doc_05": 2, "doc_03": 1}}
```

`relevant` maps doc id to a **relevance grade** (3 = perfect, 2 = useful, 1 = partial). Binary metrics treat any grade > 0 as relevant; NDCG uses the grades.

### The metrics

Example used below: retrieved = `[A, B, C, D, E]`, relevant = `{A, C, F}`

| Metric | Formula | Example | What it tells you |
|---|---|---|---|
| **Hit Rate@k** | 1 if any relevant doc in top k | @1 = 1 | Did we find *anything* useful? |
| **Precision@k** | relevant in top k / k | @3 = 2/3 | How much noise reaches the prompt |
| **Recall@k** | relevant in top k / all relevant | @5 = 2/3 (F missed) | Did the LLM get *all* the evidence? |
| **MRR** | mean of 1 / rank of first relevant | 1/1 = 1.0 | Is the best doc at the top? |
| **MAP** | mean of average precision | (1/1 + 2/3) / 3 = 0.556 | Are *all* relevant docs ranked early? |
| **NDCG@k** | DCG / ideal DCG, gain = 2^grade − 1, discount = log2(rank+1) | see tests | How close to a perfect ordering, with grades |

**How to choose k:** use the same k your RAG pipeline actually passes to the LLM. If you put the top 5 chunks into the prompt, Recall@5 is the number that matters.

**Precision vs recall trade-off:** raising k raises recall but lowers precision. More context means a better chance of including the answer, but more noise and higher cost for the LLM.

**MRR vs MAP:** MRR looks only at the *first* relevant doc. MAP rewards ranking *every* relevant doc high. Use MAP or NDCG when an answer needs several documents.

### Project layout

```
data/
  corpus.json              15 short docs about RAG
  eval_dataset.json        12 questions with graded relevant doc ids
src/rag_evals/
  metrics/retrieval.py     all metrics, written from scratch
  retriever.py             tiny BM25 retriever (no dependencies)
  evaluate.py              runs the eval, prints a report + failure analysis
tests/
  test_retrieval_metrics.py  hand-computed checks for each metric
```

### Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

pytest -q                                   # 10 tests
python -m rag_evals.evaluate                # report for k = 1, 3, 5
python -m rag_evals.evaluate --k 1 3 5 10 --out results/bm25.json
```

### Results (BM25 baseline)

```
   k |    Hit |   Prec | Recall |   NDCG
------------------------------------------
   1 |  0.833 |  0.833 |  0.569 |  0.833
   3 |  0.833 |  0.361 |  0.681 |  0.797
   5 |  0.833 |  0.233 |  0.708 |  0.808

MRR@5: 0.833    MAP@5: 0.701

Missed entirely (no relevant doc in top 5):
  q06: How can we tell if an answer is invented instead of grounded?
      got ['doc_01', 'doc_09']  expected ['doc_08']
  q11: What should my test set with expected outputs contain?
      got []  expected ['doc_14']
```

### What the results teach
- **Keyword retrieval fails on paraphrases.** q06 means "hallucination" and q11 means "golden dataset", but neither shares words with the right document. This is the *vocabulary mismatch* problem, and it is why Branch 02 adds dense embeddings.
- **The averages hide the story; the failure list tells it.** Always read which queries fail, not only the averages.
- **Recall@1 is low even when Hit@1 is high.** Questions with several relevant docs can't be fully covered by one result.

### Key takeaways
1. Evaluate retrieval separately from generation.
2. A golden dataset (question → relevant doc ids) is the foundation of every later branch.
3. Choose k to match what your pipeline sends to the LLM.
4. Verify every metric by hand once (see the tests) before trusting it.

**Next: `02-dense-vs-sparse`** reuses these exact metrics to compare BM25, embeddings and hybrid search.

---

## Branch 02: Dense vs sparse vs hybrid

### The question
Branch 01 ended with two queries BM25 could not answer at all. Do embeddings fix them, and is combining both even better? The dataset, metrics and k values stay the same and only the retriever changes, so any difference in score comes from the retriever.

### The three retrievers

| Retriever | How it ranks | Strong at | Weak at |
|---|---|---|---|
| **Sparse** (BM25) | Shared words, weighted by rarity | Exact terms: names, ids, error codes | Paraphrases and synonyms |
| **Dense** (embeddings) | Cosine similarity between meaning vectors | Paraphrases and synonyms | Rare terms the model never learned; always returns k docs, even for nonsense |
| **Hybrid** (RRF) | Merges the two rankings | Queries where either one alone would fail | Can be dragged down by its weaker half |

**Reciprocal Rank Fusion** scores each doc as the sum of `1 / (60 + rank)` over both rankings. It uses ranks because raw scores are not comparable: BM25 is unbounded, while cosine similarity never exceeds 1.

```
BM25:  [A, B]      A = 1/61          = 0.0164
Dense: [B, C]      B = 1/62 + 1/61   = 0.0325   <- found by both, so it wins
                   C = 1/62          = 0.0161
```

### New files

```
src/rag_evals/
  dense.py                 embeddings + exact cosine search
  hybrid.py                Reciprocal Rank Fusion, from scratch
  compare.py               runs all three, prints the comparison
tests/
  test_dense_vs_sparse.py  uses tiny hand-made vectors, no model download
```

`evaluate.py` and the metrics are unchanged: anything with `.retrieve(query, k)` can be evaluated.

### Run it

```bash
pip install -r requirements.txt             # now includes sentence-transformers (pulls in torch)
pip install -e .

pytest -q                                   # 18 tests
python -m rag_evals.compare                 # first run downloads all-MiniLM-L6-v2 (~90 MB)
python -m rag_evals.compare --rrf-k 0       # change how RRF weighs top ranks
python -m rag_evals.compare --model BAAI/bge-small-en-v1.5 --out results/bge.json
```

The model runs locally, so no API key is needed.

### Results (all-MiniLM-L6-v2, `*` = best)

```
metric       |    bm25 |   dense |  hybrid
------------------------------------------
Hit@1        |  0.833  |  1.000* |  0.917
Recall@1     |  0.569  |  0.736* |  0.653
NDCG@1       |  0.833  |  0.929* |  0.917
Recall@5     |  0.708  |  0.931* |  0.917
NDCG@5       |  0.808  |  0.955* |  0.945
MRR@5        |  0.833  |  1.000* |  0.944
MAP@5        |  0.701  |  0.917* |  0.861

Head to head on NDCG@5
  bm25 vs dense: 2 wins ['q04', 'q09'], 7 ties, 3 losses ['q06', 'q10', 'q11']
  bm25 vs hybrid: 0 wins [], 8 ties, 4 losses ['q04', 'q06', 'q10', 'q11']
  dense vs hybrid: 1 wins ['q06'], 9 ties, 2 losses ['q04', 'q09']
```

### What the results teach
- **Dense fixes the vocabulary mismatch.** q06 ("invented" → hallucination) and q11 ("test set" → golden dataset) go from missed entirely to rank 1.
- **Hybrid is not automatically better.** On q06, BM25 returns two wrong docs. Dense has them too, at ranks 3 and 7, so RRF sees agreement and pushes the right doc from rank 1 to rank 3. Fusion helps when *both* retrievers are reasonable.
- **The average and the head to head disagree.** Dense has the higher NDCG@5, yet hybrid beats it on 2 queries and loses on 1. That single loss (1.0 → 0.5) outweighs both small wins.
- **Hit Rate and MRR can hide a wrong order.** Dense scores a perfect MRR, but on q09 it puts the grade-1 doc (NDCG) first and the grade-3 doc (MRR) third. Only NDCG uses the grades, so only NDCG notices.

### Don't over-read these numbers
- **12 queries is tiny.** One query is worth 0.083 of Hit Rate, so dense vs hybrid (0.955 vs 0.945) is not a real difference. The gap between BM25 and the other two comes mostly from q06 and q11.
- **The dataset decides the winner.** It has no queries for product codes, error ids or rare names, which is where BM25 usually wins. Before choosing a retriever for a real system, the golden dataset must contain the kinds of query real users send.
- **Don't tune on the test set.** `--rrf-k 0` lifts hybrid's NDCG@5 to 0.961, above dense, but picking it *because* of that score is overfitting to 12 questions.

### Key takeaways
1. Change one thing at a time: same data, same metrics, different retriever.
2. Compare per query, not only on averages.
3. Hybrid is a hypothesis to test on your own data, not a default upgrade.

**Next: `03-generation-metrics`** moves from "did we find the right docs?" to "is the answer any good?"

---

## Branch 03: Generation metrics (LLM-as-judge)

### The question
Branches 01 and 02 asked "did we find the right documents?" Now the LLM has written an answer: is it any good? There is no list of correct ids to compare with any more, only free text, so a second LLM acts as the **judge**.

### Three metrics, three comparisons

| Metric | Compares the answer with | Question it answers | Needs a reference answer? |
|---|---|---|---|
| **Faithfulness** | the retrieved context | Did the LLM make anything up? | No |
| **Answer relevancy** | the question | Did it address what was asked? | No |
| **Answer correctness** | the reference answer | Is it actually right? | Yes |

The first two need no ground truth, so they also work on live traffic. Correctness needs a golden dataset, so `data/eval_dataset.json` now has a `reference` answer for every question.

### You need all three
Each one is blind to something the others catch:

| Situation | Faithfulness | Relevancy | Correctness |
|---|---|---|---|
| Grounded, on topic and right | high | high | high |
| Right, but from the LLM's memory instead of the context | **low** | high | high |
| Faithfully repeats an outdated document | high | high | **low** |
| True and grounded, but not what was asked | high | **low** | **low** |
| "I don't know" | n/a | **low** | **low** |

These five cases are in `data/judge_probes.json`, as answers written by hand with a known flaw.

### How they are computed
**Never ask a judge to "rate this from 1 to 10".** Such scores drift and you cannot check them. Ask small yes/no questions and do the arithmetic in Python.

**Faithfulness** = supported claims / all claims
```
Answer:   "MRR averages reciprocal ranks and was invented in 1950."
Claims:   1. MRR averages reciprocal ranks.   -> in the context      yes
          2. MRR was invented in 1950.        -> not in the context  no
Score:    1/2 = 0.5
```

**Answer correctness** = F1 over claims, checked in both directions
```
precision = answer claims backed by the reference     (nothing wrong added)
recall    = reference claims covered by the answer    (nothing important missing)
```

**Answer relevancy** = works backwards. The judge sees only the answer and guesses 3 questions it could belong to. The score is their mean cosine similarity to the real question, using Branch 02's embeddings. An answer that dodges the question scores 0.

### New files

```
data/
  judge_probes.json        five answers with known flaws, to test the judge
  eval_dataset.json        + a reference answer per question
src/rag_evals/
  llm.py                   the only file that knows about Claude
  generator.py             the G in RAG: question + documents -> answer
  metrics/generation.py    the three metrics and the judge prompts
  evaluate_generation.py   runs the probes or the full pipeline
tests/
  test_generation_metrics.py  scripted judge: free, offline, deterministic
```

### Run it

The tests need no credentials. The other two commands call Claude and cost money, so sign in first with `ant auth login` (the Anthropic CLI), or set `ANTHROPIC_API_KEY`:

```bash
export ANTHROPIC_API_KEY=...                # PowerShell: $env:ANTHROPIC_API_KEY = "..."
```

```bash
pip install -r requirements.txt
pip install -e .

pytest -q                                                    # 36 tests, no LLM calls
python -m rag_evals.evaluate_generation probes               # 1. can the judge be trusted?
python -m rag_evals.evaluate_generation pipeline --limit 2   # 2. cheap trial run
python -m rag_evals.evaluate_generation pipeline --out results/generation.json
```

Scoring one answer takes up to 6 judge calls, so the probes make about 27 calls and the full pipeline up to 84. Each run prints its token usage.

### Experiments
- `--retriever bm25`: BM25 finds nothing for q11. Does the LLM say "I don't know", or make something up?
- `--k 1` against `--k 5`: how does less or more context change faithfulness and correctness?
- `--generator-model claude-haiku-5-5`: keep the judge fixed and change only the generator.

### Pitfalls
- **Faithful does not mean correct.** A RAG system that repeats a wrong document scores 1.0 on faithfulness.
- **n/a is not 0.** "I don't know" makes no claims, so faithfulness is undefined and is left out of the mean. Always read the `n` next to a mean: a system that refuses most questions can still show perfect faithfulness.
- **A failed judge call is not 0 either.** Refusals, truncated output and missing verdicts are reported as errors. Counting them as 0 would blame the answer for the judge's mistake.
- **Relevancy has no natural 1.0.** Two differently worded questions rarely have a cosine near 1, so compare systems with each other instead of aiming for an absolute value.
- **Correctness punishes extra detail.** A true fact that the reference leaves out counts as "wrong or extra". Read the failure list before blaming the model.
- **The judge can be biased.** By default the same model writes and grades the answers, and a model may favour its own style. Try a different `--judge-model`. Branch 08 measures how well the judge agrees with humans.
- **Scores vary a little between runs.** Do not treat a small change on 12 questions as an improvement.

### Key takeaways
1. Split a vague judgement into small checks that can each be verified.
2. Combine the metrics to find the cause: low faithfulness points to the generator, while high faithfulness with low correctness points to the retriever or the documents.
3. Test the judge on answers with known flaws before trusting it on real ones.

**Next: `04-context-metrics`** applies the same claim checks to the retrieved context: was it complete, and how much of it was noise?

---

## Branch 04: Context metrics

### The question
Branch 01 could already score retrieval, but someone had to list the relevant documents for every question by hand. That is slow, and the list breaks whenever documents are added or chunked differently. Can we score the retrieved context using only a **reference answer**?

### Two metrics

| Metric | Question it answers | Low score means |
|---|---|---|
| **Context recall** | Is every fact of the reference answer somewhere in the context? | Evidence is missing: the generator must leave it out or make it up |
| **Context precision** | Are the useful documents ranked above the noise? | Useful documents are buried under noise |

No answer is generated. Only the retriever is being tested.

### How they are computed
Split the reference answer into claims, as in Branch 03. Then ask the judge **once** which documents support which claim. Both metrics are arithmetic on that grid:

```
                        doc 1   doc 2   doc 3
Plan costs 20 euros       x               x      found
Includes support                                 missing

context recall    = claims found / all claims  = 1/2               = 0.5
context precision = average precision          = (1/1 + 2/3) / 2   = 0.83
                    (docs 1 and 3 are useful)
```

Context precision reuses Branch 01's `average_precision` unchanged. "Relevant" now means "supports at least one claim" instead of "is on the hand-made list".

### Finding the broken part
Together with Branch 03, the metrics show *where* a RAG system fails:

| Context recall | Faithfulness | Correctness | Look at |
|---|---|---|---|
| **low** | high | **low** | The retriever: the evidence never arrived |
| **low** | **low** | any | The retriever first, then the generator for filling the gap from memory |
| high | **low** | **low** | The generator: it had the evidence and ignored it |
| high | high | high | Nothing. If context precision is low, reranking could still allow a smaller k |

### New files

```
data/
  context_probes.json      seven contexts with a known score, to test the judge
src/rag_evals/
  metrics/context.py       the claim/document grid and the two metrics
  evaluate_context.py      runs the probes, or compares the retrievers
tests/
  test_context_metrics.py  scripted judge: free, offline, deterministic
```

### Run it
Needs the same Claude credentials as Branch 03.

```bash
pytest -q                                                 # 49 tests, no LLM calls
python -m rag_evals.evaluate_context probes               # 1. can the judge be trusted? (7 calls)
python -m rag_evals.evaluate_context compare --limit 2    # 2. cheap trial run
python -m rag_evals.evaluate_context compare --out results/context.json   # up to 48 calls
```

`compare` prints the judge's scores next to Branch 01's id-based scores for the same rankings. The id-based half needs no LLM, and at k = 3 it gives:

| Retriever | Recall (ids) | Precision (ids) | Questions with a precision score |
|---|---|---|---|
| bm25 | 0.68 | 0.91 | 11 of 12 |
| dense | 0.93 | 0.99 | 12 of 12 |
| hybrid | 0.92 | 0.94 | 12 of 12 |

BM25 finds nothing at all for q11, so it has no ranking to score there and that question is left out of its precision. Its 0.91 looks better than it is.

### Claims or document ids?

| | Document ids (Branch 01) | Claims (this branch) |
|---|---|---|
| You must prepare | a list of relevant docs per question | one reference answer per question |
| After re-chunking | labels must be redone | still works |
| Cost per run | free, instant | LLM calls |
| Repeatable | always the same | can vary a little |

Use ids where you have them, for example on every commit. Use claims when labels do not exist, or to check the labels you have. The end of the `compare` report lists every document where the judge and the labels disagree.

### Pitfalls
- **Precision has a blind spot.** It only checks the order, so one useful document followed by nine useless ones still scores 1.0. Read the "useful docs" column to see the noise.
- **The reference answer sets the bar.** Recall only looks for facts that the reference mentions. A short reference is easy to cover, so a high recall may just mean a thin reference.
- **"Labelled, but not needed" is often fine.** Grade 1 documents are related background. They are not needed to support a short reference answer.
- **Judges know too much.** A judge may mark a claim as supported because it is true, not because a document says so. The `judge_knows_better` and `contradiction` probes check for this.

### Key takeaways
1. Context recall is the ceiling for an honest generator: what was not retrieved cannot be answered faithfully.
2. Ask the judge for the raw grid once, then compute as many metrics from it as you like.
3. Measure retrieval and generation separately, or you will fix the wrong half.

**Next: `05-ragas`** runs the same metrics with the RAGAS library and compares them with these versions.

---

## Branch 05: RAGAS

### The question
[RAGAS](https://docs.ragas.io) is a popular library with ready-made versions of the five metrics we just wrote by hand. Does it measure the same thing? And when its number differs from ours, can we explain why?

### A fair comparison
Three things are held constant, so a difference can only come from the metric itself:
- **Same judge.** Two small adapters in `ragas_metrics.py` hand RAGAS our `LLM` and our embedding model.
- **Same answers.** Each answer is generated once, then graded by both.
- **Same formula where possible.** RAGAS' default answer correctness mixes in embedding similarity. We switch that part off (`weights=[1.0, 0.0]`).

### Same names, small differences

| Metric | Formula | What RAGAS does differently |
|---|---|---|
| Faithfulness | same | Does not check that the judge answered for every claim |
| Answer relevancy | same | One call per guessed question (3 calls), we ask for 3 in one call |
| Answer correctness | **different** | One list of TP / FP / FN, we check both directions separately |
| Context recall | same | Splits and checks the reference in one step, we split first |
| Context precision | same | One call per document, asking "was this useful?". We ask which claims it supports |

### Four surprises
Each one is reproduced in `test_ragas.py` by running the real RAGAS code with fixed verdicts:

| Situation | Ours | RAGAS | Why |
|---|---|---|---|
| The answer says in one sentence what the reference says in two, and misses a third fact | 0.80 | 0.67 | RAGAS counts the merged sentence as one hit, we count two facts covered |
| "I don't know", and the judge extracts no statements from it | 0.00 | **1.00** | RAGAS treats "nothing to compare" as a perfect match |
| The judge skips the one claim that is false | error | **1.00** | RAGAS divides by the verdicts it got, not by the claims it asked about |
| "14 days" instead of "30 days", with RAGAS' *default* correctness | 0.00 | up to **0.25** | A quarter of the score is embedding similarity, and the sentences look alike |

None of this makes RAGAS wrong. It makes "answer correctness = 0.8" meaningless unless you also say which version of which library produced it.

### New files

```
src/rag_evals/
  ragas_metrics.py         adapters + the five RAGAS metrics
  evaluate_ragas.py        runs both libraries on the same samples
tests/
  test_ragas.py            real RAGAS code, scripted judge: free, offline
```

### Run it
Needs the same Claude credentials as Branch 03.

```bash
pip install -r requirements.txt                          # adds ragas
pytest -q                                                # 62 tests, no LLM calls
python -m rag_evals.evaluate_ragas probes                # 1. known scores: who gets them right? (about 100 calls)
python -m rag_evals.evaluate_ragas pipeline --limit 2    # 2. cheap trial run (about 40 calls)
python -m rag_evals.evaluate_ragas pipeline --out results/ragas.json   # about 240 calls
```

### How to read the report
- **Mean gap, not means.** If one library scores two questions 1 and 0, and the other 0 and 1, both means are 0.5 while they disagree completely. The mean gap is 1.0 and shows it.
- **Read the listed questions.** The report ends with every large disagreement. Decide by hand who is right: two judges agreeing is not proof either.
- **Some gap is noise.** Judges vary a little between runs. Run twice, and only trust gaps clearly larger than the difference between your own two runs.

### Library or your own?

| | Our versions | RAGAS |
|---|---|---|
| Judge calls per question (k = 3) | 7 | 12 |
| New dependencies | none | about 50 packages |
| Judge forgets a claim | reported as an error | silently changes the score |
| Ready-made metrics | 5 | dozens, including agents and SQL |
| Others recognise the numbers | no | yes |

Use the library for breadth and shared vocabulary. Write your own when you need to explain or control a score.

### Pitfalls
- **RAGAS sends usage data** unless `RAGAS_DO_NOT_TRACK=true`. `ragas_metrics.py` sets it.
- **Pin the version.** A new prompt or default inside the library shifts your scores although your system did not change.
- **Its own Claude setup has a low output limit** (1024 tokens by default in 0.4.4). Reasoning counts towards that limit, so long verdict lists can be cut off. Our adapter avoids this.
- **NaN poisons averages.** RAGAS returns NaN where a metric does not apply. The adapter turns it into `None`, which we leave out.

### Key takeaways
1. A metric's name is not its definition. Read the formula and the prompt before comparing numbers.
2. Never compare scores across libraries, versions or judges. Only compare runs of the same setup.
3. Having written the metrics once by hand, you can now read a library's source and see what it really does.

**Next: `06-deepeval`** turns metrics into pass/fail tests that run with pytest.

---

## Branch 06: DeepEval

### The question
So far every branch produced a **report** that a person has to read. Software tests don't work like that: they are green or red. [DeepEval](https://deepeval.com) brings that to RAG, as a pytest plugin. How do you turn a score into a pass or fail without fooling yourself?

### A metric is a score plus a threshold

```python
assert_test(
    LLMTestCase(input=question, actual_output=answer, expected_output=reference, retrieval_context=contexts),
    [FaithfulnessMetric(threshold=0.8)],
)
```

If a score is below its threshold, the test fails and prints the judge's reason.

### Four kinds of metric

| Kind | Used here for | When to use it |
|---|---|---|
| Built in, by claims | Faithfulness, answer relevancy | The standard RAG questions |
| Built in, by documents | Contextual recall, contextual precision | Testing the retriever |
| **G-Eval** | Directness: "answer first, no filler" | Qualities you can describe but not split into claims |
| **Your own** (`BaseMetric`) | Claim correctness from Branch 03 | Anything the library lacks, or where you want control |

### Same name, third definition

| | Ours | RAGAS | DeepEval |
|---|---|---|---|
| Faithfulness: claim not mentioned in the context | fails | fails | **passes** by default |
| Faithfulness of "I don't know" (no claims) | n/a | n/a | 1.0 |
| Answer relevancy | cosine to the real question | cosine to the real question | share of relevant statements |

The first row matters most. By default, DeepEval's faithfulness only fails claims that **contradict** the context. An answer invented from memory contradicts nothing, so it scores 1.0. `deepeval_metrics.py` sets `penalize_ambiguous_claims=True`, and `test_deepeval.py` shows the same answer scoring 1.0 without it and 0.0 with it.

### Two folders, two kinds of test

| | `tests/` | `evals/` |
|---|---|---|
| Checks | our code | the RAG system and the judge |
| Judge | scripted | real LLM |
| Cost | free, seconds | paid, minutes |
| Same result every time | yes | no |
| Runs with plain `pytest` | yes | no, you have to name the folder |

Inside `evals/`, each question gets a retrieval test and an answer test. `test_retrieval[q04]` red and `test_answer[q04]` green already tells you where to look.

### New files

```
src/rag_evals/
  deepeval_metrics.py      judge adapter, thresholds, G-Eval and custom metric
evals/
  conftest.py              the RAG system and the judge, created once per run
  test_judge.py            known bad answers must fail (tests the tests)
  test_rag.py              two tests per question
tests/
  test_deepeval.py         real DeepEval code, scripted judge: free, offline
```

### Run it
Needs the same Claude credentials as Branch 03.

```bash
pip install -r requirements.txt            # adds deepeval
pytest -q                                  # 74 tests, no LLM calls
pytest evals/test_judge.py                 # 1. do bad answers fail? (about 50 calls)
pytest evals/test_rag.py -k "q01 or q02"   # 2. cheap trial run (about 35 calls)
pytest evals/test_rag.py                   # about 205 calls
deepeval test run evals/test_rag.py        # same tests, plus a table with every score and reason
```

Without credentials the evals stop with an error. They are not skipped, because a skipped eval looks green.

### Choosing thresholds
The numbers in `THRESHOLDS` are starting points, not recommendations.
1. Run the evals several times on a version you are happy with.
2. Set each threshold a little below the lowest score you saw.
3. Raise it when the system improves. Never lower it just to get a green build.

### Pitfalls
- **Single questions are noisy.** Four metrics on 12 questions are 48 chances for one unlucky verdict. A red test means "look here", not yet "this is broken". Branch 09 uses averages to decide whether a build may pass.
- **Correctness punishes extra detail.** A true fact that the reference leaves out lowers the score, so its threshold is low. If a good answer fails, the reference may be too short.
- **G-Eval is a 0-10 rating**, the kind of score Branch 03 warned about. Keep it for style, and write the evaluation steps yourself.
- **DeepEval sends usage data** unless `DEEPEVAL_TELEMETRY_OPT_OUT=1`. The `conftest.py` files set it for pytest. For the `deepeval` command, set it in your shell. `deepeval view` uploads your results to their cloud.

### Key takeaways
1. A threshold turns a measurement into a decision. Choose it from your own data.
2. Test your tests: an eval that never fails proves nothing.
3. Read a library's defaults. "Faithfulness passed" can mean "nothing contradicted it".

**Next: `07-synthetic-testset`** grows the 12 hand-written questions into a larger dataset with an LLM.

---

## Branch 07: Synthetic test set

### The question
Branch 02 warned that 12 hand-written questions are too few, and that the dataset decides the winner. An LLM can write hundreds of questions in minutes. Can we trust a test that was written by a machine?

### The pipeline
Writing questions is the easy part. Most of the code is there to throw bad ones away:

| Step | What happens | LLM? |
|---|---|---|
| 1. **Seeds** | Take each document once, plus pairs of similar documents | No |
| 2. **Generate** | Write one question per style, with an answer | Yes |
| 3. **Filter** | Reject copied wording, "according to the text", and duplicates | No |
| 4. **Critic** | Reject questions that make no sense alone or that nobody would ask | Yes |
| 5. **Label** | Check every claim of the answer, and find *all* documents that support it | Yes |
| 6. **Review** | Read every question yourself | You |

The cheap checks run before the paid ones. Rejected questions are saved with a reason, because they tell you how to improve the prompt.

### Three question styles

| Style | Example for the reranking document |
|---|---|
| **expert** | What does a cross-encoder reranker do before generation? |
| **layperson** | The right page is found but it sits far down the list. How do I push it up? |
| **multi_doc** | Which steps before and after retrieval improve the passages that reach the LLM? |

### New files

```
data/
  synthetic_sample.json    35 synthetic questions, ready to use without an API key
src/rag_evals/
  synthetic.py             seeds, generation, filters and labels
  build_testset.py         generates a dataset, or compares it with the hand-written one
tests/
  test_synthetic.py        scripted LLM: free, offline, deterministic
```

**Where the sample comes from:** Claude wrote it while building this branch, following the generator prompt. It passed the free filters. It has not been through the critic or the labelling step, so only the source documents are labelled as relevant.

### Run it

```bash
pytest -q                                                  # 90 tests, no LLM calls
python -m rag_evals.build_testset compare                  # free: uses the sample

# Needs the same Claude credentials as Branch 03
python -m rag_evals.build_testset generate --limit 2       # cheap trial run (about 14 calls)
python -m rag_evals.build_testset generate --out data/synthetic_dataset.json   # about 125 calls
python -m rag_evals.build_testset compare --dataset data/synthetic_dataset.json
```

The result has the same format as `eval_dataset.json`, so `evaluate` and `compare` from Branches 01 and 02 accept it through `--dataset`.

### Results (NDCG@5, `*` = best)

```
dataset        |   n | overlap |    bm25 |   dense |  hybrid
------------------------------------------------------------
hand-written   |  12 |    0.59 |  0.808  |  0.955* |  0.945
synthetic      |  35 |    0.40 |  0.630  |  0.894* |  0.809
  expert       |  15 |    0.74 |  0.975  |  1.000* |  1.000*
  layperson    |  15 |    0.02 |  0.167  |  0.779* |  0.561
  multi_doc    |   5 |    0.53 |  0.984* |  0.923  |  0.984*
```

**Overlap** is the share of the question's words that also occur in the document it is about.

### What the results teach
- **The style mix decides the result.** The same BM25 scores 0.975 on expert questions and 0.167 on layperson questions. "BM25 scores 0.63" mostly describes how many of each we put in.
- **Copied wording hides problems.** If you simply ask an LLM for questions about a document, it tends to reuse the document's words. Here the expert questions (overlap 0.74) make all three retrievers look nearly perfect, so they cannot tell you which one to choose.
- **Hybrid is hurt by its weaker half.** On layperson questions BM25 returns mostly noise, and fusing it with dense costs 0.22. On expert questions fusion costs nothing.
- **Coverage improves.** The hand-written set never asks about `doc_03`, `doc_05` or `doc_15`. One seed per document closes that gap.

### Don't over-read these numbers
- The layperson questions were written to avoid the document's words, so an overlap near 0 is by design. Real users fall somewhere in between.
- Five multi-document questions are far too few to prefer one retriever.
- Nobody has checked the sample against real user questions, and that is the check that counts.

### Pitfalls
- **Missing labels.** A question written from one document is often answered by another one too. Without step 5, a retriever that finds the other document is marked wrong.
- **The same model writes and grades.** If one LLM writes the questions, the answers and the verdicts, its blind spots are invisible. Use a different model for one of the roles, or check a sample by hand (Branch 08).
- **Questions always have an answer.** Every question is written from a document, so this dataset never tests whether the system can say "I don't know". Add some unanswerable questions yourself.
- **Synthetic is a start, not the goal.** Replace synthetic questions with real ones from your logs as soon as you have them (Branch 10).

### Key takeaways
1. Generating is cheap. Filtering, labelling and reading are the real work.
2. Always report scores per question style. One average over a mix you chose yourself says little.
3. A test that everyone passes is not good news. It means the test is too easy.

**Next: `08-judge-calibration`** checks the judge itself: how often does it agree with people?

---

## Branch 08: Judge calibration

### The question
Every score since Branch 03 comes from an LLM judge, and so far we trusted it because it passed a handful of probes. How often does it actually agree with a careful person? And which mistakes does it make?

### How it works
1. **You** label 40 claims: does the source support it or not?
2. **The judge** labels the same 40 claims, using exactly the prompt that faithfulness uses.
3. **The report** compares the two and lists every claim where they differ.

The claims are written to be tricky: changed numbers, negations, half-true claims, facts that are true in the real world but not in the source, simple arithmetic, and a few that are genuinely ambiguous. There is no answer key in the repo on purpose. The labels have to come from people, otherwise you are only comparing one model with another.

### What the report measures

| Number | Question it answers | Watch out |
|---|---|---|
| **Agreement** | How often are the labels the same? | Flattered by luck: if 90% of claims are supported, saying "yes" every time agrees 90% of the time |
| **Cohen's kappa** | How much better than chance is the agreement? | 1 = perfect, 0 = chance. Rough guide: above 0.8 strong, below 0.4 weak |
| **95% interval** | How sure can we be about kappa? | With 40 claims it is wide. Do not rank two judges whose intervals overlap |
| **Caught / missed** | Of the claims you rejected, how many did the judge reject too? | A missed one is a hallucination that faithfulness never reports |
| **False alarm** | Good claims the judge rejected | Makes scores look worse than they are |
| **Same twice** | Does the judge give the same verdict when asked again? | Below 1.0 is noise. Agreement with people cannot be higher than that |
| **People vs people** | How often do two people agree? | The ceiling. A judge that matches people better than they match each other is overfitting the reference |

`metrics/agreement.py` computes all of them from scratch, and `test_agreement.py` checks them by hand.

### New files

```
data/
  calibration_set.json     40 claims about 10 short sources, without labels
  labels/                  your labels go here, one file per person (created when you label)
src/rag_evals/
  metrics/agreement.py     agreement, kappa, bootstrap interval, majority vote
  calibrate.py             label, judge and report
tests/
  test_agreement.py        hand-computed statistics
  test_calibrate.py        scripted judge and scripted keyboard: free, offline
```

`check_claims` in Branch 03 gained a `system` parameter, so that other judge prompts can be tried. Nothing else changed.

### Run it

```bash
pytest -q                                                 # 105 tests, no LLM calls

python -m rag_evals.calibrate label --name <you>          # 1. label 40 claims (free, about 15 minutes)
python -m rag_evals.calibrate report                      # 2. checks your labels are there (free)

# Needs the same Claude credentials as Branch 03
python -m rag_evals.calibrate judge --repeat 3            # 3. the judge, three times (30 calls)
python -m rag_evals.calibrate judge --prompt naive        # 4. a worse prompt, for comparison (10 calls)
python -m rag_evals.calibrate judge --effort low          # 5. a cheaper setting (10 calls)
python -m rag_evals.calibrate report                      # 6. compare all of them (free)
```

Labelling saves after every answer: press `q` to stop and run the same command later to continue. Label **before** you look at the judge's verdicts, or they will sway you. If a second person labels too (`--name` with their name), the report shows how often you agree with each other, and compares the judges with your majority vote.

### Reading the report
- **Start with the disagreements**, not the numbers. For each one decide: was the judge wrong, was I wrong, or is the claim unclear? Fix your own mistakes in `data/labels/<you>.json` and run the report again.
- **Look at the categories.** If the judge misses every "true but not mentioned" claim, it uses its own knowledge, and its faithfulness scores are too high.
- **Compare setups on the same claims.** `naive` never says "use only the source". If it does not do worse than `branch03` on your labels, the extra prompt text is not earning its place.
- **A cheaper judge is fine if it agrees as well.** That is how to decide on `--effort low` or a smaller model: by agreement with people, not by hope.

### Pitfalls
- **40 claims is a small sample.** Each one is worth 2.5 percentage points of agreement. Treat the result as "roughly how good", not as a precise number.
- **The set is harder than real data on purpose.** Most real claims are plainly supported. Kappa on real claims would be different, so take a sample of real claims too.
- **With two labellers, ties drop out.** The majority vote keeps only the claims you both agree on, so the hardest claims disappear and the judge looks better.
- **Calibration expires.** A new judge model, a new prompt or a new kind of data means labelling again. Keep your labels in the repo, so the comparison is one command.

### Key takeaways
1. A judge is a measuring instrument. Check it against people before you trust what it measures.
2. Report kappa with its interval, not agreement alone.
3. The disagreements teach more than the score: they show where the judge, the prompt or the labels need work.

**Next: `09-ci-regression`** runs the evals on every pull request and fails the build when scores drop.
