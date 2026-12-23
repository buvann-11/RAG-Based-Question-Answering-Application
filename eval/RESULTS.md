# BioASQ results (23 December 2026)

BioASQ is a public contest for answering biomedical questions from research papers. These are our own runs with its questions and scoring rules, not an official contest entry.

## 1. Finding the right papers

Score: MAP@10 (0 to 1). Settings were chosen on 500 practice questions. The two tests below were not used for any choice.

| Search | Open sample, 707 questions | Official 2025 test (13b), 340 questions |
|---|---|---|
| Keyword only | 0.648 | 0.830 |
| Meaning only | 0.622 | 0.867 |
| App before this work | 0.665 | 0.848 |
| Keyword + meaning | 0.695 | 0.882 |
| **App now (+ reranker)** | **0.716** | **0.905** |

Gain over the old app: +0.051 (95% range 0.040 to 0.063) on the sample and +0.058 (0.044 to 0.072) on the 2025 test.

The keyword-only and meaning-only rows use the new app's word filter and embedding model.

## 2. Answering questions (official 2025 test)

Model: Phi-3 mini 4k, 4-bit, run on a CPU. "App search" gives it the app's best 5 passages.

| Input | Yes/no, 82 questions (macro F1) | Names, 95 questions (MRR) | Lists, 83 questions (F1) |
|---|---|---|---|
| Always "yes" | 0.397 | – | – |
| No search | 0.760 | 0.196 | 0.124 |
| Old app search, 2 passages | 0.840 | – | – |
| New app search, 2 passages | 0.850 | – | – |
| **New app search, 5 passages** | **0.872** | **0.365** | **0.306** |
| Snippets picked by BioASQ experts | 0.930 | 0.449 | 0.338 |

App search beats no search on all three (95% range of the gain: yes/no 0.005 to 0.223, names 0.079 to 0.261, lists 0.114 to 0.254). On yes/no, the new search beats the old by only 3 questions, too few to call a difference.

## 3. Mistakes

- **Yes/no:** 9 wrong of 82. In 7 the model said "yes" and the answer was "no". In 8, at least one passage came from a right paper.
- **Names:** several "wrong" answers are right but written differently, such as "Factor XI (FXI)" for "factor XI". The official rule needs an exact match.

## Limits

- The search looks through about 40,000 papers (sample) or 49,000 (2025 test), almost all of them relevant to some BioASQ question. The contest uses all of PubMed. **Search scores here must not be compared with contest rankings.**
- Answers with app search have the same advantage. Only the expert-snippets row resembles a contest setting (Phase B), and it uses at most 10 snippets and 6,000 characters.
- Yes/no is read from the model's first-word probabilities, not from the app's own chat prompt. Names and lists also use their own short prompt.
- The 2025 questions were public before this test. Phi-3 predates them, but it may have seen the papers.
- Summary-type answers were not scored.
- One run with one language model.

## Data

- Open sample: [enelpol/rag-mini-bioasq](https://huggingface.co/datasets/enelpol/rag-mini-bioasq), CC BY 2.5
- 2025 test: [JJBauer/bioasq-14b](https://huggingface.co/datasets/JJBauer/bioasq-14b) (rows marked `split_13b = test`), CC BY 2.5, abstracts from PubMed
- Please cite Krithara et al. 2023, *BioASQ-QA: A manually curated corpus for Biomedical Question Answering*.

## Run it again

```bash
pip install pandas pyarrow llama-cpp-python
python -m eval.search SAMPLE --split practice
python -m eval.search SAMPLE --split test
python -m eval.official SAMPLE OFFICIAL
python -m eval.search OFFICIAL --split test --cache CACHE --out search.json
python -m eval.answers OFFICIAL --cache CACHE --model phi3.gguf --ranked search.json --out yes_no.json
python -m eval.names OFFICIAL --cache CACHE --model phi3.gguf --ranked search.json --out names.json
```
