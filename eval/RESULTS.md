# BioASQ results (24 December 2026)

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

The app now prefers Qwen3.5-4B over Phi-3 mini. Both ran as 4-bit files on a CPU. "App search" gives the model the app's best 5 passages.

| Model and input | Yes/no, 82 questions (macro F1) | Names, 95 questions (MRR) | Lists, 83 questions (F1) |
|---|---|---|---|
| Always "yes" | 0.397 | – | – |
| Phi-3 mini, no search | 0.760 | 0.196 | 0.124 |
| Phi-3 mini, app search | 0.872 | 0.365 | 0.306 |
| Phi-3 mini, expert snippets | 0.930 | 0.449 | 0.338 |
| Qwen3.5-4B, no search | 0.767 | 0.230 | 0.168 |
| **Qwen3.5-4B, app search (the app now)** | **0.945** | **0.520** | **0.358** |
| Qwen3.5-4B, expert snippets | not run | 0.554 | 0.512 |

- **New model and instructions against the old ones, both with app search** (95% range of the gain): names +0.155 (0.073 to 0.237), lists +0.052 (0.013 to 0.096), yes/no +0.073 (-0.010 to 0.159), 78 right instead of 73. The yes/no gain could still be luck. The first name given was right for 44 of 95 questions, up from 32.
- **App search against no search, both with Qwen3.5-4B:** names +0.290 (0.196 to 0.388), lists +0.190 (0.115 to 0.271), yes/no +0.178 (0.077 to 0.284), 78 right instead of 64.
- With Phi-3 mini and 2 passages, yes/no was 0.840 with the old app's search and 0.850 with the new one, too close to call a difference.

### How the model and instructions were chosen

On 90 practice questions from the official 2024 test (36 yes/no, 27 names, 27 lists), with app search. "Short names" is the instruction to write only the shortest standard name, without brackets or extra words.

| Model | Yes/no | Names, first instruction | Names, "short names" | Lists, first instruction | Lists, "short names" |
|---|---|---|---|---|---|
| Phi-3 mini | 0.904 | 0.173 | 0.210 | 0.276 | 0.380 |
| Gemma 4 E4B | 0.847 | 0.256 | 0.365 | 0.330 | 0.383 |
| **Qwen3.5-4B** | **0.904** | 0.287 | **0.364** | 0.445 | **0.453** |

These did not help:

- Telling the model to say "yes" only when the excerpts clearly support it (Qwen3.5-4B fell from 0.904 to 0.875).
- Splitting names such as "Factor XI (FXI)" into two answers.
- Gemma 4 E4B, which is a larger file and was no better.

## 3. Mistakes

The first two points are about Phi-3 mini, before the change of model.

- **Yes/no:** 9 wrong of 82. In 7 the model said "yes" and the answer was "no". In 8, at least one passage came from a right paper.
- **Names:** several "wrong" answers are right but written differently, such as "Factor XI (FXI)" for "factor XI". The official rule needs an exact match. This is why the "short names" instruction was tried.
- **After the change:** yes/no has 4 wrong of 82, and in 3 the model said "yes" when the answer was "no". Many of the 39 missed names still look right but are worded differently, such as "Claudin 18.2" for "Claudin18.2" or "HER2" for "HER-2". They are counted as wrong here.

## Limits

- The search looks through about 40,000 papers (sample) or 49,000 (2025 test), almost all of them relevant to some BioASQ question. The contest uses all of PubMed. **Search scores here must not be compared with contest rankings.**
- Answers with app search have the same advantage. Only the expert-snippets row resembles a contest setting (Phase B), and it uses at most 10 snippets and 6,000 characters.
- Yes/no is read from the model's first-word probabilities, not from the app's own chat prompt. Names and lists also use their own short prompt.
- The Qwen3.5-4B results are not from a fully fresh test. Its settings were chosen on 2024 questions, but the "short names" idea came from looking at Phi-3's mistakes on the 2025 questions.
- The 2025 questions were public before Qwen3.5-4B was released, so it may have seen them. Phi-3 predates them. Both may have seen the papers.
- Summary-type answers were not scored.
- One run per model. The 90 practice questions are few, so small gaps between models there mean little.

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
python -m eval.answers OFFICIAL --cache CACHE --model qwen3.5-4b.gguf --ranked search.json --out yes_no.json
python -m eval.names OFFICIAL --cache CACHE --model qwen3.5-4b.gguf --ranked search.json --out names.json
```
