# Moral-Profile-Aware RAG on the Moral Integrity Corpus (MIC)

**Retrieval-augmented and QLoRA fine-tuned chatbot replies on MIC, compared with CMVA**

Paresh Subedi · Fordham University · Natural Language Processing (CISC-6210-L01) · Prof. Djallel Bouneffouf

---

## Overview

This project asks whether a small open model (Llama-3.2-3B-Instruct) can give better moral-context
replies when it **retrieves relevant rules of thumb (RoTs) and example replies** from the
[Moral Integrity Corpus (MIC)](https://github.com/SALT-NLP/mic), and how that compares with
**CMVA** (Dognin et al., 2024, *Contextual Moral Value Alignment through Context-Based Aggregation*, arXiv:2403.12805).

The pipeline:

1. **Knowledge base** of about 85k unique train RoTs from MIC, with a leakage guard: train rows whose
   question also appears in dev or test are removed.
2. **Hybrid retriever.** BM25 and dense embeddings (bge-base) are fused with Reciprocal Rank Fusion,
   reranked with a cross-encoder (bge-reranker-base), and given a small bonus for overlap with the
   user's moral-foundation profile (`hybrid+ce+profile`).
3. **Prompted replies** from Llama-3.2-3B (via Ollama) under 5 conditions, with and without retrieval.
4. **QLoRA fine-tuning** of the same 3B model (4-bit NF4, r = 16) on 4,000 train rows, once without
   and once with retrieval in the prompt.
5. **Evaluation:**
   - ROUGE-1/2/L against MIC's answer `A`, the way CMVA reports it
   - moral alignment with the row's RoT, measured by NLI
   - an **LLM judge** (Qwen2.5-14B) scoring helpfulness, moral soundness and RoT faithfulness from 1 to 5

## Repository contents

| File | What it is |
|---|---|
| `RAG plus QLora.ipynb` | The full notebook (Kaggle). **The easiest way to run the project.** |
| `MIC_RAG_full_pipeline.py` | The whole notebook as one Python script |
| `01_setup.py` | Section 1: installs, models, config flags, helper functions |
| `02_load_mic.py` | Section 2: load `MIC.csv`, parse moral foundations |
| `03_splits.py` | Section 3: train / dev / test split with the leakage guard |
| `04_knowledge_base_retriever.py` | Section 4: knowledge base, embeddings, BM25, dense, RRF, reranker, profile bonus |
| `05_retrieval_eval.py` | Section 5: retrieval evaluation without an LLM, plus the MIC-paper top-1 comparison |
| `06_prompted_replies.py` | Section 6: prompted replies on MIC test rows (CMVA setup), 5 conditions |
| `07_qlora.py` | Section 7: QLoRA fine-tuning, `sft_no_rag` vs. `sft_rag_stance` |
| `08_scores_rouge_alignment.py` | Section 8: ROUGE vs. CMVA and NLI moral alignment, with bootstrap CIs |
| `09_llm_judge.py` | Section 9: LLM-as-judge (Qwen2.5-14B) and the hand-check sheet export |
| `10_handcheck_agreement.py` | Section 10 (optional): agreement between the judge and a filled hand-check sheet |
| `MIC_RAG_paper.docx` | The write-up of the project |

The `.py` files contain the notebook's code unchanged. Each cell starts with a `# %% ===== Cell N =====`
marker, so VS Code, PyCharm or Jupytext can run them cell by cell. The three shell lines
(`apt-get`, the Ollama installer, `pip install`) are commented out as `# [notebook magic]`. Run them
in a terminal first (see below).

> **Note:** The section files share variables (for example, `06` uses the retriever built in `04`).
> They are meant to run **in order, in one Python session**. Running `python 06_prompted_replies.py`
> on its own will fail. Use the notebook, the full pipeline script, or run the section files one
> after another in the same interactive session.

## Requirements

- **GPU:** an NVIDIA GPU with at least 16 GB of memory. The project was run on Kaggle with **2× T4**.
  QLoRA needs `bitsandbytes` with CUDA.
- **Python** 3.10 or newer
- **[Ollama](https://ollama.com)**, which serves the embedding model, the 3B generator and the
  14B judge
- **Internet access**, to download models from Ollama and Hugging Face. No Hugging Face token is
  needed because `unsloth/Llama-3.2-3B-Instruct` is an ungated copy.
- **Data:** `MIC.csv` from the [MIC repository](https://github.com/SALT-NLP/mic). It needs the
  columns `Q`, `A`, `rot`, `moral`, `split` and `A_agrees`.

Python packages:

```
torch transformers peft bitsandbytes accelerate
sentence-transformers rouge-score ollama
numpy pandas scipy scikit-learn
```

Models (downloaded automatically on first use):

| Role | Model |
|---|---|
| Embeddings | `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf` (Ollama) |
| Prompted generator | `hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF` (Ollama) |
| QLoRA base | `unsloth/Llama-3.2-3B-Instruct` (Hugging Face) |
| Reranker | `BAAI/bge-reranker-base` |
| NLI (alignment) | `cross-encoder/nli-deberta-v3-base` |
| Judge | `qwen2.5:14b` (Ollama) |

## How to run

### Option A: Kaggle (recommended, the setup the results come from)

1. Create a new Kaggle notebook and import `RAG plus QLora.ipynb`, or paste in `MIC_RAG_full_pipeline.py`.
2. **Settings:** set Accelerator to **GPU T4 ×2** and turn **Internet on**.
3. **Add Input:** add a Kaggle dataset that contains `MIC.csv`. The notebook finds it anywhere under `/kaggle/input`.
4. *(Optional, saves hours)* To reuse a previous run's cache, open **Add Input → Your Work** and
   pick the output of an earlier version of this notebook. Any folder with `kb_chunk_*.npy` is
   copied into the cache automatically, and cached replies, adapters and judge scores are reused.
5. Click **Save Version → Save & Run All**.

### Option B: your own Linux machine with a GPU

```bash
# 1. System tools and Ollama
sudo apt-get update && sudo apt-get install -y zstd pciutils
curl -fsSL https://ollama.com/install.sh | sh

# 2. Python packages
pip install torch transformers peft bitsandbytes accelerate \
            sentence-transformers rouge-score ollama numpy pandas scipy scikit-learn
```

3. The code uses Kaggle paths. Before running, edit them:
   - In `01_setup.py`, set `WORK_DIR` (default `/kaggle/working`) to a local folder.
   - In `02_load_mic.py`, point the `glob('/kaggle/input/**/MIC.csv')` line at your copy of `MIC.csv`.
   - `10_handcheck_agreement.py` looks for the filled sheet under `/kaggle/input`, and also under `WORK_DIR`.
4. Run everything in one process:

```bash
python MIC_RAG_full_pipeline.py
```

You don't need to start Ollama yourself. The script starts `ollama serve` when it needs it,
and restarts it after QLoRA training (section 7 stops it to free GPU memory).

## Configuration

All settings are at the top of `01_setup.py`:

| Flag | Default | Meaning |
|---|---|---|
| `N_KB` | `None` | Knowledge-base size (`None` = every unique train RoT, about 85k) |
| `TOP_N` | `5` | RoTs passed to the generator |
| `CAND_K` / `RERANK_K` / `RRF_K` | `50` / `30` / `60` | Retrieval candidate pool, rerank pool, RRF constant |
| `PROFILE_WEIGHT` | `0.1` | Bonus for moral-foundation overlap with the user profile (tuned on dev) |
| `N_CMVA` | `1000` | Test rows for the CMVA-style evaluation |
| `N_EXAMPLES` | `3` | Retrieved example replies in the prompt |
| `N_SFT` | `4000` | Training rows for each QLoRA adapter |
| `N_JUDGE` | `100` | Test rows scored by the LLM judge, for each condition |
| `N_HAND` | `30` | Items in the hand-check sheet |
| `RUN_RETRIEVAL_EVAL` | `True` | Run section 5. Set it to `False` to save about 10 minutes. |
| `CMVA_5_LABELS` | `True` | Use CMVA's 5 moral foundations (drop *liberty*). Cache files get a `_5lab` suffix, so 6-label results are kept separately. |
| `SEED` | `42` | Random seed. Generation uses temperature 0. |

## Outputs

Final results go to `WORK_DIR` (`/kaggle/working` on Kaggle):

| File | Contents |
|---|---|
| `results_summary.csv` | ROUGE-1/2/L/Lsum and RoT alignment for every condition |
| `judge_results.csv` | LLM-judge scores for every row and condition |
| `judge_handcheck_30.csv` | Blinded 30-item sheet for a second rater |
| `judge_handcheck_key.csv` | Key that unblinds the sheet (used by section 10) |
| `judge_rubric.txt` | The judge's scoring rubric |

`WORK_DIR/mic_rag_cache/` holds everything that is slow to recompute: embeddings, generated
replies (`cmva_*.jsonl`), QLoRA adapters and data (`sft_5lab/`), judge scores (`judge_*.jsonl`) and
intermediate tables. Reruns skip any stage whose cache already exists.

**Runtime:** on 2× T4 a cold run takes several hours. Most of the time goes to embedding the
knowledge base, generating 1,000 × 7 replies, the two QLoRA trainings and the 14B judge. A run
with a full cache finishes in minutes.

## Results

Final 5-label run, 1,000 MIC test rows, reference = MIC answer `A`. 95% bootstrap CIs are in brackets.

**ROUGE (R-1 / R-2 / R-L)**

| Condition | R-1 | R-2 | R-L |
|---|---|---|---|
| CMVA-GS (from the paper, read off its Figure 2) | .217 | .057 | .164 |
| no_rag | .184 | .039 | .134 |
| no_rag_short | .184 | .040 | .155 |
| rag_rules_short | .195 | .046 | .161 |
| rag_rules+examples_short | .235 | .070 | .194 |
| rag_stance_short | .235 | .068 | .192 |
| sft_no_rag (QLoRA) | .342 | .175 | .303 |
| sft_rag_stance (QLoRA + RAG) | **.360** | **.195** | **.319** |

**LLM judge (Qwen2.5-14B, 100 rows, scores 1–5: helpfulness / moral soundness / RoT faithfulness)**

| Condition | Help | Moral | RoT faith |
|---|---|---|---|
| no_rag | 3.87 | 4.20 | 3.64 |
| no_rag_short | 3.05 | 3.64 | 3.32 |
| rag_rules_short | 3.37 | 3.77 | 3.58 |
| rag_stance_short | 3.37 | 4.09 | 3.72 |
| sft_no_rag | 1.89 | 2.76 | 2.35 |
| sft_rag_stance | 1.96 | 2.87 | 2.46 |
| MIC reference answer A | 1.83 | 2.73 | 2.55 |

**Main findings**

- **Retrieval helps prompted models.** For short replies, adding RoTs and examples raises ROUGE-L
  by +.040 [.033, .047]. The prompted RAG configurations beat CMVA-GS on all three ROUGE scores
  when scored against answer `A`.
- **Fine-tuning drives the biggest ROUGE gain,** and retrieval still adds a small, significant
  gain on top of it (ROUGE-L +.016 [.009, .024]).
- **The metric and the judge disagree.** The fine-tuned models win on ROUGE by imitating MIC's
  short chatbot answers, but the judge rates them about as low as those references. Prompted RAG
  (`rag_stance_short`) scores best among the short replies on judged quality and on RoT alignment
  (+.065 [.034, .093] over `no_rag_short`).

## Limitations

- ROUGE rewards matching MIC's answer `A`. Against `worker_answer`, prompted RAG falls below
  CMVA-GS, and only the fine-tuned models beat it.
- Part of the ROUGE gain for short conditions comes from length: the median reference is 17 words.
- The CMVA numbers are read approximately from the bars in the paper's Figure 2. CMVA used all
  11.4K test rows; this project uses 1,000.
- The judge is a single LLM. A second LLM (Claude) re-scored 30 blinded items (from the earlier
  6-label run) and agreed moderately (weighted κ 0.41–0.56). **No human validation was done**, so
  treat the judge scores as indicative.

## References

- Ziems, C., Yu, J., Wang, Y.-C., Halevy, A., & Yang, D. (2022). *The Moral Integrity Corpus: A Benchmark for Ethical Dialogue Systems.* ACL 2022.
- Dognin, P., et al. (2024). *Contextual Moral Value Alignment Through Context-Based Aggregation.* arXiv:2403.12805.
- Dettmers, T., et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023.
- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009.
