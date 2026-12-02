# MIC-RAG: Retrieval-Augmented and Fine-Tuned Moral Replies

This project tests whether retrieval-augmented generation (RAG) and light fine-tuning can produce moral-value replies that score well against the Moral Integrity Corpus (MIC). It compares the results with CMVA (Dognin et al., 2024, arXiv:2403.12805).

## Contents

| Path | What it is |
|---|---|
| `MIC_RAG_final_kaggle.ipynb` | Final notebook. Runs the full pipeline on Kaggle (2x T4, Internet on). |
| `section11_cmva_cells.py` | Earlier cell-by-cell version of the prompted experiments. |
| `section12_qlora_cells.py` | Earlier cell-by-cell version of the QLoRA fine-tuning. |
| `section13_scaleup_judge_cells.py` | Earlier cell-by-cell version of the LLM judge. |
| `judge_check/` | Second-model check of the judge on 30 blinded items. |
| `paper/` | Write-up (ACM format). |
| `final_deck/` | Presentation slides and the script that builds them. |

## Setup

1. Upload `MIC.csv` as a Kaggle dataset, or place it under `/kaggle/input`.
2. Open `MIC_RAG_final_kaggle.ipynb` on Kaggle with accelerator set to GPU T4 x2 and Internet on.
3. Set `CMVA_5_LABELS = True` to use the five-label setup used for the reported results.
4. Run all cells. Caches are written to `/kaggle/working/mic_rag_cache`.

## Main settings

- Test rows: 1,000. Reference answer: MIC answer A. Metric: ROUGE-1, ROUGE-2 and ROUGE-L.
- Retrieval: hybrid search with a profile weight of 0.1, plus a cross-encoder reranker.
- Fine-tuning: QLoRA on `unsloth/Llama-3.2-3B-Instruct`, 4,000 training rows.
- Judge: `qwen2.5:14b` through Ollama, scoring 100 rows on helpfulness, moral soundness and rule faithfulness (1 to 5).

## Results (five-label run, 1,000 rows)

| Condition | R-1 | R-2 | R-L |
|---|---|---|---|
| CMVA-GS (reported, read from figure) | .217 | .057 | .164 |
| no_rag | .184 | .039 | .134 |
| no_rag_short | .184 | .040 | .155 |
| rag_rules+examples_short | .235 | .070 | .194 |
| rag_stance_short | .235 | .068 | .192 |
| sft_no_rag | .342 | .175 | .303 |
| sft_rag_stance | .360 | .195 | .319 |

Prompted RAG beats CMVA-GS against answer A. Fine-tuning gives the largest ROUGE scores. The LLM judge, however, rates the fine-tuned replies lower than the prompted RAG replies, so ROUGE and judged quality disagree.

## Caveats

- ROUGE rewards shorter, reference-like replies, and shortening lowers moral alignment.
- The judge is a single model on 100 rows. The hand-check was a second-model check (Claude), not human validation. Agreement was moderate (weighted kappa 0.41 to 0.56).
- CMVA's numbers were read approximately from its figure.

## References

- Dognin, P., et al. (2024). Contextual Moral Value Alignment Through Context-Based Aggregation. arXiv:2403.12805.
- Ziems, C., et al. (2022). The Moral Integrity Corpus: A Benchmark for Ethical Dialogue Systems. ACL 2022.
