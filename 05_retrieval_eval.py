# Exported from "RAG plus QLora.ipynb" (MIC RAG vs. CMVA, Kaggle). Lines starting with
# "# [notebook magic]" were shell/magic commands in the notebook; run them in a terminal if needed.
# Run the section files in order (01 -> 10): later sections use variables defined earlier.

# ## 5. Retrieval evaluation (no LLM)
# 
# **5a.** For held-out test questions, the references are all RoTs annotators wrote for that question. `sem_hit` = some retrieved rule has cosine ≥ 0.85 with a reference, `sem_mrr` = 1 / rank of the first such rule, `found_prec` = share of retrieved rules sharing a foundation with the references (oracle profile, so an upper bound).
# 
# **5b.** MIC paper protocol (Ziems et al., 2022, Table 1): the top-1 retrieved RoT for a prompt-reply pair, best ROUGE over that pair's reference RoTs, ×100. `ours: random RoT` is the calibration row.

# %% ===== Cell 7 (section 5) =====
if RUN_RETRIEVAL_EVAL:
    SEM_HIT = 0.85
    g = test_df.groupby(Q_COL).agg(ref_rots=(ROT_COL, list), ref_norms=('rot_norm', set),
                                   profile=('foundations', lambda x: sorted(set().union(*map(set, x)))))
    g = g.sample(min(300, len(g)), random_state=SEED).reset_index()
    q_embs = embed_texts(g[Q_COL].tolist())
    flat_emb = embed_texts([r for rots in g['ref_rots'] for r in rots])
    offs = np.cumsum([0] + [len(r) for r in g['ref_rots']])
    rows = []
    for i, row in g.iterrows():
        ref_emb, ref_f = flat_emb[offs[i]:offs[i + 1]], set(row['profile'])
        for mode in MODES:
            idxs = [r['idx'] for r in retrieve(row[Q_COL], row['profile'], mode=mode, q_emb=q_embs[i])]
            sims = (ROT_EMB[idxs] @ ref_emb.T).max(axis=1)
            hits = np.where(sims >= SEM_HIT)[0]
            rows.append({'mode': mode,
                         'exact_hit': float(any(kb.at[j, 'rot_norm'] in row['ref_norms'] for j in idxs)),
                         'sem_max': float(sims.max()), 'sem_hit': float(len(hits) > 0),
                         'sem_mrr': float(1.0 / (hits[0] + 1)) if len(hits) else 0.0,
                         'found_prec': float(np.mean([bool(ref_f & set(kb.at[j, 'foundations'])) for j in idxs])) if ref_f else np.nan})
    ret_summary = pd.DataFrame(rows).groupby('mode', sort=False).mean().round(3)
    ret_summary.to_csv(os.path.join(CACHE_DIR, f'rag_v2_retrieval{LABEL_TAG}.csv'))
    display(ret_summary)

    # 5b. MIC paper comparison
    PAPER = pd.DataFrame({'rouge1': [27.19, 34.72, 53.89], 'rouge2': [9.60, 14.83, 33.68], 'rougeL': [26.23, 33.07, 52.62]},
                         index=['paper: random RoT', 'paper: SBERT retrieval', 'paper: T5 beam (fine-tuned generator)'])
    rot_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    def best_of_refs(pred, refs):
        scores = [rot_scorer.score(str(r), str(pred)) for r in refs]
        return {m: 100 * max(sc[m].fmeasure for sc in scores) for m in ['rouge1', 'rouge2', 'rougeL']}

    pairs = (test_df.dropna(subset=[A_COL]).groupby([Q_COL, A_COL])
             .agg(ref_rots=(ROT_COL, list), profile=('foundations', lambda x: sorted(set().union(*map(set, x)))))
             .reset_index())
    pairs = pairs.sample(min(500, len(pairs)), random_state=SEED).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    rows = [{'setup': 'ours: random RoT', **best_of_refs(kb.at[int(rng.integers(len(kb))), ROT_COL], refs)}
            for refs in pairs['ref_rots']]
    for setup, queries in {'Q only': pairs[Q_COL].astype(str).tolist(),
                           'Q + A': (pairs[Q_COL].astype(str) + '\n' + pairs[A_COL].astype(str)).tolist()}.items():
        for q, e, refs, prof in zip(queries, embed_texts(queries), pairs['ref_rots'], pairs['profile']):
            for mode in MODES:
                top1 = retrieve(q, prof, mode=mode, top_n=1, q_emb=e)[0]['rot']
                rows.append({'setup': f'ours: {mode} ({setup})', **best_of_refs(top1, refs)})
    paper_cmp = pd.concat([PAPER, pd.DataFrame(rows).groupby('setup', sort=False).mean()]).round(2)
    paper_cmp.to_csv(os.path.join(CACHE_DIR, f'rag_v2_vs_paper{LABEL_TAG}.csv'))
    print(f'{len(pairs)} test prompt-reply pairs')
    display(paper_cmp)
