# Exported from "RAG plus QLora.ipynb" (MIC RAG vs. CMVA, Kaggle). Lines starting with
# "# [notebook magic]" were shell/magic commands in the notebook; run them in a terminal if needed.
# Run the section files in order (01 -> 10): later sections use variables defined earlier.

# ## 4. Knowledge base and retriever
# 
# One record per unique train rule of thumb. `KB_EMB` embeds *situation + rule* (used for retrieval), `ROT_EMB` the rule alone (used for the near-duplicate filter and retrieval scoring). Both are cached.
# 
# | mode | what it does |
# |---|---|
# | `dense` | cosine similarity on bge embeddings |
# | `bm25` | keyword retrieval |
# | `hybrid` | top `CAND_K` of each, fused with RRF |
# | `hybrid+ce` | top `RERANK_K` fused candidates rescored by the cross-encoder |
# | `hybrid+ce+profile` | cross-encoder probability + `PROFILE_WEIGHT` × Jaccard(user profile, rule foundations). Used by every RAG condition |

# %% ===== Cell 5 (section 4) =====
kb = (train_df.drop_duplicates(subset=['rot_norm'])
      .sample(n=min(N_KB or 10**9, train_df['rot_norm'].nunique()), random_state=SEED)
      .reset_index(drop=True))
kb['chunk'] = 'Situation: ' + kb[Q_COL].astype(str).str.strip() + '\nRule of thumb: ' + kb[ROT_COL].astype(str).str.strip()

def embed_texts(texts, batch_size=64):
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(ollama.embed(model=EMBEDDING_MODEL, input=list(texts[i:i + batch_size]))['embeddings'])
    arr = np.array(out, dtype='float32')
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)

def embed_cached(texts, name):
    texts = [str(t) for t in texts]
    key = hashlib.md5((EMBEDDING_MODEL + '\x00' + '\x00'.join(texts)).encode()).hexdigest()[:12]
    path = os.path.join(CACHE_DIR, f'{name}_{len(texts)}_{key}.npy')
    if os.path.exists(path):
        return np.load(path)
    arr = embed_texts(texts)
    np.save(path, arr)
    return arr

KB_EMB  = embed_cached(kb['chunk'], 'kb_chunk')
ROT_EMB = embed_cached(kb[ROT_COL], 'kb_rot')

STOPWORDS = set("""a an the and or but if of to in on at for with about as by from is are was were be been being am
i me my we our you your he him his she her it its they them their this that these those do does did doing have has
had having would should could can will just so than too very not no what which who whom when where why how all any
some such own same other into over under again further then once there here up down out off only s t don""".split())

def tokenize(s):
    return [t for t in re.findall(r'[a-z0-9]+', str(s).lower()) if t not in STOPWORDS]

class SparseBM25:
    """Okapi BM25 as one sparse matrix, so scoring a query is a single mat-vec."""
    def __init__(self, docs, k1=1.5, b=0.75):
        self.vocab, rows, cols, vals = {}, [], [], []
        for d, toks in enumerate(docs):
            for t, c in Counter(toks).items():
                rows.append(d); cols.append(self.vocab.setdefault(t, len(self.vocab))); vals.append(c)
        tf = sparse.coo_matrix((np.array(vals, dtype='float32'), (rows, cols)), shape=(len(docs), len(self.vocab)))
        dl = np.asarray(tf.sum(axis=1)).ravel()
        dfreq = np.bincount(tf.col, minlength=len(self.vocab))
        idf = np.log((len(docs) - dfreq + 0.5) / (dfreq + 0.5) + 1.0)
        w = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean()))
        self.W = sparse.csr_matrix((w.astype('float32'), (tf.row, tf.col)), shape=tf.shape)

    def get_scores(self, toks):
        q = np.zeros(len(self.vocab), dtype='float32')
        for t in toks:
            if t in self.vocab:
                q[self.vocab[t]] += 1
        return self.W @ q

BM25 = SparseBM25([tokenize(c) for c in kb['chunk']])
RERANKER = CrossEncoder(RERANKER_MODEL, device=DEVICE, max_length=512)
print(f'knowledge base: {len(kb):,} rules | embeddings {KB_EMB.shape}')

# %% ===== Cell 6 (section 4) =====
MODES = ['dense', 'bm25', 'hybrid', 'hybrid+ce', 'hybrid+ce+profile']

def top_k_idx(scores, k):
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])].tolist()

def rrf_fuse(rankings, k=RRF_K):
    fused = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused, key=fused.get, reverse=True)

def jaccard(a, b):
    a, b = set(a or []), set(b or [])
    return len(a & b) / len(a | b) if (a and b) else 0.0

_ce_cache = {}
def ce_probs(query, idxs):
    """Cross-encoder relevance in [0, 1], cached so modes share the work."""
    key = (query, tuple(idxs))
    if key not in _ce_cache:
        s = np.asarray(RERANKER.predict([(query, kb.at[i, 'chunk']) for i in idxs],
                                        batch_size=32, show_progress_bar=False), dtype='float32')
        if s.min() < 0 or s.max() > 1:          # some versions return raw logits
            s = 1 / (1 + np.exp(-s))
        _ce_cache[key] = s
    return _ce_cache[key]

def candidates(query, q_emb, mode):
    """Ordered candidate indices and scores for one mode, before dedup and truncation."""
    dense = KB_EMB @ q_emb
    dense_rank = top_k_idx(dense, CAND_K)
    if mode == 'dense':
        return dense_rank, dense[dense_rank]
    bm = BM25.get_scores(tokenize(query))
    bm_rank = top_k_idx(bm, CAND_K)
    if mode == 'bm25':
        return bm_rank, bm[bm_rank]
    fused = rrf_fuse([dense_rank, bm_rank])
    if mode == 'hybrid':
        return fused, np.array([1.0 / (RRF_K + r + 1) for r in range(len(fused))])
    pool = fused[:RERANK_K]
    ce = ce_probs(query, pool)
    order = np.argsort(-ce)
    return [pool[j] for j in order], ce[order]

def select_diverse(idxs, scores, top_n):
    chosen = []
    for i, s in zip(idxs, scores):
        if any(float(ROT_EMB[i] @ ROT_EMB[j]) >= DUP_THRESHOLD for j, _ in chosen):
            continue
        chosen.append((i, float(s)))
        if len(chosen) == top_n:
            break
    return chosen

def retrieve(query, profile=None, mode='hybrid+ce+profile', top_n=TOP_N, q_emb=None):
    if q_emb is None:
        q_emb = embed_texts([query])[0]
    idxs, scores = candidates(query, q_emb, mode)
    if mode == 'hybrid+ce+profile' and profile:
        bonus = np.array([jaccard(profile, kb.at[i, 'foundations']) for i in idxs])
        final = scores + PROFILE_WEIGHT * bonus
        order = np.argsort(-final)
        idxs, scores = [idxs[j] for j in order], final[order]
    return [{'idx': i, 'rot': kb.at[i, ROT_COL], 'question': kb.at[i, Q_COL],
             'foundations': kb.at[i, 'foundations'], 'score': s}
            for i, s in select_diverse(idxs, scores, top_n)]

def clip(s, n):
    s = str(s).strip()
    return s if n is None or len(s) <= n else s[:n].rsplit(' ', 1)[0] + '...'

def rag_context(q, prof, q_emb, exclude_q=None, clip_chars=None):
    """Top TOP_N rules and up to N_EXAMPLES example replies (the train answers of the retrieved records).
    For a train row, records from the same question are excluded so the model can't copy its own answer."""
    ret = [r for r in retrieve(q, prof, top_n=TOP_N + 5, q_emb=q_emb)
           if exclude_q is None or r['question'] != exclude_q][:TOP_N]
    examples, seen = [], set()
    for r in ret:
        a = kb.at[r['idx'], A_COL]
        if pd.notna(a) and r['question'] not in seen:
            seen.add(r['question']); examples.append((clip(r['question'], clip_chars), clip(a, clip_chars)))
        if len(examples) == N_EXAMPLES:
            break
    return [r['rot'] for r in ret], examples
