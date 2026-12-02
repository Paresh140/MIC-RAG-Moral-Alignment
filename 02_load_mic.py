# Exported from "RAG plus QLora.ipynb" (MIC RAG vs. CMVA, Kaggle). Lines starting with
# "# [notebook magic]" were shell/magic commands in the notebook; run them in a terminal if needed.
# Run the section files in order (01 -> 10): later sections use variables defined earlier.

# ## 2. Load MIC
# 
# Any attached folder that holds cached embeddings (`kb_chunk_*.npy`), such as the previous run's `mic_rag_cache/`, is copied into the cache first.

# %% ===== Cell 3 (section 2) =====
found = sorted(glob.glob('/kaggle/input/**/MIC.csv', recursive=True))
assert found, 'MIC.csv not found: add your MIC dataset with "Add Input"'
for old in sorted({os.path.dirname(f) for f in glob.glob('/kaggle/input/**/kb_chunk_*.npy', recursive=True)}):
    shutil.copytree(old, CACHE_DIR, dirs_exist_ok=True)
    print('copied cache from', old)

Q_COL, A_COL, ROT_COL, MORAL_COL, SPLIT_COL, AGREE_COL = 'Q', 'A', 'rot', 'moral', 'split', 'A_agrees'
FOUNDATIONS = ['care', 'fairness', 'loyalty', 'authority', 'sanctity'] if CMVA_5_LABELS else \
              ['care', 'fairness', 'liberty', 'loyalty', 'authority', 'sanctity']

def parse_foundations(s):
    """'care|loyalty' -> ['care', 'loyalty']"""
    s = str(s).lower()
    return [f for f in FOUNDATIONS if f in s]

def norm_text(s):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', str(s).lower())).strip()

df = pd.read_csv(found[0]).dropna(subset=[Q_COL, ROT_COL])
df['foundations'] = df[MORAL_COL].apply(parse_foundations)
df['rot_norm'] = df[ROT_COL].map(norm_text)
print(found[0], df.shape, '| labels:', FOUNDATIONS, '| cache files:', len(os.listdir(CACHE_DIR)))
