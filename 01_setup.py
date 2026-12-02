# Exported from "RAG plus QLora.ipynb" (MIC RAG vs. CMVA, Kaggle). Lines starting with
# "# [notebook magic]" were shell/magic commands in the notebook; run them in a terminal if needed.
# Run the section files in order (01 -> 10): later sections use variables defined earlier.

# ## 1. Setup

# %% ===== Cell 1 (section 1) =====
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
# [notebook magic] !apt-get update -qq && apt-get install -y -qq zstd pciutils > /dev/null
# [notebook magic] !curl -fsSL https://ollama.com/install.sh | sh
# [notebook magic] !pip install -q ollama rouge-score sentence-transformers peft bitsandbytes accelerate

# %% ===== Cell 2 (section 1) =====
import gc, glob, hashlib, inspect, json, random, re, shutil, subprocess, sys, time, urllib.request
from collections import Counter
import numpy as np, pandas as pd, torch, ollama
from scipy import sparse
from scipy.stats import spearmanr
from rouge_score import rouge_scorer
from sentence_transformers import CrossEncoder

# Models
EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL  = 'hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF'   # prompted replies (Ollama)
HF_MODEL        = 'unsloth/Llama-3.2-3B-Instruct'                 # same model for QLoRA (ungated copy, no HF token)
RERANKER_MODEL  = 'BAAI/bge-reranker-base'
NLI_MODEL       = 'cross-encoder/nli-deberta-v3-base'
JUDGE_MODEL     = 'qwen2.5:14b'                                   # different family from the Llama replies

# Retrieval
N_KB           = None    # None = every unique train rule (~85k)
TOP_N          = 5       # rules passed to the generator
CAND_K         = 50      # candidates from each of BM25 and dense before fusion
RERANK_K       = 30      # fused candidates sent to the cross-encoder
RRF_K          = 60
PROFILE_WEIGHT = 0.1     # bonus for foundation overlap with the user's profile (picked on dev)
DUP_THRESHOLD  = 0.95    # near-duplicate filter on rule embeddings

# Experiments
N_CMVA     = 1000        # test rows (CMVA used all 11.4K)
N_EXAMPLES = 3           # retrieved example replies in the prompt
N_SFT      = 4000        # train rows for each QLoRA adapter
N_JUDGE    = 100         # test rows judged per condition
N_HAND     = 30          # items in the hand-check sheet
RUN_RETRIEVAL_EVAL = True   # section 5; set False to save ~10 min if you don't need those tables again
CMVA_5_LABELS = True       # True = CMVA's 5 foundations (drop liberty). Needs a full rerun: own cache names, so the 6-label results are kept
LABEL_TAG = '_5lab' if CMVA_5_LABELS else ''   # suffix on every label-dependent cache/result file
SEED = 42

GEN_OPTIONS = {'temperature': 0, 'seed': SEED, 'num_predict': 256}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
random.seed(SEED); np.random.seed(SEED)
WORK_DIR  = '/kaggle/working'
CACHE_DIR = os.path.join(WORK_DIR, 'mic_rag_cache')
os.makedirs(CACHE_DIR, exist_ok=True)


def ollama_up():
    try:
        urllib.request.urlopen('http://localhost:11434', timeout=2)
        return True
    except Exception:
        return False

def start_ollama():
    """Start the Ollama server if it isn't running (section 7 stops it to free the GPU)."""
    if ollama_up():
        return
    subprocess.Popen(['ollama', 'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        if ollama_up():
            return
        time.sleep(1)
    raise RuntimeError('Ollama server did not start')

_pulled = set()
def ensure_model(name):
    """Pull an Ollama model the first time it is needed, so fully cached stages download nothing."""
    start_ollama()
    if name not in _pulled:
        ollama.pull(name)
        _pulled.add(name)

def mean_ci(x, n_boot=2000, seed=SEED):
    """Mean with a 95% bootstrap CI, as a string."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(x) == 0:
        return '-'
    boots = np.random.default_rng(seed).choice(x, (n_boot, len(x))).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return f'{x.mean():.3f} [{lo:.3f}, {hi:.3f}]'

def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

ensure_model(EMBEDDING_MODEL)
print('device:', DEVICE, '| GPUs:', torch.cuda.device_count())
