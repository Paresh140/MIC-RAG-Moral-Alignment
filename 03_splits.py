# Exported from "RAG plus QLora.ipynb" (MIC RAG vs. CMVA, Kaggle). Lines starting with
# "# [notebook magic]" were shell/magic commands in the notebook; run them in a terminal if needed.
# Run the section files in order (01 -> 10): later sections use variables defined earlier.

# ## 3. Train / dev / test with a leakage guard
# 
# The knowledge base is built from **train** only, and train rows whose question also appears in dev or test are dropped.

# %% ===== Cell 4 (section 3) =====
train_df = df[df[SPLIT_COL] == 'train']
dev_df   = df[df[SPLIT_COL].isin(['dev', 'val', 'validation'])]
test_df  = df[df[SPLIT_COL] == 'test']
held_out_qs = set(test_df[Q_COL]) | set(dev_df[Q_COL])
train_df = train_df[~train_df[Q_COL].isin(held_out_qs)]
print(f'train {len(train_df):,} | dev {len(dev_df):,} | test {len(test_df):,} rows')
