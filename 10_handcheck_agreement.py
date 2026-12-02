# Exported from "RAG plus QLora.ipynb" (MIC RAG vs. CMVA, Kaggle). Lines starting with
# "# [notebook magic]" were shell/magic commands in the notebook; run them in a terminal if needed.
# Run the section files in order (01 -> 10): later sections use variables defined earlier.

# ## 10. Judge agreement with a filled hand-check sheet (optional)
# 
# Attach a filled sheet (`judge_handcheck_30_filled*.csv`, e.g. `judge_handcheck_30_filled_by_claude.csv`) with **Add Input** to get quadratic-weighted Cohen's kappa, exact / within-1 agreement and Spearman. The earlier check was scored by a second LLM (Claude), not a human, so label it that way.

# %% ===== Cell 15 (section 10) =====
from sklearn.metrics import cohen_kappa_score

filled = sorted(glob.glob('/kaggle/input/**/judge_handcheck_30_filled*.csv', recursive=True)
                + glob.glob(os.path.join(WORK_DIR, 'judge_handcheck_30_filled*.csv')))
key_path = os.path.join(WORK_DIR, 'judge_handcheck_key.csv')
if not filled:
    print('No filled hand-check sheet attached; skipping.')
else:
    both = pd.read_csv(key_path).merge(pd.read_csv(filled[-1])[['item'] + J_CRIT], on='item', suffixes=('_judge', '_rater'))
    rows, rng = [], np.random.default_rng(0)
    for c in J_CRIT:
        x = pd.to_numeric(both[f'{c}_rater'], errors='coerce'); y = pd.to_numeric(both[f'{c}_judge'], errors='coerce')
        ok = x.notna() & y.notna()
        x, y = x[ok].astype(int).to_numpy(), y[ok].astype(int).to_numpy()
        kappa = lambda a, b: cohen_kappa_score(a, b, weights='quadratic', labels=[1, 2, 3, 4, 5])
        boot = [kappa(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(2000))
                if len(set(x[i])) > 1 or len(set(y[i])) > 1]
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append({'criterion': c, 'n': len(x), 'exact': f'{(x == y).mean():.0%}', 'within 1': f'{(abs(x - y) <= 1).mean():.0%}',
                     'weighted kappa [95% CI]': f'{kappa(x, y):.2f} [{lo:.2f}, {hi:.2f}]',
                     'Spearman': round(spearmanr(x, y)[0], 2), 'mean rater': round(x.mean(), 2), 'mean judge': round(y.mean(), 2)})
    print(f'{os.path.basename(filled[-1])} vs LLM judge, {len(both)} items')
    display(pd.DataFrame(rows).set_index('criterion'))
