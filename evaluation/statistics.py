import numpy as np
from scipy import stats

def summarise(x):
    x = np.asarray(x, float)
    half = stats.t.ppf(0.975, len(x) - 1) * stats.sem(x) if len(x) > 1 and x.std() > 0 else 0.0
    return {"n": len(x), "mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "ci_low": float(x.mean() - half), "ci_high": float(x.mean() + half)}

def paired(a, b):
    """Difference a - b on the same scenarios."""
    d = np.asarray(a, float) - np.asarray(b, float)
    out = summarise(d)
    out["p_ttest"] = float(stats.ttest_1samp(d, 0).pvalue) if d.std() > 0 else 1.0
    out["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    out["share_a_lower"] = float(np.mean(d < -1e-9))
    out["share_tied"] = float(np.mean(np.abs(d) <= 1e-9))
    return out
