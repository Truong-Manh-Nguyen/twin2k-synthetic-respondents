"""POST-HOC (written after the LLM dev results were read; exploratory). Is the small gain of `combo` over the sample mean
more than any constant pulled in with the same weight? Uses non-LLM dev estimates only. No model calls.
  python tools/llm_dev_constant_check.py dev_baseline_estimates.csv OUT.json
"""
import json
import sys

import numpy as np
import pandas as pd

r = pd.read_csv(sys.argv[1])
m = r[r["method"] == "sample_mean"].sort_values(["n", "rep", "item"])
rng, out = np.random.default_rng(0), {}
for n, g in m.groupby("n"):
    d0 = (g["est"] - g["truth"]) ** 2
    o = {"sample_mean": float(d0.mean())}
    for c in (0.0, 0.5, 1.0):
        s = ((n * g["est"] + c) / (n + 1) - g["truth"]) ** 2
        b = (d0 - s).groupby(g["rep"]).mean().to_numpy()
        q = np.quantile(b[rng.integers(0, len(b), (10000, len(b)))].mean(1), [.025, .975])
        o[f"constant_{c:g}_w1"] = {"mse": float(s.mean()), "delta": float(b.mean()), "lo": float(q[0]), "hi": float(q[1])}
    out[int(n)] = o
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out))
