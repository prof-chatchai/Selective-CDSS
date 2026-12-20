"""A8b: selection-bias check across positive-class score laws (see a8_selection_bias.py)."""
import json, numpy as np
from scipy.stats import binom, beta as B, norm
GRID = np.linspace(0.01, 0.99, 99); M = 0.10; DELTA = 0.10
rng = np.random.default_rng(20261219)
LAWS = {  # name: (sampler, cdf)
 "Beta(3,2)":   (lambda n: rng.beta(3, 2, n),  lambda x: B.cdf(x, 3, 2)),
 "Beta(2,2)":   (lambda n: rng.beta(2, 2, n),  lambda x: B.cdf(x, 2, 2)),
 "Beta(5,2)":   (lambda n: rng.beta(5, 2, n),  lambda x: B.cdf(x, 5, 2)),
 "Beta(1.5,1)": (lambda n: rng.beta(1.5, 1, n),lambda x: B.cdf(x, 1.5, 1)),
 "logit-N(1,1)":(lambda n: 1/(1+np.exp(-rng.normal(1, 1, n))), lambda x: norm.cdf(np.log(np.clip(x,1e-9,1-1e-9)/(1-np.clip(x,1e-9,1-1e-9))), 1, 1)),
 "logit-N(0.5,1.5)":(lambda n: 1/(1+np.exp(-rng.normal(.5, 1.5, n))), lambda x: norm.cdf(np.log(np.clip(x,1e-9,1-1e-9)/(1-np.clip(x,1e-9,1-1e-9))), .5, 1.5)),
}
def true_curve(cdf):
    out = []
    for t in GRID:
        lo = cdf(t - M) if t - M > 0 else 0.0; hi = 1 - cdf(t + M) if t + M < 1 else 0.0
        out.append(lo / (lo + hi) if lo + hi > 0 else 0.0)
    return np.array(out)
res = {}
for name, (samp, cdf) in LAWS.items():
    TRUE = true_curve(cdf)
    for alpha in (0.05, 0.10):
        for npos in (50, 200, 1000):
            v = dict(cert=0, unc=0, ref=0); R = 1000
            for _ in range(R):
                s = samp(npos); pick = {}
                for rule in ("cert", "unc"):
                    best = None
                    for i, t in enumerate(GRID):
                        ret = np.abs(s - t) >= M; n = int(ret.sum()); k = int((ret & (s < t)).sum())
                        ok = n > 0 and ((binom.cdf(k, n, alpha) <= DELTA) if rule == "cert" else (k / n <= alpha))
                        if ok: best = i
                        else: break
                    pick[rule] = best
                if pick["cert"] is None: v["ref"] += 1
                elif TRUE[pick["cert"]] > alpha: v["cert"] += 1
                if pick["unc"] is not None and TRUE[pick["unc"]] > alpha: v["unc"] += 1
            res[f"{name}|{alpha}|{npos}"] = {k: x / R for k, x in v.items()}
            print(name, alpha, npos, res[f"{name}|{alpha}|{npos}"], flush=True)
json.dump(res, open("results/a8/laws.json", "w"), indent=1)
