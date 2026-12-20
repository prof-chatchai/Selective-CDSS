"""A8: does the uncorrected scan-and-pick rule fail with probability that does NOT vanish as n grows?
Parametric check: scores for positives ~ Beta; band m; both rules scan ascending, keep last admitted tau.
Reports P(true retained FNR at chosen tau > alpha) for certified vs uncorrected, by n (calibration positives)."""
import sys, json, numpy as np
from scipy.stats import binom, beta as B
sys.path.insert(0, "scripts/realdata")
GRID = np.linspace(0.01, 0.99, 99); M = 0.10; DELTA = 0.10
rng = np.random.default_rng(int(sys.argv[1]))
a_pos, b_pos = 3.0, 2.0                      # positive-class score law
def rfnr(t, m=M):                            # true retained FNR at tau
    lo = B.cdf(t - m, a_pos, b_pos); hi = 1 - B.cdf(t + m, a_pos, b_pos)
    return lo / (lo + hi) if lo + hi > 0 else 0.0
TRUE = np.array([rfnr(t) for t in GRID])
out = {}
for alpha in (0.05, 0.10):
    for npos in (50, 200, 1000):
        viol = {"cert": 0, "unc": 0}; ref = 0; R = 2000
        for _ in range(R):
            s = rng.beta(a_pos, b_pos, npos)
            res = {}
            for rule in ("cert", "unc"):
                best = None
                for i, t in enumerate(GRID):
                    ret = np.abs(s - t) >= M; n = int(ret.sum()); k = int((ret & (s < t)).sum())
                    ok = n > 0 and ((binom.cdf(k, n, alpha) <= DELTA) if rule == "cert" else (k / n <= alpha))
                    if ok: best = i
                    else: break
                res[rule] = best
            if res["cert"] is None: ref += 1
            elif TRUE[res["cert"]] > alpha: viol["cert"] += 1
            if res["unc"] is not None and TRUE[res["unc"]] > alpha: viol["unc"] += 1
        out[f"{alpha}|{npos}"] = dict(cert=viol["cert"] / R, unc=viol["unc"] / R, cert_refused=ref / R)
        print(alpha, npos, out[f"{alpha}|{npos}"], flush=True)
json.dump(out, open(f"results/a8/selection_bias_seed{sys.argv[1]}.json", "w"), indent=1)
