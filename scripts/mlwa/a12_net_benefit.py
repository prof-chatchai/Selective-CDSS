"""A12 (post hoc): incremental net benefit of certification over the matched uncorrected rule.

Reads results/a10/runs.csv (same 50 within-site splits). For each site, scorer and alpha, it pairs the
certified and uncorrected runs and reports, per 1,000 patients, the extra true alarms (dTP), extra false
alarms (dFA), the break-even exchange dFA/dTP and the incremental net benefit dNB(w) = dTP - w*dFA for
harm weights w = 1/100, 1/50, 1/20, 1/10 (decision-curve weighting, w = p_t/(1-p_t)).
Bootstrap intervals resample the 50 splits; the splits overlap, so these intervals are too narrow and
are reported as descriptive only. Deferred patients are excluded from both counts (outcome after
deferral unknown). Writes results/a12/summary.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = {"100": 1 / 100, "50": 1 / 50, "20": 1 / 20, "10": 1 / 10}


def main() -> None:
    d = pd.read_csv(ROOT / "results" / "a10" / "runs.csv")
    k = ["site", "scorer", "alpha"]
    c = d[d.rule == "certified"].set_index(k + ["run"])
    u = d[d.rule == "uncorrected"].set_index(k + ["run"])
    j = c.join(u, lsuffix="_c", rsuffix="_u", how="inner")
    j = j[(~j.refused_c.astype(bool)) & (~j.refused_u.astype(bool))].copy()
    j["dTP"] = j.caught_1000_c - j.caught_1000_u
    j["dFA"] = j.fa_1000_c - j.fa_1000_u
    j["dDef"] = j.deferred_1000_c - j.deferred_1000_u
    for name, w in W.items():
        j[f"dNB_{name}"] = j.dTP - w * j.dFA
    rng = np.random.default_rng(12)
    rows = []
    for key, s in j.groupby(k):
        x = s["dNB_50"].to_numpy()
        boot = [rng.choice(x, len(x)).mean() for _ in range(2000)]
        row = dict(zip(k, key), runs=len(s), dTP=s.dTP.mean(), dFA=s.dFA.mean(), dDeferred=s.dDef.mean(),
                   breakeven_fa_per_tp=s.dFA.mean() / s.dTP.mean(),
                   **{f"dNB_{n}": s[f"dNB_{n}"].mean() for n in W},
                   dNB_50_lo=np.percentile(boot, 2.5), dNB_50_hi=np.percentile(boot, 97.5))
        rows.append(row)
    out = ROOT / "results" / "a12"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).round(3).to_csv(out / "summary.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
