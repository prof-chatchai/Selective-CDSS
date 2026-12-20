"""A9: selection-bias check of A8 with REAL ICU scorers (PhysioNet/CinC 2019).

Population = scores of all held-out positives at one site (scorer trained on a
disjoint 40% split). True retained FNR curve at tau = population retained FNR.
Each replicate draws n_pos positives with replacement as the 'calibration
positives', applies the matched uncorrected rule (tau_selemp logic) and the
certified rule (tau_selcert logic) with the same band, grid and scan, and checks
the true retained FNR at the chosen tau against alpha.

Usage: python -I a9_real_scorer_selection.py <features.csv.gz> <out.json> [reps=2000] [split_seeds=2026]
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GRID = np.linspace(0.01, 0.99, 99)
M, DELTA = 0.10, 0.10
NON_FEAT = {"pid", "site", "n_hours", "septic_in_window", "y", "included"}


def model(name, seed):
    if name == "LR":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                          class_weight="balanced", random_state=seed)


def true_curve(pos_scores):
    out = np.zeros(len(GRID))
    for i, t in enumerate(GRID):
        ret = np.abs(pos_scores - t) >= M
        out[i] = ((pos_scores < t) & ret).sum() / ret.sum() if ret.any() else 0.0
    return out


def pick(s, alpha, rule):
    best = None
    for i, t in enumerate(GRID):
        ret = np.abs(s - t) >= M
        n = int(ret.sum()); k = int((ret & (s < t)).sum())
        ok = n > 0 and ((binom.cdf(k, n, alpha) <= DELTA) if rule == "cert" else (k / n <= alpha))
        if ok:
            best = i
        else:
            break
    return best


def main():
    df = pd.read_csv(sys.argv[1]); out = Path(sys.argv[2]); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    df = df[df.included == 1]
    feats = [c for c in df.columns if c not in NON_FEAT]
    feats = [c for c in feats if df.groupby("site")[c].apply(lambda v: v.notna().sum()).min() > 0]
    seeds = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [2026]
    res = {}
    for sseed in seeds:
     for site in "AB":
        d = df[df.site == site]; X = d[feats].to_numpy(float); y = d["y"].to_numpy(int)
        idx = np.arange(len(y))
        tr, ho = train_test_split(idx, train_size=0.4, stratify=y, random_state=sseed)
        for mname in ("LR", "GB"):
            p = model(mname, sseed).fit(X[tr], y[tr]).predict_proba(X[ho])[:, 1]
            pos = p[y[ho] == 1]
            TRUE = true_curve(pos)
            for alpha in (0.05, 0.10):
                for npos in (50, 100, 200, 400):
                    rng = np.random.default_rng(20261220 + npos)
                    v = dict(cert=0, unc=0, ref=0, cert_n=0, unc_n=0)
                    for _ in range(reps):
                        s = rng.choice(pos, npos, replace=True)
                        pc, pu = pick(s, alpha, "cert"), pick(s, alpha, "unc")
                        if pc is None:
                            v["ref"] += 1
                        else:
                            v["cert_n"] += 1; v["cert"] += int(TRUE[pc] > alpha)
                        if pu is not None:
                            v["unc_n"] += 1; v["unc"] += int(TRUE[pu] > alpha)
                    key = f"{site}|{mname}|{alpha}|{npos}" + (f"|s{sseed}" if len(seeds) > 1 else "")
                    res[key] = dict(pop_pos=int(len(pos)), reps=reps,
                                    cert_viol=v["cert"] / reps, unc_viol=v["unc"] / reps,
                                    cert_refused=v["ref"] / reps,
                                    cert_viol_of_certified=(v["cert"] / v["cert_n"]) if v["cert_n"] else None)
                    print(key, res[key], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
