"""Addendum A10 (post hoc): stronger scorers and selective-CRC comparison on the
same 50 within-site splits as run_realdata.py (seed 1000 + run, 40/20/40).

Scorers (all fitted on the training fold only):
  LR        - the paper's class-weighted logistic regression (raw probabilities)
  LR-rank   - same model, scores mapped through the ECDF of its training-fold scores
  GB-rank   - HistGradientBoosting (tuned defaults, early stopping on the training
              fold), scores mapped through the ECDF of its training-fold scores
The rank map is a fixed monotone transform learnt on training data, so it leaves
calibration/test exchangeability intact; it spreads scores over [0, 1] so that the
fixed band m = 0.10 is comparable across scorers.

Rules: certified (tau_selcert), matched uncorrected (tau_selemp), SCRC-I
(rules.scrc_i, Xu et al. 2025) and CRC on retained positives (expectation-level
analogue with the same band: largest tau with (k_r + 1) / (n_r + 1) <= alpha).

Usage: python a10_scorers_scrc.py <features.csv.gz> <out_dir> [n_runs=50]
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules as RL  # noqa: E402
import run_realdata as RR  # noqa: E402

DELTA, M, ALPHAS = 0.10, 0.10, (0.05, 0.10)


def gb(seed):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=600, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.15,
                                          n_iter_no_change=30, random_state=seed)


def rank_map(train_scores):
    s = np.sort(train_scores)
    return lambda p: np.searchsorted(s, p, side="right") / len(s)


def tau_crc_ret(pc, yc, alpha, m):
    best = None
    for t in RL.GRID:
        ret = (np.abs(pc - t) >= m) & (yc == 1)
        n = int(ret.sum()); k = int((ret & (pc < t)).sum())
        if n > 0 and (k + 1) / (n + 1) <= alpha:
            best = t
        else:
            break
    return best


def rules(pc, yc, pt, yt, alpha):
    return {"certified": RL.band(pt, yt, RL.tau_selcert(pc, yc, alpha, DELTA, M), M),
            "uncorrected": RL.band(pt, yt, RL.tau_selemp(pc, yc, alpha, M), M),
            "crc_retained": RL.band(pt, yt, tau_crc_ret(pc, yc, alpha, M), M),
            "scrc_i": RL.scrc_eval(pt, yt, RL.scrc_i(pc, yc, alpha, DELTA))}


def main():
    df = pd.read_csv(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    n_runs = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    df = df[df.included == 1]
    feats = [c for c in df.columns if c not in RR.NON_FEAT]
    dropped = [c for c in feats if df.groupby("site")[c].apply(lambda v: v.notna().sum()).min() == 0]
    feats = [c for c in feats if c not in dropped]
    S = {s: (df[df.site == s][feats].to_numpy(float), df[df.site == s]["y"].to_numpy(int)) for s in "AB"}
    rows = []
    for run in range(n_runs):
        seed = 1000 + run
        for s in "AB":
            X, y = S[s]; tr, ca, te = RR.split(y, seed)
            lr = RR.model("LR", seed).fit(X[tr], y[tr])
            g = gb(seed).fit(X[tr], y[tr])
            raw = {"LR": lr.predict_proba(X)[:, 1], "GB": g.predict_proba(X)[:, 1]}
            P = {"LR": raw["LR"],
                 "LR-rank": rank_map(raw["LR"][tr])(raw["LR"]),
                 "GB-rank": rank_map(raw["GB"][tr])(raw["GB"])}
            for sc, p in P.items():
                auc = roc_auc_score(y[te], p[te])
                for a in ALPHAS:
                    for rule, d in rules(p[ca], y[ca], p[te], y[te], a).items():
                        r = dict(run=run, site=s, scorer=sc, alpha=a, rule=rule, auroc=auc,
                                 refused=d is None)
                        if d is not None:
                            n = d["n_test"]
                            fp = round(d["retained_fpr"] * (d["coverage"] * n - d["retained_pos"]))
                            r.update(coverage=d["coverage"], rfnr=d["retained_fnr"],
                                     viol=d["retained_fnr"] > a,
                                     missed_1000=1000 * d["retained_fn"] / n,
                                     fa_1000=1000 * fp / n,
                                     caught_1000=1000 * (d["retained_pos"] - d["retained_fn"]) / n,
                                     deferred_1000=1000 * d["deferred"] / n)
                        rows.append(r)
        print("run", run, flush=True)
    R = pd.DataFrame(rows); R.to_csv(out / "runs.csv", index=False)
    summ = []
    for (s, sc, a, rule), g in R.groupby(["site", "scorer", "alpha", "rule"], sort=False):
        ok = g[~g.refused]
        summ.append(dict(site=s, scorer=sc, alpha=a, rule=rule, runs=len(g),
                         auroc=float(g.auroc.mean()), refused=int(g.refused.sum()),
                         viol=int(ok.viol.sum()) if len(ok) else 0,
                         **{k: (float(ok[k].mean()) if len(ok) else None)
                            for k in ("rfnr", "coverage", "missed_1000", "fa_1000",
                                      "caught_1000", "deferred_1000")}))
    Sm = pd.DataFrame(summ); Sm.to_csv(out / "summary.csv", index=False)
    (out / "summary.json").write_text(json.dumps(dict(delta=DELTA, margin=M, n_runs=n_runs,
                                                      dropped=dropped, summary=summ), indent=1))


if __name__ == "__main__":
    main()
