"""Per-1,000-patient workload table (main text, 'What the certificate costs') from A7 per-run JSON.
Counts are recovered from coverage, retained positives, retained FNR/FPR and selective error.
Usage: python -I a7_workload.py <results/a7/real/parts> <out.json>"""
import json, glob, sys
import numpy as np
out = {}
for st in ["within_AtoA|0.05", "within_BtoB|0.05", "small100_A|0.05"]:
    for r in ["ltt_selective", "sel_empirical"]:
        rows, refused = [], 0
        for f in sorted(glob.glob(sys.argv[1] + "/run_*.json")):
            x = json.load(open(f))[st][r]
            if x["refused"]:
                refused += 1; continue
            pos = x["retained_pos"]; fn = pos * x["rfnr"]
            neg = (fn - x["sel_err"] * pos) / (x["sel_err"] - x["rfpr"])
            n = (pos + neg) / x["coverage"]
            rows.append([1000 * (1 - x["coverage"]), 1000 * fn / n, 1000 * x["rfpr"] * neg / n, 1000 * (pos - fn) / n])
        m = np.mean(rows, 0).tolist() if rows else None
        out[f"{st}|{r}"] = dict(refused=refused, deferred=m and m[0], missed=m and m[1], false_alarms=m and m[2], caught=m and m[3])
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out, indent=1))
