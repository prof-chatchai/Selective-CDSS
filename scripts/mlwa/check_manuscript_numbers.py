"""Recompute the numbers of the matched-comparison table, the A9 text claims and the
workload table from the committed per-run results and fail if any differs from the
manuscript. Run from the repository root:  python -I scripts/mlwa/check_manuscript_numbers.py
"""
import glob, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A = 0.05
bad = []


def load(d):
    return [json.load(open(f)) for f in sorted(glob.glob(str(ROOT / d / "run_*.json")))]


def row(runs, st):
    out = {}
    for rule in ("ltt_selective", "sel_empirical"):
        ref = viol = 0; fn = []
        for d in runs:
            x = d[st][rule]
            if x["refused"]:
                ref += 1; continue
            fn.append(x["rfnr"]); viol += x["rfnr"] > A
        out[rule] = (ref, viol, round(100 * sum(fn) / len(fn), 1) if fn else None)
    pairs = [(d[st]["ltt_selective"]["rfnr"], d[st]["sel_empirical"]["rfnr"]) for d in runs
             if not d[st]["ltt_selective"]["refused"] and not d[st]["sel_empirical"]["refused"]]
    out["le"] = (sum(a <= b + 1e-12 for a, b in pairs), len(pairs))
    return out


def expect(name, got, want):
    if got != want:
        bad.append(f"{name}: got {got}, manuscript says {want}")


# Table matched: (certified ref, viol, rFNR), (uncorrected ref, viol, rFNR), paired <=
T = {
    "real": {
        "within_AtoA|0.05": ((0, 5, 3.2), (0, 23, 4.9), (50, 50)),
        "within_BtoB|0.05": ((0, 0, 2.3), (0, 24, 4.8), (50, 50)),
        "small100_A|0.05": ((50, 0, None), (0, 31, 16.4), (0, 0)),
        "cross_AtoB|0.05": ((0, 50, 18.6), (0, 50, 24.5), (50, 50)),
        "cross_BtoA|0.05": ((0, 49, 31.7), (0, 50, 37.9), (50, 50)),
    },
    "sim": {
        "moderate_full|0.05": ((0, 3, 1.7), (0, 13, 3.7), (50, 50)),
        "severe_full|0.05": ((0, 0, 1.5), (0, 16, 3.7), (50, 50)),
        "mnar_full|0.05": ((0, 0, 1.2), (0, 12, 3.9), (50, 50)),
        "moderate_half|0.05": ((0, 0, 0.9), (0, 15, 3.9), (50, 50)),
    },
}
for kind, rows in T.items():
    runs = load(f"results/a7/{kind}/parts")
    expect(f"{kind} run count", len(runs), 50)
    for st, (c, u, le) in rows.items():
        r = row(runs, st)
        expect(f"{kind} {st} certified", r["ltt_selective"], c)
        expect(f"{kind} {st} uncorrected", r["sel_empirical"], u)
        expect(f"{kind} {st} paired <=", r["le"], le)

# A9: certified never above 8.7% over 5 split seeds; uncorrected LR between 21.6% and 57%
s = json.load(open(ROOT / "results/a9/a9_seeds.json"))
expect("A9 seeds cells", len(s), 160)
expect("A9 max certified", round(100 * max(v["cert_viol"] for v in s.values()), 1) <= 8.7, True)
lr = [100 * v["unc_viol"] for k, v in s.items() if "|LR|" in k]
expect("A9 uncorrected LR range", (round(min(lr)) >= 22 - 1, round(max(lr)) <= 57), (True, True))
m = json.load(open(ROOT / "results/a9/a9.json"))
expect("A9 main certified max", round(100 * max(v["cert_viol"] for v in m.values()), 1) <= 4.7, True)

# Workload table (per 1,000 patients)
w = json.load(open(ROOT / "results/a7/workload.json"))
W = {"within_AtoA|0.05|ltt_selective": (383, 1.9, 470, 58.4), "within_AtoA|0.05|sel_empirical": (385, 2.9, 422, 56.3),
     "within_BtoB|0.05|ltt_selective": (327, 0.8, 611, 33.9), "within_BtoB|0.05|sel_empirical": (400, 1.5, 502, 31.0),
     "small100_A|0.05|sel_empirical": (300, 8.6, 344, 48.2)}
for k, want in W.items():
    v = w[k]; got = (round(v["deferred"]), round(v["missed"], 1), round(v["false_alarms"]), round(v["caught"], 1))
    expect(f"workload {k}", got, want)

# A8 score-law ranges quoted in the text (alpha = 0.05)
g = json.load(open(ROOT / "results/a8/laws_merged.json"))
for n, want in (("50", (48, 62)), ("200", (36, 51)), ("1000", (16, 47))):
    u = [v["unc"] for k, v in g.items() if k.split("|")[1:] == ["0.05", n]]
    expect(f"A8 uncorrected range n={n}", (round(100 * min(u)), round(100 * max(u))), want)
expect("A8 certified max", round(100 * max(v["cert"] for v in g.values()), 1), 7.8)

# Result-key mapping: A5 stores the overall-FNR rule as "empirical"; "sel_empirical" is the A7 matched rule
src = (ROOT / "scripts/mlwa/run_mlwa.py").read_text(encoding="utf-8")
for fn, key in (("tau_emp(", "empirical"), ("tau_selemp(", "sel_empirical"), ("tau_selcert(", "ltt_selective")):
    block = src[src.index("RL." + fn):][:200]
    expect(f"key of {fn}", f'put("{key}"' in block, True)

print("\n".join(bad) if bad else "ALL CHECKS PASSED")
sys.exit(1 if bad else 0)
