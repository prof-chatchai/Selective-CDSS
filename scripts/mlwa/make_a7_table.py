"""A7: matched-band uncorrected rule vs certified rule, paired per run. Writes tab_a7.tex."""
import json, glob, sys
import numpy as np
BS = chr(92)
out = sys.argv[1]
ROWS = [("real", "within_AtoA|0.05", "ICU A$"+BS+"to$A"), ("real", "within_BtoB|0.05", "ICU B$"+BS+"to$B"),
        ("real", "small100_A|0.05", "ICU A, 100 cal."), ("real", "cross_AtoB|0.05", "ICU A$"+BS+"to$B"),
        ("real", "cross_BtoA|0.05", "ICU B$"+BS+"to$A"),
        ("sim", "moderate_full|0.05", "Sim moderate MCAR"), ("sim", "severe_full|0.05", "Sim severe MCAR"),
        ("sim", "mnar_full|0.05", "Sim MNAR"), ("sim", "moderate_half|0.05", "Sim moderate, half cal.")]
R = {k: [json.load(open(f)) for f in sorted(glob.glob(f"{k}/parts/*.json"))] for k in ("real", "sim")}
L = []
for kind, key, lab in ROWS:
    a = float(key.split("|")[1]); runs = R[kind]
    c = [r[key]["ltt_selective"] for r in runs]; u = [r[key]["sel_empirical"] for r in runs]
    cs = [x for x in c if not x["refused"]]; us = [x for x in u if not x["refused"]]
    cv = sum(x["rfnr"] > a for x in cs); uv = sum(x["rfnr"] > a for x in us)
    pair = [(x["rfnr"], y["rfnr"]) for x, y in zip(c, u) if not x["refused"] and not y["refused"]]
    le = sum(p <= q for p, q in pair)
    fmt = lambda v: f"{100*np.mean([x['rfnr'] for x in v]):.1f}" if v else "--"
    L.append(f"{lab} & {len(c)-len(cs)} & {cv} & {fmt(cs)} & {len(u)-len(us)} & {uv} & {fmt(us)} & {le}/{len(pair)} " + BS*2)
open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
