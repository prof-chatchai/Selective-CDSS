"""Usage: python scripts/realdata/a11.py features_w6.csv.gz"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import run_realdata as rr
import rules

out = Path(__file__).resolve().parents[2] / 'results/a11'
out.mkdir(exist_ok=True)
df = pd.read_csv(sys.argv[1]).query("included == 1")
features = [c for c in df if c not in rr.NON_FEAT and df.groupby('site')[c].count().min()>0]
rows = []
for site in 'AB':
    data = df[df.site==site]
    x, y = data[features].to_numpy(float), data.y.to_numpy(int)
    for run in range(50):
        seed = 1000+run
        tr, ca, te = rr.split(y,seed)
        p = rr.model('LR',seed).fit(x[tr],y[tr]).predict_proba(x)[:,1]
        pos = p[ca][y[ca]==1]
        errors = np.sort(1-pos[pos<.5])
        count = np.searchsorted(errors,1-p[te],side='right')
        for alpha in (.05,.1):
            keep = (1+count)/(1+len(pos)) <= alpha
            tau = rules.tau_selcert(p[ca],y[ca],alpha,.1,.1)
            for method,ret,pred in [('SCoRE',keep,p[te]>=.5),('LTT',abs(p[te]-tau)>=.1,p[te]>=tau)]:
                d = rules.score(y[te],ret,pred)
                rp = d['retained_pos']
                fn = d['retained_fn']
                rows.append(dict(site=site,run=run,alpha=alpha,method=method,
                    ncal=len(pos),positive=y[te].sum(),retained=rp,fn=fn,
                    mdr=fn/y[te].sum(),rfnr=fn/rp if rp else np.nan,
                    coverage=ret.mean(),fa_1000=1000*np.mean(ret & pred & (y[te]==0))))
a = pd.DataFrame(rows)
a.to_csv(out/'runs.csv',index=False)
old = pd.read_csv(out.parent/'a10/runs.csv')
keys = ['site','run','alpha']
b = a.query("method=='LTT'").merge(old.query("rule=='certified' and scorer=='LR'"),on=keys,validate='1:1')
assert len(b)==200
for k in ['rfnr','coverage','fa_1000']:
    np.testing.assert_allclose(b[k+'_x'],b[k+'_y'],atol=1e-9)
a['above'] = a.rfnr>a.alpha
assert a.rfnr.notna().all()
s = a.groupby(['site','alpha','method']).agg(dict(mdr='mean',rfnr='mean',coverage='mean',fa_1000='mean',above='sum'))
s.to_csv(out/'summary.csv')
print(s)
