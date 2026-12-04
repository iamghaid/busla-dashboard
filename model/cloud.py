"""Export data for the 3D 'policy cloud': real unseen test policies, Busla rank, renewal rule."""
import runpy, json, numpy as np, pandas as pd
g = runpy.run_path("busla.py", run_name="x")
te, SEG, E = g["te"].copy(), g["SEG"].copy(), g["EXPENSE"]
TG, CAP, EL = 0.98, 0.30, 1.0
SEG["cr_b"] = SEG.lr_busla + E
SEG["u"] = np.where(SEG.cr_b > TG, np.minimum(SEG.cr_b / TG - 1, CAP), 0.0)
te = te[te.segment.isin(SEG.index)].copy()            # same 54 segments as the dashboard
te["u"] = te.segment.map(SEG.u); te["keep"] = (1 - EL * te.u).clip(lower=0)
te["dec"] = pd.qcut((te.pred_cost / te.Exposure).rank(method="first"), 10, labels=False)
def dstats(d, after):
    prem = d.Premium * ((1 + d.u) * d.keep if after else 1); cost = d.Cost * (d.keep if after else 1)
    return pd.DataFrame({"p": prem, "c": cost, "dec": d.dec}).groupby("dec").sum()
b, a = dstats(te, False), dstats(te, True)
dec = [dict(d=int(i), cost100_before=round(float(b.c[i] / b.p[i] * 100), 1), cost100_after=round(float(a.c[i] / a.p[i] * 100), 1),
            share_claims=round(float(b.c[i] / b.c.sum()), 4), flagged_share=round(float((te[te.dec == i].u > 0).mean()), 3)) for i in range(10)]
# portfolio result (same rule as dashboard impact calc, e1-c0.3-t0.98)
base = float((SEG.prem * (1 - E) - SEG.cost).sum())
rep = float(np.where(SEG.u > 0, SEG.prem * (1 + SEG.u) * (1 - E) - SEG.cost, SEG.prem * (1 - E) - SEG.cost).sum())
after = float(np.where(SEG.u > 0, (1 - EL * SEG.u) * (SEG.prem * (1 + SEG.u) * (1 - E) - SEG.cost), SEG.prem * (1 - E) - SEG.cost).sum())
# sample: all-ish claimants proportionally, 9000 points
rng = np.random.default_rng(7); n = 9000
s = te.sample(n, random_state=7)
hc = s.Cost > 0
pts = np.column_stack([s.dec.values, hc.values.astype(int), np.round(s.u.values, 3),
                       (rng.random(n) < (1 - s.keep.values)).astype(int)]).astype(float)
out = dict(n_test=int(len(te)), n_sample=n, claim_rate=round(float(hc.mean()), 4), decs=dec,
           money=dict(base=round(base), repriced=round(rep), after=round(after)),
           flagged_segments=int((SEG.u > 0).sum()), pts=pts.astype(int if False else float).tolist())
json.dump(out, open("dash/cloud.json", "w"))
print(json.dumps({k: v for k, v in out.items() if k != "pts"}, indent=1))
