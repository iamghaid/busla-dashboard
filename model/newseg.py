"""Test: can Busla price a segment it has NEVER seen claims for (like a new class, e.g. delivery riders)?
We remove all drivers aged 18-25 from training, then predict their loss ratio."""
import runpy, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import train_test_split
g = runpy.run_path("busla.py", run_name="x")  # reuse data prep + tariff (reruns, prints)
tr, te, X, cats, EXPENSE, RNG = g["tr"], g["te"], g["X"], g["cats"], g["EXPENSE"], g["RNG"]
young = lambda d: d.DrivAge <= 25
fit = tr[~young(tr)]
pf = dict(objective="poisson", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8, verbose=-1, seed=RNG)
mf = lgb.train(pf, lgb.Dataset(X(fit), fit.ClaimNb / fit.Exposure, weight=fit.Exposure, categorical_feature=cats), g["mf"].best_iteration or 300)
cl = fit[fit.ClaimNb > 0]
ms = lgb.train(dict(objective="gamma", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, verbose=-1, seed=RNG),
               lgb.Dataset(X(cl), cl.Cost / cl.ClaimNb, weight=cl.ClaimNb, categorical_feature=cats), 300)
sc = fit.Cost.sum() / (mf.predict(X(fit)) * fit.Exposure * ms.predict(X(fit))).sum()
y = te[young(te)].copy()
y["pred"] = mf.predict(X(y)) * y.Exposure * ms.predict(X(y)) * sc
port_lr = fit.Cost.sum() / fit.Premium.sum()   # fallback: "assume new class behaves like the book"
res = dict(policies=int(len(y)), cr_actual=round(y.Cost.sum() / y.Premium.sum() + EXPENSE, 3),
           cr_busla_never_seen=round(y.pred.sum() / y.Premium.sum() + EXPENSE, 3),
           cr_assume_average=round(port_lr + EXPENSE, 3))
seg = y.groupby("segment").agg(prem=("Premium", "sum"), cost=("Cost", "sum"), pred=("pred", "sum"), n=("Premium", "size"))
seg = seg[seg.n >= 300]
seg["act"] = seg.cost / seg.prem + EXPENSE; seg["bus"] = seg.pred / seg.prem + EXPENSE
res["segments"] = int(len(seg)); res["loss_segments_actual"] = int((seg.act > 1).sum())
res["busla_flagged_correct"] = int(((seg.bus > 1) & (seg.act > 1)).sum()); res["busla_false_alarms"] = int(((seg.bus > 1) & (seg.act <= 1)).sum())
res["average_method_flags"] = 0 if port_lr + EXPENSE <= 1 else len(seg)
json.dump(res, open("newseg_results.json", "w"), indent=1); print("NEWSEG", json.dumps(res))
