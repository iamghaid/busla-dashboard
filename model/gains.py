"""Cumulative gains (Lorenz) curves: share of claims captured when policies are ranked by Busla vs by the current tariff."""
import runpy, numpy as np, pandas as pd
g = runpy.run_path("busla.py", run_name="x"); te = g["te"]
def curve(score):
    o = np.argsort(-score.values); c = te.Cost.values[o]; w = te.Exposure.values[o]
    cw = np.cumsum(w) / w.sum(); cc = np.cumsum(c) / c.sum()
    xs = np.linspace(0, 1, 21); return np.interp(xs, np.r_[0, cw], np.r_[0, cc])
xs = np.linspace(0, 1, 21)
b = curve(te.pred_cost / te.Exposure); t = curve(te.Premium / te.Exposure)
pd.DataFrame({"share_policies": xs.round(2), "busla": b.round(4), "tariff": t.round(4), "random": xs.round(4)}).to_csv("dash/gains.csv", index=False)
print(pd.read_csv("dash/gains.csv").iloc[[2, 4, 10]])
