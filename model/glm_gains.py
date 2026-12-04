import runpy, numpy as np, pandas as pd, json, os
os.environ["BUSLA_OUT"]="glm/"
g = runpy.run_path("busla_glm.py", run_name="x"); te = g["te"]
def cap(score, share):
    o = np.argsort(-score.values); c = te.Cost.values[o]; e = te.Exposure.values[o]
    ce = np.cumsum(e)/e.sum(); cc = np.cumsum(c)/c.sum(); return float(np.interp(share, ce, cc))
b = te.pred_cost/te.Exposure; t = te.Premium/te.Exposure
print(json.dumps({s: dict(busla=round(cap(b,s),3), glm=round(cap(t,s),3)) for s in (0.05,0.1,0.2)}))
