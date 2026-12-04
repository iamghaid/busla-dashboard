"""Export dashboard + 3D data against the realistic GLM tariff (industry-standard rating factors)."""
import runpy, os, json, numpy as np, pandas as pd
os.environ["BUSLA_OUT"] = "glm/"
g = runpy.run_path("busla_glm.py", run_name="x")
te, SEG, E, lift = g["te"].copy(), g["SEG"].copy(), g["EXPENSE"], g["lift"]
# segments
AR = {"18-25": "18-25 سنة", "26-35": "26-35 سنة", "36-50": "36-50 سنة", "51-65": "51-65 سنة", "66+": "66+ سنة",
      "new 0-2": "مركبة جديدة", "mid 3-7": "مركبة 3-7 سنوات", "old 8+": "مركبة 8+ سنوات", "urban": "مدينة", "rural": "خارج المدن",
      "has-malus": "له سجل حوادث", "clean": "سجل نظيف"}
seg = pd.DataFrame({"segment": SEG.index, "segment_ar": [" · ".join(AR[p] for p in s.split(" | ")) for s in SEG.index],
    "policies": SEG.pols.values, "premium": SEG.prem.round().values, "claims": SEG.cost.round().values,
    "cr_busla": (SEG.lr_busla + E).round(3).values, "cr_history": (SEG.lr_hist + E).round(3).values, "cr_actual": SEG.cr_actual.round(3).values})
seg.sort_values("cr_busla", ascending=False).to_csv("dash/segments.csv", index=False)
# lift (cost per 100 incl. claims only, as before)
lf = lift.reset_index(); lf["group"] = lf.dec + 1
pd.DataFrame({"group": lf.group, "premium": lf.prem.round(), "claims": lf.cost.round(), "cost_per_100": (lf.lr * 100).round(1)}).to_csv("dash/lift.csv", index=False)
# gains: busla vs GLM tariff vs basic tariff (from the earlier run, same split/seed)
def curve(score):
    o = np.argsort(-score.values); c = te.Cost.values[o]; w = te.Exposure.values[o]
    cw = np.cumsum(w) / w.sum(); cc = np.cumsum(c) / c.sum(); xs = np.linspace(0, 1, 21)
    return np.interp(xs, np.r_[0, cw], np.r_[0, cc])
xs = np.linspace(0, 1, 21); basic = pd.read_csv("dash/basic/gains.csv")
pd.DataFrame({"share_policies": xs.round(2), "busla": curve(te.pred_cost / te.Exposure).round(4), "tariff": curve(te.Premium / te.Exposure).round(4),
              "basic": basic.tariff.values, "random": xs.round(4)}).to_csv("dash/gains.csv", index=False)
# summary
R = json.load(open("glm/results.json")); old = pd.read_csv("dash/basic/summary.csv").iloc[0].to_dict()
old.update(gini_busla=R["policy_level"]["gini_busla"], gini_tariff=R["policy_level"]["gini_current_tariff"], gini_basic=0.118,
           top10_cost_per_100=round(lf.lr.iloc[-1] * 100, 1), bottom10_cost_per_100=round(lf.lr.iloc[0] * 100, 1),
           test_unseen=R["data"]["test_unseen"])
pd.DataFrame([old]).to_csv("dash/summary.csv", index=False)
# 3D cloud (same rules as cloud.py)
TG, CAP, EL = 0.98, 0.30, 1.0
SEG["cr_b"] = SEG.lr_busla + E; SEG["u"] = np.where(SEG.cr_b > TG, np.minimum(SEG.cr_b / TG - 1, CAP), 0.0)
t = te[te.segment.isin(SEG.index)].copy(); t["u"] = t.segment.map(SEG.u); t["keep"] = (1 - EL * t.u).clip(lower=0)
t["dec"] = pd.qcut((t.pred_cost / t.Exposure).rank(method="first"), 10, labels=False)
def ds(after):
    prem = t.Premium * ((1 + t.u) * t.keep if after else 1); cost = t.Cost * (t.keep if after else 1)
    return pd.DataFrame({"p": prem, "c": cost, "dec": t.dec}).groupby("dec").sum()
b, a = ds(False), ds(True)
decs = [[round(float(b.c[i] / b.p[i] * 100), 1), round(float(a.c[i] / a.p[i] * 100), 1), round(float((t[t.dec == i].u > 0).mean()), 3)] for i in range(10)]
base = float((SEG.prem * (1 - E) - SEG.cost).sum())
rep = float(np.where(SEG.u > 0, SEG.prem * (1 + SEG.u) * (1 - E) - SEG.cost, SEG.prem * (1 - E) - SEG.cost).sum())
aft = float(np.where(SEG.u > 0, (1 - EL * SEG.u) * (SEG.prem * (1 + SEG.u) * (1 - E) - SEG.cost), SEG.prem * (1 - E) - SEG.cost).sum())
s = t.sample(9000, random_state=7); rng = np.random.default_rng(7)
pts = "".join(chr(48 + int(dd) * 8 + int(c > 0) * 4 + (2 if u > 0 else 0) + int(l)) for dd, c, u, l in zip(s.dec, s.Cost, s.u, rng.random(9000) < (1 - s.keep.values)))
out = {"n": int(len(t)), "dec": decs, "money": {"base": round(base), "repriced": round(rep), "after": round(aft)}, "flag": int((SEG.u > 0).sum()), "pts": pts}
open("dash/cloud_inline.js", "w").write("const D=" + json.dumps(out, ensure_ascii=False) + ";")
print(json.dumps({k: v for k, v in out.items() if k != "pts"}))
print(pd.read_csv("dash/gains.csv").iloc[[2, 4]]); print(pd.read_csv("dash/summary.csv").T)
print(seg.cr_busla.describe(), (seg.cr_busla > 1).sum(), (seg.cr_actual > 1).sum())
