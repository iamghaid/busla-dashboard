"""Busla prototype on real public motor data (freMTPL2: 677,991 French motor policies + claims).

What it does
1. Builds a simple "current tariff" (what a basic pricing would charge) with a loading so the
   portfolio combined ratio is ~101% (like the Saudi motor market, Q2 2026). Assumption, stated.
2. Trains Busla: LightGBM Poisson frequency (exposure offset) x LightGBM Gamma severity.
3. Groups policies into segments and forecasts each segment's loss ratio on UNSEEN policies.
4. Compares Busla with the naive method "carry forward the segment's historical loss ratio".
5. Simulates the financial impact of re-pricing flagged segments, with lapse (customers leaving).
Run: python busla.py   (needs data/freq.pkl, data/sev.pkl)
"""
import json
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import train_test_split

RNG = 42
import os; OUT = os.environ.get("BUSLA_OUT", "")
EXPENSE = 0.15            # expense ratio assumption
TARGET_LR = 0.86          # claims/premium of the current tariff on train -> combined ~101%
CAP = 50_000              # large-claim cap (excess spread as a flat load)

F = pd.read_pickle("data/freq.pkl").reset_index(drop=True)
S = pd.read_pickle("data/sev.pkl").reset_index(drop=True)
F["IDpol"] = F["IDpol"].astype(str).astype(float).astype("int64"); S["IDpol"] = S["IDpol"].astype(str).astype(float).astype("int64")
F["ClaimNb"] = F["ClaimNb"].clip(upper=4); F["Exposure"] = F["Exposure"].clip(upper=1)
F["VehAge"] = F["VehAge"].clip(upper=20); F["DrivAge"] = F["DrivAge"].clip(upper=90)
F["BonusMalus"] = F["BonusMalus"].clip(upper=150)

S["capped"] = S["ClaimAmount"].clip(upper=CAP)
excess_ratio = S["ClaimAmount"].sum() / S["capped"].sum()       # large-loss load
amt = S.groupby("IDpol").agg(Cost=("capped", "sum"), n=("capped", "size")).reset_index()
F = F.merge(amt, on="IDpol", how="left").fillna({"Cost": 0, "n": 0})
F = F[(F.ClaimNb == 0) | (F.n > 0)].copy()                       # keep policies whose claims have amounts
F["ClaimNb"] = np.where(F.n > 0, F.n.clip(upper=4), 0)
F["Cost"] = F["Cost"] * excess_ratio                              # spread large losses back

# segments (what a pricing team would look at)
F["seg_age"] = pd.cut(F.DrivAge, [17, 25, 35, 50, 65, 99], labels=["18-25", "26-35", "36-50", "51-65", "66+"]).astype(str)
F["seg_veh"] = pd.cut(F.VehAge, [-1, 2, 7, 20], labels=["new 0-2", "mid 3-7", "old 8+"]).astype(str)
F["seg_area"] = np.where(F.Density >= 500, "urban", "rural")
F["seg_bm"] = np.where(F.BonusMalus > 50, "has-malus", "clean")
F["segment"] = F.seg_age + " | " + F.seg_veh + " | " + F.seg_area + " | " + F.seg_bm

tr, te = train_test_split(F, test_size=0.3, random_state=RNG)
tr, te = tr.copy(), te.copy()

# ---- 1) current tariff: industry-standard GLM (Poisson frequency x Gamma severity, all classic rating factors, binned)
from sklearn.linear_model import PoissonRegressor, GammaRegressor
def glm_X(d, cols=None):
    z = pd.DataFrame({
        "age": pd.cut(d.DrivAge, [17, 21, 25, 30, 40, 50, 60, 70, 99]).astype(str),
        "veh": pd.cut(d.VehAge, [-1, 0, 2, 5, 10, 15, 20]).astype(str),
        "pow": d.VehPower.clip(upper=12).astype(str),
        "bm": pd.cut(d.BonusMalus, [49, 50, 60, 70, 80, 90, 100, 150]).astype(str),
        "area": d.Area.astype(str), "brand": d.VehBrand.astype(str), "gas": d.VehGas.astype(str),
        "reg": d.Region.astype(str), "dens": pd.cut(np.log(d.Density + 1), 6, labels=False).astype(str)})
    z = pd.get_dummies(z, drop_first=True, dtype=float)
    return z.reindex(columns=cols, fill_value=0.0) if cols is not None else z
Xg = glm_X(tr); GC = Xg.columns
gf = PoissonRegressor(alpha=1e-4, max_iter=1000).fit(Xg, tr.ClaimNb / tr.Exposure, sample_weight=tr.Exposure)
clg = tr[tr.ClaimNb > 0]
gs = GammaRegressor(alpha=1e-3, max_iter=1000).fit(glm_X(clg, GC), clg.Cost / clg.ClaimNb, sample_weight=clg.ClaimNb)
for d in (tr, te):
    xx = glm_X(d, GC); d["Premium"] = gf.predict(xx) * gs.predict(xx) * d.Exposure
k = tr.Cost.sum() / tr.Premium.sum() / TARGET_LR
for d in (tr, te): d["Premium"] *= k

# ---- 2) Busla model: frequency x severity
feats = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "VehBrand", "VehGas", "Area", "Density", "Region"]
cats = ["VehBrand", "VehGas", "Area", "Region"]
def X(d):
    x = d[feats].copy()
    for c in cats: x[c] = x[c].astype("category")
    return x
fit, val = train_test_split(tr, test_size=0.2, random_state=RNG)
pf = dict(objective="poisson", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8, verbose=-1, seed=RNG)
dtr = lgb.Dataset(X(fit), fit.ClaimNb / fit.Exposure, weight=fit.Exposure, categorical_feature=cats)
dva = lgb.Dataset(X(val), val.ClaimNb / val.Exposure, weight=val.Exposure, categorical_feature=cats, reference=dtr)
mf = lgb.train(pf, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])

cl = tr[tr.ClaimNb > 0]
ps = dict(objective="gamma", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, verbose=-1, seed=RNG)
ms = lgb.train(ps, lgb.Dataset(X(cl), cl.Cost / cl.ClaimNb, weight=cl.ClaimNb, categorical_feature=cats), 300)

for d in (tr, te):
    d["pred_cost"] = mf.predict(X(d)) * d.Exposure * ms.predict(X(d))
scale = tr.Cost.sum() / tr.pred_cost.sum()                        # calibrate total
for d in (tr, te): d["pred_cost"] *= scale

# ---- 3) policy-level quality on unseen data (Gini / lift)
def gini(y, p, w):
    o = np.argsort(p); y, w = y[o], w[o]
    cy = np.cumsum(y) / y.sum(); cw = np.cumsum(w) / w.sum()
    return 1 - 2 * np.trapezoid(cy, cw)
g_busla = gini(te.Cost.values, (te.pred_cost / te.Exposure).values, te.Exposure.values)
g_tariff = gini(te.Cost.values, (te.Premium / te.Exposure).values, te.Exposure.values)
te["dec"] = pd.qcut((te.pred_cost / te.Exposure).rank(method="first"), 10, labels=False)
lift = te.groupby("dec").agg(prem=("Premium", "sum"), cost=("Cost", "sum"))
lift["lr"] = lift.cost / lift.prem

# ---- 4) segment forecasting: Busla vs "carry forward historical segment LR"
def seg(d, col): return d.groupby("segment").agg(prem=("Premium", "sum"), cost=(col, "sum"), pols=("Premium", "size"))
hist = seg(tr, "Cost"); hist["lr_hist"] = hist.cost / hist.prem
actual = seg(te, "Cost"); actual["lr_actual"] = actual.cost / actual.prem
busla = seg(te, "pred_cost"); busla["lr_busla"] = busla.cost / busla.prem
SEG = actual.join(hist["lr_hist"]).join(busla["lr_busla"]).dropna()
SEG = SEG[SEG.pols >= 300]
SEG["cr_actual"] = SEG.lr_actual + EXPENSE
w = SEG.prem
mae = lambda a: float(np.average((a - SEG.lr_actual).abs(), weights=w))
loss_seg = SEG.cr_actual > 1.0
def flags(col):
    f = (SEG[col] + EXPENSE) > 1.0
    tp = (f & loss_seg).sum(); fp = (f & ~loss_seg).sum(); fn = (~f & loss_seg).sum()
    money_caught = SEG.loc[f & loss_seg, "cost"].sum() - SEG.loc[f & loss_seg, "prem"].sum() * (1 - EXPENSE)
    return dict(flagged=int(f.sum()), correct=int(tp), false_alarms=int(fp), missed=int(fn),
                precision=round(tp / max(f.sum(), 1), 3), recall=round(tp / max(loss_seg.sum(), 1), 3))

# ---- 5) impact: re-price Busla-flagged segments to target CR 98%, with lapse elasticity
def impact(elasticity):
    out = 0.0; base = 0.0
    for s, r in SEG.iterrows():
        prem, cost = r.prem, r.cost
        base += prem * (1 - EXPENSE) - cost
        if r.lr_busla + EXPENSE > 1.0:
            uplift = min((r.lr_busla + EXPENSE) / 0.98 - 1, 0.30)      # cap rate change at +30%
            keep = max(0.0, 1 - elasticity * uplift)
            out += keep * (prem * (1 + uplift) * (1 - EXPENSE) - cost)
        else:
            out += prem * (1 - EXPENSE) - cost
    return base, out
base_res, _ = impact(0.0)
imp = {e: impact(e)[1] - base_res for e in (0.5, 1.0, 1.5)}

R = dict(
    data=dict(policies=int(len(F)), claims=int(F.ClaimNb.sum()), train=int(len(tr)), test_unseen=int(len(te)),
              segments_evaluated=int(len(SEG)), large_loss_load=round(float(excess_ratio), 3)),
    portfolio_test=dict(premium=round(te.Premium.sum()), claims=round(te.Cost.sum()),
                        combined_ratio=round(te.Cost.sum() / te.Premium.sum() + EXPENSE, 3)),
    policy_level=dict(gini_busla=round(g_busla, 3), gini_current_tariff=round(g_tariff, 3),
                      top10pct_loss_ratio=round(float(lift.lr.iloc[-1]), 3), bottom10pct_loss_ratio=round(float(lift.lr.iloc[0]), 3)),
    segment_forecast=dict(mae_busla=round(mae(SEG.lr_busla), 3), mae_carry_forward=round(mae(SEG.lr_hist), 3),
                          loss_making_segments_actual=int(loss_seg.sum()),
                          busla=flags("lr_busla"), carry_forward=flags("lr_hist")),
    impact_test_portfolio=dict(baseline_result=round(base_res), gain_by_elasticity={str(k): round(v) for k, v in imp.items()}),
    top_drivers=dict(sorted(zip(feats, mf.feature_importance("gain").round().tolist()), key=lambda x: -x[1])),
)
worst = SEG.assign(cr_busla=SEG.lr_busla + EXPENSE).sort_values("cr_busla", ascending=False).head(8)
R["worst_segments"] = [dict(segment=s, policies=int(r.pols), cr_busla=round(r.cr_busla, 3), cr_actual=round(r.cr_actual, 3),
                            cr_carry_forward=round(r.lr_hist + EXPENSE, 3)) for s, r in worst.iterrows()]
json.dump(R, open(OUT+"results.json", "w"), indent=1, ensure_ascii=False)
SEG.to_csv(OUT+"segments.csv"); lift.to_csv(OUT+"lift.csv")
print(json.dumps(R, indent=1, ensure_ascii=False))
