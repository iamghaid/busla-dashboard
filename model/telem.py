"""Can operational/usage data predict claims before any claims history? (catelematic13: 100,000 policies,
synthetic dataset emulated from a real Canadian insurer's telematics + claims data; So, Boucher & Valdez 2021)."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import train_test_split
d = pd.read_pickle("data3/catelematic13.pkl")
d["expo"] = d.Duration / 365.0
d["miles_per_year"] = d["Total.miles.driven"] / d.expo.clip(lower=0.05)
TEL = [c for c in d.columns if c.startswith(("Pct.", "Accel.", "Brake.", "Left.", "Right.")) or c in ("Annual.pct.driven", "miles_per_year", "Avgdays.week")]
CLASSIC = ["Insured.age", "Car.age", "Marital", "Car.use", "Credit.score", "Region", "Annual.miles.drive", "Years.noclaims", "Territory"]
NOHIST = [c for c in CLASSIC if c not in ("Years.noclaims",)]
for c in ["Marital", "Car.use", "Region", "Territory"]: d[c] = d[c].astype("category")
tr, te = train_test_split(d, test_size=0.3, random_state=42)
def run(F):
    fit, val = train_test_split(tr, test_size=0.2, random_state=42)
    p = dict(objective="poisson", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8, verbose=-1, seed=42)
    m = lgb.train(p, lgb.Dataset(fit[F], fit.NB_Claim / fit.expo, weight=fit.expo), 3000,
                  valid_sets=[lgb.Dataset(val[F], val.NB_Claim / val.expo, weight=val.expo)], callbacks=[lgb.early_stopping(100, verbose=False)])
    s = m.predict(te[F]); o = np.argsort(-s); y = te.NB_Claim.values[o]; w = te.expo.values[o]
    cw = np.cumsum(w) / w.sum(); cy = np.cumsum(y) / y.sum()
    top10 = float(np.interp(0.1, np.r_[0, cw], np.r_[0, cy]))
    o2 = np.argsort(s); cy2 = np.cumsum(te.NB_Claim.values[o2]) / te.NB_Claim.sum(); cw2 = np.cumsum(te.expo.values[o2]) / te.expo.sum()
    gini = float(1 - 2 * np.trapezoid(np.r_[0, cy2], np.r_[0, cw2]))
    imp = sorted(zip(F, m.feature_importance("gain")), key=lambda x: -x[1])[:6]
    return dict(top10=round(top10, 3), gini=round(gini, 3), top=[(a, round(float(b))) for a, b in imp])
R = {"policies": int(len(d)), "claim_rate": round(float((d.NB_Claim > 0).mean()), 4),
     "classic_with_history": run(CLASSIC), "classic_plus_usage": run(CLASSIC + TEL),
     "no_history_classic": run(NOHIST), "no_history_plus_usage": run(NOHIST + TEL), "usage_only": run(TEL)}
json.dump(R, open("telem_results.json", "w"), indent=1); print(json.dumps(R, indent=1))
