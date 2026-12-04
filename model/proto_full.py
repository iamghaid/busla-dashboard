"""All 6,918 real held-out renewals (eudirectlapse test split) with Busla's decision, churn drivers and churn at the proposed price."""
import runpy, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
g = runpy.run_path("renew.py", run_name="x"); te = g["te"].copy(); m = g["m"]; F = g["F"]
X = te[F]; C = m.predict(X, pred_contrib=True)
lose = te.prem_final < te.prem_pure
small = (te.prem_pure - te.prem_final) / te.prem_final < 0.005
cap = np.maximum(te.prem_final, te.prem_last * 1.2)
nw = np.where(lose & ~small, np.minimum(te.prem_pure, cap), te.prem_final)
x2 = X.copy(); x2["chg"] = nw / te.prem_last - 1; x2["mkt"] = nw / te.prem_market - 1
pn = m.predict(x2)
risk_cut = float(g["risk_cut"])
dec = np.where(lose & ~small, np.where(te.prem_pure - nw > 0.5, "deduct", "raise"), np.where(te.p >= risk_cut, "protect", "keep"))
now = (1 - te.p) * (te.prem_final - te.prem_pure)
after = np.where(np.isin(dec, ["raise", "deduct"]), 0.0, now)
rows = []
for k, (i, r) in enumerate(te.iterrows()):
    c = C[k]; top = np.argsort(-np.abs(c[:-1]))[:4]
    why = [[F[j], round(float(c[j]), 3), (round(float(r[F[j]]), 3) if F[j] in ("chg", "mkt") else str(r[F[j]]))] for j in top]
    rows.append([f"C-{10000+int(i)}", int(r.polholder_age), int(r.vehicl_age), str(r.vehicl_powerkw), str(r.vehicl_region), int(r.policy_age),
                 int(r.policy_nbcontract), str(r.prem_freqperyear), round(float(r.prem_last), 2), round(float(r.prem_final), 2), round(float(r.prem_pure), 2),
                 round(float(r.prem_market), 2), round(float(nw[k]), 2), round(float(r.p), 4), round(float(pn[k]), 4), str(dec[k]),
                 round(float(now.iloc[k]), 2), round(float(after[k]), 2), int(r.lapse), why])
cols = ["id","age","veh_age","power","region","tenure","contracts","pay","last","offer","tech","market","nw","p","p_new","g","now","after","left","why"]
meta = dict(n=len(rows), train=int(len(g["fit"]) + len(g["val"])), auc=round(float(roc_auc_score(te.lapse, te.p)), 3), risk_cut=round(risk_cut, 4),
            base_p=round(float(1/(1+np.exp(-C[0, -1]))), 4), lapse_rate=round(float(te.lapse.mean()), 4))
json.dump(dict(meta=meta, cols=cols, rows=rows), open("/home/claude/busla_proto/full.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(meta, pd.Series(dec).value_counts().to_dict(), round(now.sum()), round(after.sum()))
