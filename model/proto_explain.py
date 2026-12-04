"""Per-customer churn explanations (LightGBM pred_contrib) and churn at Busla's proposed price, for the prototype assistant."""
import runpy, json, numpy as np, pandas as pd
g = runpy.run_path("renew.py", run_name="x"); te = g["te"].copy(); m = g["m"]; F = g["F"]
P = json.loads(open("dash/proto_data.js").read()[len("const P="):-1])
ids = [int(r["id"][2:]) - 10000 for r in P["rows"]]
X = te.loc[ids, F]
C = m.predict(X, pred_contrib=True)          # log-odds contributions + bias
base = float(C[0, -1])
def nwp(r):
    if r.prem_final >= r.prem_pure or (r.prem_pure - r.prem_final) / r.prem_final < 0.005: return r.prem_final
    return min(r.prem_pure, max(r.prem_final, r.prem_last * 1.2))
new = te.loc[ids].apply(nwp, axis=1)
x2 = X.copy(); x2["chg"] = new / te.loc[ids].prem_last - 1; x2["mkt"] = new / te.loc[ids].prem_market - 1
pnew = m.predict(x2)
for r, c, pn, i in zip(P["rows"], C, pnew, ids):
    f = sorted([(F[k], float(c[k])) for k in range(len(F))], key=lambda t: -abs(t[1]))[:4]
    row = te.loc[i]
    r["why"] = [[n, round(v, 3), str(row[n]) if n not in ("chg", "mkt") else round(float(row[n]), 3)] for n, v in f]
    r["p_new"] = round(float(pn), 4)
P["meta"]["base_logit"] = round(base, 3)
P["meta"]["base_p"] = round(float(1 / (1 + np.exp(-base))), 4)
open("dash/proto_data.js", "w").write("const P=" + json.dumps(P, ensure_ascii=False) + ";")
print(P["meta"]); print(P["rows"][0]["why"], P["rows"][0]["p"], P["rows"][0]["p_new"])
import collections; print(collections.Counter(w[0] for r in P["rows"] for w in r["why"][:2]))
print({n: sorted(set(str(v) for v in te[n].unique()))[:12] for n in ["polholder_BMCevol","polholder_job","policy_caruse","vehicl_garage","polholder_diffdriver","prem_freqperyear","vehicl_agepurchase"]})
