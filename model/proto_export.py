"""Sample of REAL test customers (eudirectlapse) with Busla's decision, for the renewal-decisions prototype."""
import runpy, json, numpy as np, pandas as pd
g = runpy.run_path("renew.py", run_name="x"); te = g["te"].copy()
te["new_price"] = np.where(te.grp == "raise", np.minimum(te.prem_pure, te.prem_final * 1.2), te.prem_final)
te["exp_after"] = np.where(te.grp == "letgo", 0.0, np.where(te.grp == "raise", te.keep_new * (te.new_price - te.prem_pure), te.exp_now))
rng = 7
parts = [te[te.grp == "raise"].sample(45, random_state=rng), te[te.grp == "protect"].sample(30, random_state=rng),
         te[te.grp == "keep"].sample(40, random_state=rng), te[te.grp == "letgo"]]
s = pd.concat(parts).sample(frac=1, random_state=rng)
rows = []
for i, (idx, r) in enumerate(s.iterrows()):
    rows.append(dict(id=f"C-{10000 + int(idx)}", age=int(r.polholder_age), veh_age=int(r.vehicl_age), power=str(r.vehicl_powerkw),
        region=str(r.vehicl_region), tenure=int(r.policy_age), contracts=int(r.policy_nbcontract), pay=str(r.prem_freqperyear),
        last=round(float(r.prem_last), 2), offer=round(float(r.prem_final), 2), tech=round(float(r.prem_pure), 2), market=round(float(r.prem_market), 2),
        chg=round(float(r.chg), 4), p=round(float(r.p), 4), grp=str(r.grp), new=round(float(r.new_price), 2),
        now=round(float(r.exp_now), 2), after=round(float(r.exp_after), 2), left=int(r.lapse)))
meta = dict(test=int(len(te)), risk_cut=float(g["risk_cut"]), sample=len(rows))
open("dash/proto_data.js", "w").write("const P=" + json.dumps(dict(meta=meta, rows=rows), ensure_ascii=False) + ";")
print(meta, s.grp.value_counts().to_dict(), round(s.exp_now.sum()), round(s.exp_after.sum()))
