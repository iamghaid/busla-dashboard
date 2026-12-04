"""Busla step 2 on REAL renewal data (eudirectlapse: 23,060 motor renewal offers, real prices, real lapse).
Per customer: profit = offered price - technical premium (insurer's own required price). Lapse model predicts who leaves.
Decision rules: losing -> raise toward technical price (cap +20%) or don't renew at a loss; profitable & likely to leave -> protect."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
d = pd.read_pickle("data2/lapse.pkl")
d["chg"] = d.prem_final / d.prem_last - 1; d["mkt"] = d.prem_final / d.prem_market - 1
F = ['polholder_age','polholder_BMCevol','polholder_diffdriver','polholder_job','policy_age','policy_caruse','policy_nbcontract',
     'prem_freqperyear','vehicl_age','vehicl_agepurchase','vehicl_garage','vehicl_powerkw','vehicl_region','chg','mkt']
mono = [1 if f in ("chg", "mkt") else 0 for f in F]          # higher price -> never lower lapse
tr, te = train_test_split(d, test_size=0.3, random_state=42, stratify=d.lapse)
p = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.8,
         monotone_constraints=mono, verbose=-1, seed=42)
fit, val = train_test_split(tr, test_size=0.2, random_state=42, stratify=tr.lapse)
m = lgb.train(p, lgb.Dataset(fit[F], fit.lapse), 1000, valid_sets=[lgb.Dataset(val[F], val.lapse)], callbacks=[lgb.early_stopping(60, verbose=False)])
te = te.copy(); te["p"] = m.predict(te[F]); auc = roc_auc_score(te.lapse, te.p)
te["dec"] = pd.qcut(te.p.rank(method="first"), 10, labels=False)
lift = te.groupby("dec").agg(pred=("p", "mean"), actual=("lapse", "mean"), n=("p", "size")).reset_index()
def keep_at(rows, new_price):
    x = rows[F].copy(); x["chg"] = new_price / rows.prem_last - 1; x["mkt"] = new_price / rows.prem_market - 1
    return 1 - m.predict(x)
te["margin"] = te.prem_final - te.prem_pure
te["exp_now"] = (1 - te.p) * te.margin
CAP = 0.20; risk_cut = te.p.quantile(0.8)
target = np.minimum(te.prem_pure, te.prem_final * (1 + CAP))
lose = te.margin < 0
reach = lose & (te.prem_pure <= te.prem_final * (1 + CAP))
te["grp"] = np.select([reach, lose & ~reach, (~lose) & (te.p >= risk_cut)], ["raise", "letgo", "protect"], "keep")
new_price = np.where(lose, target, te.prem_final)
te["keep_new"] = keep_at(te, pd.Series(new_price, index=te.index))
te["exp_busla"] = np.where(te.grp == "letgo", np.maximum(0, te.keep_new * (new_price - te.prem_pure)) * 0 + np.minimum(0, 0),  # not renewed at a loss -> 0
                   te.keep_new * (new_price - te.prem_pure))
te.loc[te.grp == "letgo", "exp_busla"] = 0.0
te.loc[te.grp.isin(["protect", "keep"]), "exp_busla"] = te.exp_now
G = te.groupby("grp").agg(customers=("p", "size"), margin_now=("exp_now", "sum"), margin_busla=("exp_busla", "sum"),
                          lapse_pred=("p", "mean"), lapse_actual=("lapse", "mean"), avg_margin=("margin", "mean")).reindex(["raise", "letgo", "protect", "keep"])
at_risk = float((te.p * te.margin)[te.grp == "protect"].sum())
# real observation: lapse by price change band (all data)
d["band"] = pd.cut(d.chg, [-1, -0.03, 0.03, 0.2, 9], labels=["down", "same", "up_0_20", "up_20plus"])
obs = d.groupby("band", observed=True).lapse.agg(["mean", "size"]).round(4).reset_index()
R = dict(customers=int(len(d)), test=int(len(te)), lapse_rate=round(float(d.lapse.mean()), 4), auc=round(auc, 3),
         top10_lapse=round(float(lift.actual.iloc[-1]), 4), bottom10_lapse=round(float(lift.actual.iloc[0]), 4),
         underpriced_share=round(float((d.prem_final < d.prem_pure).mean()), 4),
         expected_margin_now=round(float(te.exp_now.sum())), expected_margin_busla=round(float(te.exp_busla.sum())),
         profit_at_risk_protect=round(at_risk), risk_cut=round(float(risk_cut), 3),
         groups={k: {kk: (round(float(vv), 4) if isinstance(vv, float) else int(vv)) for kk, vv in r.items()} for k, r in G.iterrows()},
         lapse_by_price_change=obs.to_dict("records"))
json.dump(R, open("renew_results.json", "w"), indent=1, default=str); print(json.dumps(R, indent=1, default=str))
lift.to_csv("dash/renew_lift.csv", index=False)
G.reset_index().rename(columns={"index": "grp"}).to_csv("dash/renew_groups.csv", index=False)
