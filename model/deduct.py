"""Rescue option 2 on REAL claim amounts: how much a per-claim deductible (excess) cuts each segment's claims."""
import runpy, json, numpy as np, pandas as pd
g = runpy.run_path("busla.py", run_name="x"); te, S, SEG, E = g["te"], g["S"], g["SEG"], g["EXPENSE"]
c = S[S.IDpol.isin(te.IDpol)].merge(te[["IDpol", "segment"]], on="IDpol")
rows = []
for D in (250, 500, 1000):
    c[f"cut{D}"] = np.minimum(c.ClaimAmount, D)
agg = c.groupby("segment").agg(total=("ClaimAmount", "sum"), n=("ClaimAmount", "size"), **{f"cut{D}": (f"cut{D}", "sum") for D in (250, 500, 1000)})
for D in (250, 500, 1000): agg[f"red{D}"] = (agg[f"cut{D}"] / agg.total).round(4)
agg = agg.loc[agg.index.isin(SEG.index)]
out = agg[["n", "red250", "red500", "red1000"]].reset_index()
out.to_csv("dash/deductible.csv", index=False)
tot = {D: round(float(c[f"cut{D}"].sum() / c.ClaimAmount.sum()), 4) for D in (250, 500, 1000)}
small = round(float((c.ClaimAmount <= 1000).mean()), 4)
print(json.dumps(dict(portfolio_reduction=tot, share_claims_under_1000=small, segments=len(out))))
print(out.describe())
