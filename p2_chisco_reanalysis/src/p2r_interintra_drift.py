
import numpy as np, pandas as pd, json
from threadpoolctl import threadpool_limits
rng=np.random.default_rng(7)
def rownorm(X):
    X=X-X.mean(1,keepdims=True)
    return (X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-12)).astype(np.float32)
out={}
with threadpool_limits(2):
  for coh,fz,fm in [("discovery","chisco_matched_features.npz","chisco_matched_meta.csv"),
                    ("confirmation","confirm_features.npz","confirm_meta.csv")]:
    Z=np.load(fz); M=pd.read_csv(fm)
    for sub,m in M.groupby("subject"):
        gi=m.index.values; run=m.run.values; cat=m.category.values; n=len(m)
        F=Z["imagined"][gi].astype(np.float64)
        Xn=rownorm((F-F.mean(0))/(F.std(0)+1e-8)); del F
        a=rng.integers(0,n,300000); b=rng.integers(0,n,300000)
        k=a!=b; a,b=a[k],b[k]
        r=np.einsum("ij,ij->i",Xn[a],Xn[b]); d=np.abs(run[a]-run[b]); same=cat[a]==cat[b]
        bins=np.arange(0,46,3); idx=np.digitize(d,bins)-1
        curve=[float(np.nanmean(r[idx==t])) if (idx==t).sum()>50 else None for t in range(len(bins)-1)]
        out[sub]=dict(cohort=coh,bins=bins[:-1].tolist(),curve=curve,
                      med_same=float(np.median(d[same])),med_diff=float(np.median(d[~same])),
                      hist_same=np.histogram(d[same],bins=np.arange(0,46,3),density=True)[0].tolist(),
                      hist_diff=np.histogram(d[~same],bins=np.arange(0,46,3),density=True)[0].tolist())
        print(sub,"ok",flush=True)
json.dump(out,open("p2r_interintra_drift.json","w"),indent=1)
