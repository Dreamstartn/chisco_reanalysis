import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd()); import chisco_data as cd
out={}
for sub in ["sub-01","sub-02","sub-03"]:
    texts=[]
    for r in range(1,46):
        X,t=cd.load_pkl_run(sub,r,"imagine",channels=slice(0,1)); texts+=list(t); del X
    s=pd.Series(texts); cm=cd.load_category_map()
    out[sub]=dict(n=len(s), n_unique=int(s.nunique()), n_dup_extra=int(len(s)-s.nunique()), n_unmapped=int(s.map(cm).isna().sum()))
    print(sub,out[sub],flush=True)
json.dump(out,open("p2r_epoch_counts.json","w"),indent=1)
