import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd()); import chisco_data as cd
texts=[]
for r in range(1,46):
    X,t=cd.load_pkl_run("sub-01",r,"imagine",channels=slice(0,1)); texts+=list(t); del X
t=np.array(texts,dtype=object); idx=np.arange(len(t)); va=idx%5==1; tr=~va
seen=set(t[va]); print(len(t), va.sum(), tr.sum(), sum(x in seen for x in t[tr]))
