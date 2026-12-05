import numpy as np, pandas as pd, os
from sentence_transformers import SentenceTransformer
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
import repo_paths as rp  # local data folders: see paths.example.cfg
meta=pd.concat([pd.read_csv("chisco_matched_meta.csv"),pd.read_csv("confirm_meta.csv")],ignore_index=True)
texts=sorted(set(meta.text.astype(str)))
m=SentenceTransformer(rp.LABSE_MODEL,device="cpu")
E=m.encode(texts,batch_size=64,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False)
np.save("p2r_labse_emb.npy",E.astype(np.float32)); pd.DataFrame({"text":texts}).to_csv("p2r_labse_texts.csv",index=False); print(E.shape)
