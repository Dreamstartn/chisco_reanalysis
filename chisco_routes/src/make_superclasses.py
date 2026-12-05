"""Route C step 1 (text only, no EEG): cluster the 39 Chisco categories into superclasses from LaBSE centroids.
Primary k = 6 fixed before any EEG result; k = 4 and 8 reported as sensitivity."""
import json, os, numpy as np, pandas as pd


def ward_labels(X, k):
    """Plain agglomerative Ward clustering (Lance-Williams via centroid/size form), returns labels 0..k-1."""
    clusters = {i: [i] for i in range(len(X))}
    while len(clusters) > k:
        keys = list(clusters); best = None
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                A, B = clusters[keys[a]], clusters[keys[b]]
                ca, cb = X[A].mean(0), X[B].mean(0)
                d = len(A) * len(B) / (len(A) + len(B)) * np.sum((ca - cb) ** 2)
                if best is None or d < best[0]:
                    best = (d, keys[a], keys[b])
        _, a, b = best
        clusters[a] = clusters[a] + clusters.pop(b)
    lab = np.zeros(len(X), int)
    for j, (_, mem) in enumerate(sorted(clusters.items(), key=lambda kv: min(kv[1]))):
        lab[mem] = j
    return lab
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--stage1-dir', required=True, help='stage1_chisco folder (results/ and data/embeddings/)')
ap.add_argument('--classnumber', required=True, help='classnumber.json from the Chisco pkl root')
ap.add_argument('--out', default='superclass_map.csv')
_a = ap.parse_args()
R = _a.stage1_dir
names = json.load(open(_a.classnumber, encoding='utf-8'))
u = pd.read_csv(os.path.join(R, 'data', 'embeddings', 'unique_sentences.csv'))
E = np.load(os.path.join(R, 'data', 'embeddings', 'labse_unique.npy'))
E = E / np.linalg.norm(E, axis=1, keepdims=True)
idx = {t: i for i, t in enumerate(u.text)}
m = pd.concat([pd.read_csv(os.path.join(R, 'results', f'linear_sub-0{k}_meta.csv')) for k in range(1, 6)])[['text', 'category']].drop_duplicates()
m = m[m.text.isin(idx)]
cent = np.stack([E[[idx[t] for t in m.text[m.category == c]]].mean(0) for c in range(39)])
cent /= np.linalg.norm(cent, axis=1, keepdims=True)
out = pd.DataFrame({'category': range(39), 'name': [names[str(c)] for c in range(39)],
                    'n_sentences': [int((m.category == c).sum()) for c in range(39)]})
for k in (4, 6, 8):
    out[f'super_k{k}'] = ward_labels(cent, k)
out.to_csv(_a.out, index=False, encoding='utf-8-sig')
# separability of superclasses in text space: nearest-centroid accuracy on sentences (text-side ceiling)
for k in (4, 6, 8):
    lab = out.set_index('category')[f'super_k{k}']
    y = m.category.map(lab).values; X = E[[idx[t] for t in m.text]]
    C = np.stack([X[y == j].mean(0) for j in range(k)])
    acc = np.mean(np.argmax(X @ C.T, 1) == y)
    sizes = np.bincount(y)
    print(f'k={k} sizes={sizes.tolist()} text-side nearest-centroid acc={acc:.3f} chance={1/k:.3f} prior={((sizes/sizes.sum())**2).sum():.3f}')
for j in range(6):
    print(j, ' / '.join(out.name[out.super_k6 == j]))
print('n unique sentences mapped', len(m))
