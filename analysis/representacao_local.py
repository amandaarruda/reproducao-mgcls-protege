"""Testa organização local da representação e GP com tamanho, usando as consultas fixas."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.metrics import average_precision_score, roc_auc_score, ndcg_score

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pca-csv', type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    root = a.repo / 'results/final'
    d = pd.read_csv(root / 'evaluation_ranking.csv').set_index('objid').sort_index()
    ids = d.index[d.human_label < 0]
    q = d.index[d.human_label >= 1]
    y = d.loc[ids, 'ground_truth_label'].to_numpy()
    pos = y >= 4
    x = pd.read_csv(a.pca_csv, index_col='objid') if a.pca_csv else pd.read_parquet(root / 'pca_features.parquet')
    x = x.loc[d.index]
    sizes = pd.read_csv(Path(__file__).with_name('tamanhos_catalogo_original.csv')).set_index('objid').loc[d.index, 'obj_size_pixels']
    bins = pd.qcut(sizes.loc[ids], 5, duplicates='drop')
    groups = [np.flatnonzero(bins == b) for b in bins.cat.categories]
    rng = np.random.default_rng(42)
    perms = np.tile(pos, (2000, 1))
    for row in perms:
        for g in groups:
            row[g] = rng.permutation(row[g])
    rows = []
    for k in (5, 10, 20, 30):
        z = x.loc[ids].iloc[:, :k].to_numpy()
        nn = NearestNeighbors(n_neighbors=11).fit(z)
        raw = nn.kneighbors(z, return_distance=False)
        idx = np.array([r[r != i][:10] for i, r in enumerate(raw)])
        assert idx.shape == (931, 10)
        observed = float(pos[idx][pos].mean())
        null = np.array([r[idx][r].mean() for r in perms])
        rows.append(dict(componentes=k, fracao_vizinhos=observed, nulo_media=null.mean(), nulo_p025=np.quantile(null, 0.025), nulo_p975=np.quantile(null, 0.975), p_perm=(1 + (null >= observed).sum()) / (len(null) + 1)))
    pd.DataFrame(rows).to_csv(a.out / 'vizinhos.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    z = ((sizes - sizes.mean()) / sizes.std()).to_numpy()[:, None]
    model = GaussianProcessRegressor(kernel=Matern() + WhiteKernel()).fit(z[d.index.isin(q)], d.loc[q, 'ground_truth_label'])
    sc = model.predict(z[d.index.isin(ids)])
    o = np.argsort(-sc, kind='stable')
    m = dict(modelo='GP tamanho', hits100=int(pos[o[:100]].sum()), hits140=int(pos[o[:140]].sum()), hits200=int(pos[o[:200]].sum()), AP=average_precision_score(pos, sc), AUC=roc_auc_score(pos, sc), NDCG100=ndcg_score((y - 1)[None, :], sc[None, :], k=100))
    pd.DataFrame([m]).to_csv(a.out / 'gp_tamanho.csv', index=False)
    print(m)
if __name__ == '__main__':
    main()
