"""Reproduz análises da versão final. Dependências: pandas, numpy, scipy, scikit-learn, pyarrow."""
import os
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
import argparse, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.special import ndtr
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.metrics import average_precision_score, roc_auc_score, ndcg_score
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)

def measures(y, s):
    order = np.argsort(-s, kind='stable')
    pos = y >= 4
    return dict(hits100=int(pos[order[:100]].sum()), AP=average_precision_score(pos, s), AUC=roc_auc_score(pos, s), NDCG100=ndcg_score((y - 1)[None, :], s[None, :], k=100))

def run(task):
    X, y, seed, policy, initial = task
    rng = np.random.default_rng(seed + 10000)
    q = list(initial)
    for _ in range(10):
        model = GaussianProcessRegressor(kernel=Matern() + WhiteKernel()).fit(X[q], y[q])
        mu, sd = model.predict(X, return_std=True)
        if len(q) == 100:
            break
        remaining = np.setdiff1d(np.arange(len(y)), q)
        if policy == 'Aleatoria':
            nxt = rng.choice(remaining, 10, replace=False)
        else:
            if policy == 'Gulosa':
                a = mu
            elif policy == 'Incerteza':
                a = sd
            else:
                eps = float(policy[-1])
                u = mu - y[q].max() - eps
                z = u / np.maximum(sd, 1e-12)
                a = u * ndtr(z) + sd * norm.pdf(z)
            nxt = remaining[np.argsort(-a[remaining], kind='stable')[:10]]
        q += list(nxt)
    remaining = np.setdiff1d(np.arange(len(y)), q)
    full = measures(y, mu)
    rest = measures(y[remaining], mu[remaining])
    c = int((y[q] >= 4).sum())
    return dict(seed=seed, politica=policy, consultas=c, novas=rest['hits100'], sessao=c + rest['hits100'], full100=full['hits100'], AP_novas=rest['AP'], AUC_novas=rest['AUC'], NDCG_novas=rest['NDCG100'], pool_positivos=int((y[remaining] >= 4).sum()))

def rank_analysis(ad, out):
    base = pd.read_csv(ad / 'ranking_pca_30.csv').set_index('objid')
    ids = base.index[~base.queried]
    y = base.loc[ids, 'ground_truth_label']
    scores = {}
    for tag, path in [('GP5', 'ranking_pca_5'), ('GP10', 'ranking_pca_10'), ('GP20', 'ranking_pca_20'), ('GP30', 'ranking_pca_30'), ('GP30W', 'ranking_pca_30_whitening'), ('SVM20', 'ranking_svm_pca20'), ('SVM30', 'ranking_svm_pca30')]:
        d = pd.read_csv(ad / (path + '.csv')).set_index('objid')
        assert d.loc[ids, 'ground_truth_label'].equals(y) and set(d.index[~d.queried]) == set(ids)
        scores[tag] = d.loc[ids, 'score']
    g, s = (scores['GP30'], scores['SVM20'])
    rg, rs = (g.rank(ascending=False), s.rank(ascending=False))
    scores['Media de postos'] = -(rg + rs) / 2
    scores['RRF60'] = 1 / (60 + rg) + 1 / (60 + rs)
    sizes = pd.read_csv(Path(__file__).with_name('tamanhos_catalogo_original.csv')).set_index('objid').loc[ids, 'obj_size_pixels']
    scores['Tamanho'] = sizes
    rows = []
    for tag, sc in scores.items():
        sc = sc.sort_index()
        order = sc.sort_values(ascending=False, kind='stable').index
        rows.append(dict(modelo=tag, **measures(y.loc[sc.index].to_numpy(), sc.to_numpy()), hits50=int((y.loc[order[:50]] >= 4).sum()), hits140=int((y.loc[order[:140]] >= 4).sum()), hits200=int((y.loc[order[:200]] >= 4).sum())))
    r = pd.DataFrame(rows)
    r.to_csv(out / 'fusao_ndcg.csv', index=False)
    print(r.to_string(index=False), flush=True)
    a, b = (set(g.nlargest(100).index), set(s.nlargest(100).index))
    union = a | b
    pd.DataFrame([{'n_uniao': len(union), 'n_comum': len(a & b), 'hits_uniao': int((y.loc[list(union)] >= 4).sum())}]).to_csv(out / 'uniao.csv', index=False)
    bins = pd.qcut(sizes, 5, duplicates='drop')
    rows = []
    for b in bins.cat.categories:
        idx = bins.index[bins == b]
        target = y.loc[idx] >= 4
        if target.nunique() == 2:
            rows.append(dict(estrato=str(b), n=len(idx), positivos=int(target.sum()), pares=int(target.sum() * (~target).sum()), auc_gp=roc_auc_score(target, g.loc[idx]), auc_tamanho=roc_auc_score(target, sizes.loc[idx])))
    pd.DataFrame(rows).to_csv(out / 'auc_estratos.csv', index=False)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pca-csv', type=Path)
    p.add_argument('--repeticoes', type=int, default=20)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    f = a.repo / 'results/final'
    ad = a.repo / 'results/additional'
    rank_analysis(ad, a.out)
    cat = pd.read_csv(f / 'catalogue.csv').set_index('objid')
    labels = cat.evaluation_subset_author_ML_score
    labels = labels[labels >= 1]
    data = pd.read_csv(a.pca_csv, index_col='objid') if a.pca_csv else pd.read_parquet(f / 'pca_features.parquet')
    X = data.loc[labels.index].to_numpy(dtype=np.float32)
    y = labels.to_numpy()
    assert X.shape == (1031, 30) and (y >= 4).sum() == 86
    initial = np.argsort(X[:, 0], kind='stable')[np.linspace(0, len(y) - 1, 10, dtype=int)]
    ref = run((X, y, 42, 'EI3', initial))
    print('controle', ref, flush=True)
    pd.DataFrame([ref]).to_csv(a.out / 'controle_replay.csv', index=False)
    policies = ['Aleatoria', 'Gulosa', 'Incerteza', 'EI0', 'EI3']
    tasks = [(X, y, seed, pol, np.random.default_rng(seed).choice(len(y), 10, replace=False)) for seed in range(a.repeticoes) for pol in policies]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(run, tasks):
            rows.append(row)
            if len(rows) % 5 == 0:
                print('concluidos', len(rows), flush=True)
                pd.DataFrame(rows).to_csv(a.out / 'politicas_repeticoes.csv', index=False)
    r = pd.DataFrame(rows)
    r.groupby('politica').agg({c: ['mean', 'std'] for c in ['consultas', 'novas', 'sessao', 'full100', 'AP_novas', 'AUC_novas', 'NDCG_novas', 'pool_positivos']}).to_csv(a.out / 'politicas_resumo.csv')
    print(r.groupby('politica')[['consultas', 'novas', 'sessao', 'full100']].agg(['mean', 'std']), flush=True)
if __name__ == '__main__':
    main()
