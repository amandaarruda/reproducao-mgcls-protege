"""Análises de sensibilidade com as consultas fixas e rankings publicados.

O bootstrap reamostra fontes positivas e negativas separadamente e compara
rankings congelados nas mesmas amostras. Não reestima o encoder ou o GP.
"""
import argparse
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.neighbors import NearestNeighbors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pca-csv', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    final = args.repo / 'results/final'
    additional = args.repo / 'results/additional'
    d = pd.read_csv(final / 'evaluation_ranking.csv').set_index('objid').sort_index()
    features = (pd.read_csv(args.pca_csv, index_col='objid') if args.pca_csv
                else pd.read_parquet(final / 'pca_features.parquet'))
    x = features.loc[d.index].to_numpy(dtype=np.float32)
    queried = d.human_label.to_numpy() >= 1
    y = d.ground_truth_label.to_numpy()
    ids = d.index[~queried]
    pos = y[~queried] >= 4
    assert queried.sum() == 100 and pos.sum() == 49
    rows = []
    for normalize in [False, True]:
        for restarts in [0, 5]:
            gp = GaussianProcessRegressor(kernel=Matern() + WhiteKernel(),
                                          normalize_y=normalize,
                                          n_restarts_optimizer=restarts,
                                          random_state=42)
            gp.fit(x[queried], y[queried])
            score = gp.predict(x[~queried])
            order = np.argsort(-score, kind='stable')
            rows.append(dict(normalize_y=normalize, restarts=restarts,
                             hits100=int(pos[order[:100]].sum()),
                             AUC=roc_auc_score(pos, score),
                             AP=average_precision_score(pos, score),
                             length_scale=gp.kernel_.k1.length_scale,
                             log_marginal_likelihood=gp.log_marginal_likelihood_value_))
    result = pd.DataFrame(rows)
    result.to_csv(args.out / 'sensibilidade_gp.csv', index=False)
    print(result.to_string(index=False))

    # Escolha da dimensão exclusivamente pela AP média nos folds das 100 consultas.
    rows = []
    for dim in [20, 30]:
        grid = pd.read_csv(additional / f'svm_grid_pca{dim}.csv')
        best = grid.sort_values('mean_test_score', ascending=False).iloc[0]
        rows.append(dict(componentes=dim, C=best.param_C, gamma=best.param_gamma,
                         AP_cv=best.mean_test_score, sd_cv=best.std_test_score))
    cv = pd.DataFrame(rows)
    cv.to_csv(args.out / 'selecao_svm_cv.csv', index=False)
    print(cv.to_string(index=False))
    def scores(name):
        rank = pd.read_csv(additional / f'{name}.csv').set_index('objid')
        assert np.array_equal(rank.loc[ids, 'ground_truth_label'].to_numpy(), y[~queried])
        return rank.loc[ids, 'score']
    g = scores('ranking_pca_30')
    rows = []
    for dim in [20, 30]:
        s = scores(f'ranking_svm_pca{dim}')
        rg, rs = g.rank(ascending=False), s.rank(ascending=False)
        models = {'GP': g, 'SVM': s, 'Media': -(rg + rs)/2,
                  'RRF60': 1/(60+rg)+1/(60+rs)}
        for name, sc in models.items():
            order = sc.sort_values(ascending=False, kind='stable').index
            rows.append(dict(componentes_svm=dim, modelo=name,
                             n_uniao=None, hits100=int(pos[ids.get_indexer(order[:100])].sum()),
                             hits140=int(pos[ids.get_indexer(order[:140])].sum()),
                             hits200=int(pos[ids.get_indexer(order[:200])].sum()),
                             hits_orcamento_uniao=None))
        union = set(g.nlargest(100).index) | set(s.nlargest(100).index)
        n = len(union)
        for name, sc in models.items():
            order = sc.sort_values(ascending=False, kind='stable').index
            next(r for r in rows if r['componentes_svm']==dim and r['modelo']==name)['hits_orcamento_uniao'] = int(pos[ids.get_indexer(order[:n])].sum())
        rows.append(dict(componentes_svm=dim, modelo='Uniao', n_uniao=n,
                         hits100=None, hits140=None, hits200=None,
                         hits_orcamento_uniao=int(pos[ids.get_indexer(list(union))].sum())))
    result = pd.DataFrame(rows)
    result.to_csv(args.out / 'fusao_svm_dimensoes.csv', index=False)
    print(result.to_string(index=False))

    # Bootstrap estratificado e pareado sobre o conjunto restrito: escores congelados.
    size = pd.read_csv(Path(__file__).with_name('tamanhos_catalogo_original.csv')).set_index('objid').loc[ids, 'obj_size_pixels']
    s20, s30 = scores('ranking_svm_pca20'), scores('ranking_svm_pca30')
    rg, rs = g.rank(ascending=False), s20.rank(ascending=False)
    pairs = [('GP30 vs tamanho',g,size,100),('GP30 vs GP20',g,scores('ranking_pca_20'),100),
             ('SVM20 vs GP30',s20,g,100),('Media GP30 SVM20 vs SVM20',-(rg+rs)/2,s20,200),
             ('SVM30 vs GP30',s30,g,100)]
    rng = np.random.default_rng(42)
    i_pos, i_neg = np.flatnonzero(pos), np.flatnonzero(~pos)
    samples = np.concatenate([rng.choice(i_pos,(2000,len(i_pos))),rng.choice(i_neg,(2000,len(i_neg)))],axis=1)
    rows=[]
    for name,a,b,k in pairs:
        aa,bb = a.to_numpy(),b.to_numpy()
        def hits(scores, indices):
            order = np.argsort(-scores[indices],axis=-1,kind='stable')[...,:k]
            return np.take_along_axis(pos[indices],order,axis=-1).sum(axis=-1)
        delta=hits(aa,samples)-hits(bb,samples)
        observed=int(hits(aa,np.arange(len(pos)))-hits(bb,np.arange(len(pos))))
        rows.append(dict(comparacao=name,K=k,delta_observado=observed,
                         delta_p025=np.quantile(delta,.025),delta_p975=np.quantile(delta,.975)))
    pd.DataFrame(rows).to_csv(args.out/'bootstrap_rankings.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    # Intervalo do contraste de AUC dentro de estratos: mesmos pares e pesos.
    strata = pd.qcut(size, 5, duplicates='drop')
    rng = np.random.default_rng(42)
    delta_auc = np.zeros(2000)
    weight = 0
    for group in strata.cat.categories:
        inside = (strata == group).to_numpy()
        pp, nn = np.flatnonzero(inside & pos), np.flatnonzero(inside & ~pos)
        if not len(pp) or not len(nn):
            continue
        w = len(pp) * len(nn)
        weight += w
        def pairs_matrix(score):
            vals = score.to_numpy()
            dif = vals[pp,None] - vals[None,nn]
            return (dif > 0) + 0.5*(dif == 0)
        diff = pairs_matrix(g) - pairs_matrix(size)
        ip = rng.integers(len(pp), size=(2000,len(pp)))
        jn = rng.integers(len(nn), size=(2000,len(nn)))
        delta_auc += w*diff[ip[:,:,None],jn[:,None,:]].mean(axis=(1,2))
    delta_auc /= weight
    auc_summary = pd.DataFrame([dict(delta_media=delta_auc.mean(),
        delta_p025=np.quantile(delta_auc,.025),delta_p975=np.quantile(delta_auc,.975))])
    auc_summary.to_csv(args.out/'bootstrap_auc_estratos.csv',index=False)
    print(auc_summary.to_string(index=False))

    # Reamostra o mesmo catálogo para ambas as listas. Duplicatas no bootstrap
    # são ocorrências distintas; a união remove a duplicata entre os rankings.
    union_rows=[]
    for dim,svm in [(20,s20),(30,s30)]:
        delta=[]
        for idx in samples:
            go=np.argsort(-g.to_numpy()[idx],kind='stable')
            so=np.argsort(-svm.to_numpy()[idx],kind='stable')
            u=np.union1d(go[:100],so[:100]); k=len(u)
            lab=pos[idx]
            delta.append(int(lab[u].sum()-max(lab[go[:k]].sum(),lab[so[:k]].sum())))
        go = np.argsort(-g.to_numpy(), kind='stable')
        so = np.argsort(-svm.to_numpy(), kind='stable')
        u = np.union1d(go[:100], so[:100]); k = len(u)
        observed = int(pos[u].sum() - max(pos[go[:k]].sum(), pos[so[:k]].sum()))
        union_rows.append(dict(componentes_svm=dim, delta_observado=observed,
            delta_p025=np.quantile(delta,.025),delta_p975=np.quantile(delta,.975)))
    pd.DataFrame(union_rows).to_csv(args.out/'bootstrap_uniao.csv',index=False)
    print(pd.DataFrame(union_rows).to_string(index=False))

    # Verifica um par ilustrativo na vizinhança real entre as 931 fontes.
    z=x[~queried]
    idx=NearestNeighbors(n_neighbors=11).fit(z).kneighbors(z,return_distance=False)
    i=ids.get_loc('img80_isl224')
    neighbors=[j for j in idx[i] if j!=i][:10]
    pd.DataFrame([dict(ancora=ids[i], vizinho=ids[j], posicao=k+1,
                       escore=int(y[~queried][j])) for k,j in enumerate(neighbors)]).to_csv(
                       args.out/'vizinhos_exemplo.csv',index=False)
    print('Vizinhos do exemplo:',ids[neighbors].tolist())

if __name__ == '__main__':
    main()
