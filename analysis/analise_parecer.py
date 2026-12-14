"""Recalcula análises de ranking do Draft 3; não ajusta modelos.
Uso: python analysis/analise_parecer.py /caminho/results
Tamanhos: catálogo original MichelleLochner/mgcls.protege, blob
 ea49e5f8cfc0d4983620d5ff5f0cc58ede7ed44b, subconjunto de 1031 fontes.
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]); out=Path(__file__).resolve().parent
base=pd.read_csv(root/'final/evaluation_ranking.csv').sort_values('rank')
assert base.objid.is_unique and len(base)==1031
q=set(base.loc[base.human_label.ge(1),'objid']); assert len(q)==100
size=pd.read_csv(out/'tamanhos_catalogo_original.csv'); assert set(size.objid)==set(base.objid)
size=base[['objid','ground_truth_label']].merge(size,on='objid',validate='one_to_one').sort_values(['obj_size_pixels','objid'],ascending=[False,True]); size['score']=size.obj_size_pixels
models={'GP PCA-5':'pca_5','GP PCA-10':'pca_10','GP PCA-20':'pca_20','GP PCA-30':'pca_30','GP PCA-30 whitening':'pca_30_whitening','SVM PCA-20':'svm_pca20','SVM PCA-30':'svm_pca30','Isolation Forest':'isolation_forest_pca30'}
data={k:pd.read_csv(root/'additional'/f'ranking_{v}.csv').sort_values('rank') for k,v in models.items()}; data['Tamanho do recorte']=size
rows=[]; curves={}; hits={}
for name,d in data.items():
    assert d.objid.is_unique and set(d.objid)==set(base.objid)
    assert d.set_index('objid').ground_truth_label.sort_index().equals(base.set_index('objid').ground_truth_label.sort_index())
    for label,s in [('completo',d),('restrito',d[~d.objid.isin(q)])]:
        pos=s.ground_truth_label.ge(4); top=s.head(100); high=top[top.ground_truth_label.ge(4)]; curves[name,label]=np.r_[0,pos.cumsum()]; hits[name,label]=set(high.objid)
        rows.append(dict(modelo=name,protocolo=label,n=len(s),positivos=pos.sum(),hits20=pos.iloc[:20].sum(),hits50=pos.iloc[:50].sum(),hits100=len(high),hits200=pos.iloc[:200].sum(),hits300=pos.iloc[:300].sum(),consultadas_top100=high.objid.isin(q).sum(),ap=average_precision_score(pos,s.score),auc=roc_auc_score(pos,s.score),spearman=spearmanr(s.score,s.ground_truth_label).statistic))
metrics=pd.DataFrame(rows);metrics.to_csv(out/'metricas_parecer.csv',index=False)
# For each independent replay, 100 queries followed by 100 new recommendations.
session=[]
for p in sorted((root/'additional').glob('ranking_replay_*.csv')):
    d=pd.read_csv(p).sort_values('rank'); consulted=d.human_label.ge(1); pos=d.ground_truth_label.ge(4); a=int((consulted&pos).sum()); b=int(d.loc[~consulted].head(100).ground_truth_label.ge(4).sum()); assert consulted.sum()==100
    session.append(dict(configuracao=p.stem,consultadas=a,recomendadas=b,total_distinto=a+b))
pd.DataFrame(session).to_csv(out/'recuperacao_sessao.csv',index=False)
ref=hits['GP PCA-30','restrito']; pd.DataFrame([dict(modelo=k,jaccard=len(ref&hits[k,'restrito'])/len(ref|hits[k,'restrito'])) for k in models]).to_csv(out/'jaccard.csv',index=False)
base.head(100).ground_truth_label.value_counts().sort_index().rename('n').to_csv(out/'composicao_top100.csv')
print(metrics.to_string(index=False));print(pd.DataFrame(session).to_string(index=False))
# Ranking recovery curves with a deterministic tie-break by objid for size.
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':9,'legend.fontsize':7.3})
for scope,fig_name,series,figsize,positive,n in [('completo','pca_recovery',['GP PCA-5','GP PCA-10','GP PCA-20','GP PCA-30','GP PCA-30 whitening','Isolation Forest','Tamanho do recorte'],(7.9,4.89),86,1031),('restrito','novas_fontes',['GP PCA-30','GP PCA-20','GP PCA-30 whitening','SVM PCA-20','Tamanho do recorte'],(3.45,2.55),49,931)]:
    colors={'GP PCA-5':'#8773a7','GP PCA-10':'#8899a6','GP PCA-20':'#6992ac','GP PCA-30':'#22577a','GP PCA-30 whitening':'#00866a','Isolation Forest':'#ad8a61','SVM PCA-20':'#bd4e24','Tamanho do recorte':'#555555'}
    styles={'GP PCA-5':':','GP PCA-10':'--','GP PCA-20':'--','GP PCA-30':'-','GP PCA-30 whitening':'-.','Isolation Forest':':','SVM PCA-20':'-','Tamanho do recorte':'--'}
    fig,ax=plt.subplots(figsize=figsize)
    for k in series:ax.step(np.arange(301),curves[k,scope][:301],where='post',label=k,color=colors[k],linestyle=styles[k],linewidth=1.3)
    ax.plot(np.arange(301),np.arange(301)*positive/n,color='0.65',linestyle=':',label='Aleatório (esperado)',linewidth=1.2);ax.axvline(100,color='0.75',linewidth=.8)
    ax.set(xlim=(0,300),ylim=(0,90 if scope=='completo' else 50),xlabel='Fontes inspecionadas (K)' if scope=='completo' else 'Fontes não consultadas inspecionadas (K)',ylabel='Fontes de alto interesse recuperadas');ax.grid(axis='y',alpha=.18);ax.legend(loc='upper left',frameon=False,ncol=2 if scope=='completo' else 1);fig.tight_layout(pad=.6)
    fig.savefig(out.parent/'figures'/f'{fig_name}.pdf');fig.savefig(out.parent/'figures'/f'{fig_name}.png',dpi=350);plt.close(fig)
