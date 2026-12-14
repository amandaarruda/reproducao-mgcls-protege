"""Reavalia rankings congelados sem ajustar modelos. Uso: python analysis/analise_draft3.py /caminho/results/additional"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

root=Path(sys.argv[1]); out=Path(__file__).resolve().parents[1]
methods={'GP PCA-5':'pca_5','GP PCA-10':'pca_10','GP PCA-20':'pca_20','GP PCA-30':'pca_30','GP PCA-30 whitening':'pca_30_whitening','SVM PCA-20':'svm_pca20','SVM PCA-30':'svm_pca30'}
base=pd.read_csv(root/'ranking_pca_30.csv').sort_values('rank'); q=set(base.loc[base.queried,'objid']); gt=base.set_index('objid').ground_truth_label
assert len(q)==100 and len(gt)==1031 and gt.ge(4).sum()==86 and gt.loc[list(q)].ge(4).sum()==37
rows=[]; curves={}; hits={}
for name, file in methods.items():
    d=pd.read_csv(root/f'ranking_{file}.csv').sort_values('rank'); assert d.objid.is_unique and set(d.objid)==set(gt.index) and set(d.loc[d.queried,'objid'])==q
    assert np.array_equal(d.ground_truth_label,gt.loc[d.objid].to_numpy()) and np.isfinite(d.score).all()
    t=d.head(100); u=d.loc[~d.objid.isin(q)]; pos=u.ground_truth_label.ge(4); assert len(u)==931 and pos.sum()==49
    h=set(u.head(100).loc[u.head(100).ground_truth_label.ge(4),'objid']); hits[name]=h; curves[name]=np.r_[0,pos.cumsum().to_numpy()]
    total=int(t.ground_truth_label.ge(4).sum()); known=int((t.ground_truth_label.ge(4)&t.objid.isin(q)).sum()); n=len(h)
    rows.append(dict(model=name,top100_hits=total,top100_queried_hits=known,top100_unqueried_hits=total-known,unqueried_pool=len(u),unqueried_positives=int(pos.sum()),unqueried_hits100=n,unqueried_recall100=n/49,unqueried_precision100=n/100,unqueried_ap=average_precision_score(pos,u.score),unqueried_auc=roc_auc_score(pos,u.score)))
for row in rows:
    h=hits[row['model']]; b=hits['GP PCA-30']; row.update(shared_with_gp30=len(h&b),exclusive_vs_gp30=len(h-b),lost_vs_gp30=len(b-h))
pd.DataFrame(rows).to_csv(out/'analysis/metricas_draft3.csv',index=False)
pd.DataFrame(curves).rename_axis('K').to_csv(out/'analysis/curvas_draft3.csv')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':9,'legend.fontsize':7.5})
fig,ax=plt.subplots(figsize=(3.45,2.55))
for name, color, style in [('GP PCA-30','#22577a','-'),('GP PCA-20','#6992ac','--'),('GP PCA-30 whitening','#00866a','-.'),('SVM PCA-20','#bd4e24','-')]:
    ax.step(np.arange(301),curves[name][:301],where='post',label=name,color=color,linestyle=style,linewidth=1.4)
ax.plot(np.arange(301),np.arange(301)*49/931,color='0.5',linestyle=':',label='Aleatório (esperado)',linewidth=1.2)
ax.axvline(100,color='0.7',linewidth=.8);ax.set(xlim=(0,300),ylim=(0,50),xlabel='Fontes não consultadas inspecionadas (K)',ylabel='Fontes de alto interesse recuperadas');ax.grid(axis='y',alpha=.18);ax.legend(loc='upper left',frameon=False);fig.tight_layout(pad=.5)
fig.savefig(out/'figures/novas_fontes.pdf');fig.savefig(out/'figures/novas_fontes.png',dpi=350);plt.close(fig)
print(pd.DataFrame(rows).to_string(index=False))
