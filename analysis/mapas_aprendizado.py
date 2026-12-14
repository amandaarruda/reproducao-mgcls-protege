"""Regenera os mapas do aprendizado ativo a partir dos estados salvos."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
import pandas as pd


def generate(results, output):
    proj = pd.read_csv(results / 'final/projection_2d.csv').set_index('objid')
    rounds = pd.read_csv(results / 'replay/replay_rounds.csv')
    ns = (10, 50, 100)
    data = rounds[rounds.n_labels.isin(ns)].copy()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
    fig, axes = plt.subplots(2, 3, figsize=(7.16,3.55), gridspec_kw={'wspace':.08,'hspace':.13})
    fig.subplots_adjust(left=.085,right=.91,bottom=.035,top=.91)
    fmt=FuncFormatter(lambda x,pos: ('%g'%x).replace('.',','))
    for i,(col,cmap,lab) in enumerate([('mean','viridis','Escore previsto'),('std','magma','Incerteza')]):
        norm=Normalize(data[col].min(),data[col].max())
        for j,n in enumerate(ns):
            a=axes[i,j]; d=data[data.n_labels==n].set_index('objid').join(proj[['umap1','umap2']],how='left')
            assert len(d)==1031 and d[['umap1','umap2',col]].notna().all().all() and d.is_scored.sum()==n
            sc=a.scatter(d.umap1,d.umap2,c=d[col],s=4.3,cmap=cmap,norm=norm,linewidths=0)
            q=d[d.is_scored]; a.scatter(q.umap1,q.umap2,s=16,facecolors='none',edgecolors='black',linewidths=.48)
            a.set_xticks([]); a.set_yticks([]); a.set_aspect('equal',adjustable='box')
            a.spines[['right','top','left','bottom']].set_visible(False)
            if i==0: a.set_title(f'{n} consultas',fontsize=9,pad=3)
        axes[i,0].set_ylabel(lab,fontsize=8.5,labelpad=5)
        cb=fig.colorbar(sc,ax=axes[i,:],fraction=.032,pad=.012,format=fmt)
        cb.ax.tick_params(labelsize=7,length=2); cb.outline.set_linewidth(.4)
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/'learning_maps.pdf')
    fig.savefig(output/'learning_maps.png',dpi=300)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('results',type=Path); p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'figures'); a=p.parse_args(); generate(a.results,a.output)
