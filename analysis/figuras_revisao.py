"""Gera as figuras da revisão a partir dos CSVs publicados e dos recortes disponíveis."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--paper', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    final = args.repo / 'results/final'
    additional = args.repo / 'results/additional'
    analysis = args.paper / 'analysis'
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
                        'legend.fontsize': 8, 'axes.spines.top': False,
                        'axes.spines.right': False, 'pdf.fonttype': 42})
    def save(fig, name):
        fig.savefig(args.out / f'{name}.pdf', bbox_inches='tight', pad_inches=.04)
        plt.close(fig)

    # Pipeline compacto, com avaliação de ranking em vez de matriz de confusão.
    fig, ax = plt.subplots(figsize=(7.1, 1.25))
    ax.set_position([.01, .02, .98, .96])
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    items = [('BYOL', 'EfficientNet-B0\n6.161 imagens\n1.280 características por fonte'),
             ('PCA', '6.161 vetores\n30 componentes\n95,23% da variância'),
             ('Astronomaly Protege', '1.031 fontes pontuadas\n100 consultas'),
             ('Avaliação', 'Ranking e novas fontes\nRecall@100\nRetorno da sessão')]
    colors = ['#e8eaf1', '#e8f0e9', '#f4eee3', '#ececec']
    for i, ((title, description), color) in enumerate(zip(items, colors)):
        x = .005 + .25*i
        ax.add_patch(FancyBboxPatch((x,.16), .226,.69,boxstyle='round,pad=.007',
                                    fc=color,ec='.35',lw=.7))
        ax.text(x+.113,.68,title,ha='center',va='center',fontweight='bold',fontsize=8.0)
        ax.text(x+.113,.39,description,ha='center',va='center',fontsize=7.0,linespacing=1.2)
        if i<3:
            ax.add_patch(FancyArrowPatch((x+.228,.5),(x+.248,.5),arrowstyle='-|>',
                                         mutation_scale=9,color='.3',lw=.8))
    save(fig,'pipeline')

    # A curva de perda e a análise quantitativa da representação no mesmo painel.
    loss = pd.read_csv(final/'byol_loss.csv')
    local = pd.read_csv(analysis/'vizinhos.csv')
    fig, (a,b) = plt.subplots(1,2,figsize=(7.1,2.30),gridspec_kw={'width_ratios':[1,1.12]})
    a.plot(loss.epoch+1,loss.training_loss,color='#194c71',lw=1.6)
    a.set(xlabel='Época',ylabel='Perda de treinamento',title='(a) Treinamento BYOL')
    a.grid(axis='y',alpha=.2)
    x=np.arange(len(local)); means=local.nulo_media.to_numpy()*100
    b.errorbar(x,means,yerr=[means-local.nulo_p025*100,local.nulo_p975*100-means],
               fmt='s',mfc='white',mec='.35',ecolor='.45',capsize=3,label='Nulo (95% central)')
    b.plot(x,local.fracao_vizinhos*100,'o-',color='#194c71',lw=1.6,label='Observado')
    for i, p in enumerate(local.p_perm):
        if i>=2: b.annotate('*',(i,local.fracao_vizinhos.iloc[i]*100),xytext=(0,5),
                            textcoords='offset points',ha='center',fontsize=12)
    b.set(xticks=x,xticklabels=local.componentes,xlabel='Componentes PCA',
          ylabel='Vizinhos de alto interesse (%)',title='(b) Vizinhança das fontes')
    b.set_ylim(0,15);b.legend(loc='lower right',frameon=False,fontsize=7.2);b.grid(axis='y',alpha=.2)
    fig.tight_layout(w_pad=2.0);save(fig,'byol_vizinhanca')

    # Curva de recuperação em dois painéis; marcadores e traços não dependem de cor.
    base = pd.read_csv(final/'evaluation_ranking.csv').set_index('objid')
    sizes = pd.read_csv(analysis/'tamanhos_catalogo_original.csv').merge(
        base[['ground_truth_label']],left_on='objid',right_index=True)
    sizes = sizes.sort_values(['obj_size_pixels','objid'],ascending=[False,True])
    def curve(name):
        d = pd.read_csv(additional/f'ranking_{name}.csv').sort_values('rank')
        return np.r_[0,d.ground_truth_label.ge(4).cumsum().to_numpy()][:301]
    def add(ax, y, name, color, ls, marker=None):
        ax.plot(np.arange(301),y,label=name,color=color,ls=ls,marker=marker,
                markevery=50,ms=3.1,lw=1.35)
    fig, (a,b) = plt.subplots(1,2,figsize=(7.1,2.40),sharey=True)
    for name,tag,co,ls,m in [('PCA-5','pca_5','#777777',':','x'),
        ('PCA-10','pca_10','#6e93a5','--','s'),('PCA-20','pca_20','#417b61','-.','^'),
        ('PCA-30','pca_30','#194c71','-','o'),('Whitening','pca_30_whitening','#a76722',(0,(5,1,1,1)),'d')]:
        add(a,curve(tag),name,co,ls,m)
    add(b,curve('pca_30'),'GP PCA-30','#194c71','-','o')
    add(b,np.r_[0,sizes.ground_truth_label.ge(4).cumsum().to_numpy()][:301],
        'Tamanho','#555555','--','s')
    add(b,curve('isolation_forest_pca30'),'Isolation Forest','#9a602e','-.','^')
    add(b,np.arange(301)*86/1031,'Acaso (esperado)','#909090',':',None)
    a.set(title='(a) Projeções dos embeddings',ylabel='Fontes de alto interesse recuperadas')
    b.set(title='(b) Comparação com referências')
    for ax in [a,b]:
        ax.axvline(100,color='.75',lw=.8);ax.set(xlim=(0,300),ylim=(0,72),xlabel='Fontes inspecionadas (K)')
        ax.grid(axis='y',alpha=.17);ax.legend(frameon=False,loc='upper left',fontsize=7)
    fig.tight_layout(w_pad=1.2);save(fig,'pca_recovery')

    # Variabilidade observada e contribuição das consultas, sem esconder outliers.
    data = pd.read_csv(analysis/'politicas_repeticoes.csv')
    policies = ['Aleatoria','Incerteza','Gulosa','EI0','EI3']
    names = ['Aleatória + GP','Incerteza','Gulosa',r'EI ($\epsilon=0$)',r'EI ($\epsilon=3$)']
    y=np.arange(len(policies));fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.5),
        gridspec_kw={'width_ratios':[1.18,1]})
    rng=np.random.default_rng(42)
    for i,key in enumerate(policies):
        val=data.loc[data.politica.eq(key),'sessao'].to_numpy()
        a.scatter(val,i+rng.uniform(-.15,.15,len(val)),s=13,color='#406a83',alpha=.65,linewidths=0)
        a.plot([np.mean(val)-np.std(val,ddof=1),np.mean(val)+np.std(val,ddof=1)],[i,i],color='.25',lw=1.1)
        a.scatter(np.mean(val),i,marker='D',s=26,color='black',zorder=3)
    a.set(yticks=y,yticklabels=names,xlabel='Fontes relevantes na sessão',title='(a) 20 sessões por política',xlim=(18,68))
    a.invert_yaxis();a.grid(axis='x',alpha=.2)
    means=data.groupby('politica')[['consultas','novas']].mean().loc[policies]
    b.barh(y,means.consultas,color='#426c86',label='Consultas',height=.58)
    b.barh(y,means.novas,left=means.consultas,color='#d9d9d9',edgecolor='.4',
           linewidth=.45,hatch='//',label='Recomendações',height=.58)
    for i,(_,row) in enumerate(means.iterrows()):
        b.text(row.sum()+.7,i,f'{row.sum():.1f}'.replace('.',','),va='center',fontsize=7.5)
    b.set(yticks=y,yticklabels=[],xlim=(0,61),xlabel='Média de fontes relevantes',title='(b) Retorno por etapa')
    b.invert_yaxis();b.legend(loc='upper center',bbox_to_anchor=(.5,-.23),ncol=2,frameon=False,fontsize=7.2)
    fig.tight_layout(w_pad=1.0);save(fig,'politicas_sessoes')

    # Painéis com recortes existentes e dois vizinhos reais do conjunto restrito.
    gal=args.paper/'assets/gallery';manifest=pd.read_csv(gal/'manifest.csv').set_index('objid')
    def ranks(name):
        d=pd.read_csv(additional/f'{name}.csv');d=d[~d.queried].sort_values('rank').reset_index(drop=True)
        d['pos']=d.index+1;return d.set_index('objid')
    g,s=ranks('ranking_pca_30'),ranks('ranking_svm_pca20')
    ids=['img18_isl3738','img79_isl931','img80_isl224','img79_isl859','img30_isl4217','img5_isl3684']
    # c e d são a âncora e seu sétimo vizinho em PCA-30 entre as 931 fontes.
    fig, axes=plt.subplots(2,3,figsize=(3.43,2.72))
    axes=axes.ravel()
    for i,(ax,ident) in enumerate(zip(axes,ids)):
        ax.imshow(plt.imread(gal/manifest.loc[ident,'file']));ax.axis('off')
        ax.set_title(f'({chr(97+i)}) Escore {int(g.loc[ident,"ground_truth_label"])}\nGP {int(g.loc[ident,"pos"])} | SVM {int(s.loc[ident,"pos"])}',fontsize=7.0,pad=3)
    fig.subplots_adjust(left=.005,right=.995,bottom=.01,top=.92,wspace=.08,hspace=.42)
    save(fig,'complementaridade')

if __name__=='__main__':
    main()
