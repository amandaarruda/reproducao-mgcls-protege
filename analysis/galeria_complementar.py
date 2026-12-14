"""Gera os exemplos qualitativos de recomendações complementares usando os recortes disponíveis."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--paper', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    r = a.repo / 'results/additional'
    gal = a.paper / 'assets/gallery'

    def ranked(name):
        x = pd.read_csv(r / (name + '.csv'))
        x = x[~x.queried].sort_values('rank').reset_index(drop=True)
        x['pos'] = x.index + 1
        return x.set_index('objid')
    g, s = (ranked('ranking_pca_30'), ranked('ranking_svm_pca20'))
    manifest = pd.read_csv(gal / 'manifest.csv').set_index('objid')
    ids = ['img18_isl3738', 'img79_isl931', 'img80_isl224', 'img5_isl3684']
    fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.05))
    for i, (a0, id) in enumerate(zip(ax, ids)):
        gpos = int(g.loc[id, 'pos'])
        spos = int(s.loc[id, 'pos'])
        score = int(g.loc[id, 'ground_truth_label'])
        a0.imshow(plt.imread(gal / manifest.loc[id, 'file']))
        a0.axis('off')
        a0.set_title(f'({chr(97 + i)}) Escore {score}\nGP: {gpos} | SVM: {spos}', fontsize=9, pad=3)
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.015, top=0.8, wspace=0.04)
    fig.savefig(a.out / 'complementaridade_anterior.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
if __name__ == '__main__':
    main()
